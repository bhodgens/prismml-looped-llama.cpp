#include "llama-kvq-store.h"
#include "llama-kvq-autobits.h"

#include "llama-batch.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>

// kvq (plans/kvq C7, leaf 04): packed two-tier store, host tier.
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
// Ported from the vendor snapshot (llama-kvq-store.cpp) onto our llama_kv_cache.
//
// Ported 1:1 (host logic): LRU placement (place), request dedup + cut
// (cut_request, plan_stream), enable constraint table, pool lifecycle,
// worker + gather_pool threading, shutdown order, sync_store/sync_ring,
// ring_copy, triggers + copy dispatch.
// Trimmed vs vendor (declared in the leaf report): the fit-path device graphs
// (02a), the scratch prefill path (G3) and the multi-stream S > 1 slicing (G4,
// ships S=1) are not ported; their entry points exist and refuse loudly.

namespace {

struct kvq_fetch {
    int32_t g;
    int32_t slot;
    int32_t row;
    int32_t st = 0; // the stream (sequence of the ubatch) of the slot
};

struct kvq_cand {
    int32_t row;
    float   val;
};

bool kvq_bit(const uint64_t * b, int32_t row) {
    return (b[row >> 6] >> (row & 63)) & 1;
}

void kvq_bit_set(uint64_t * b, int32_t row) {
    b[row >> 6] |= 1ull << (row & 63);
}

void kvq_bit_clear(uint64_t * b, int32_t row) {
    b[row >> 6] &= ~(1ull << (row & 63));
}

int kvq_popcount(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0full;
    return (int) ((x*0x0101010101010101ull) >> 56);
}

static int64_t kvq_ctz64(uint64_t x) {
    GGML_ASSERT(x != 0);
#if defined(__GNUC__)
    return __builtin_ctzll(x);
#else
    int64_t i = 0;
    while (!(x & (1ull << i))) {
        i++;
    }
    return i;
#endif
}

// test knob: "crow,prefetch_n,cap" shrinks the coarse geometry so a tiny
// fixture can cross chunk boundaries (unit/e2e cells only)
void kvq_test_geom(int32_t & crow, int32_t & prefetch_n, int32_t & cap) {
    const char * env = getenv("LLAMA_KVQ_TEST_GEOM");
    if (env == nullptr) {
        return;
    }
    int c = 0, pf = 0, cp = 0;
    if (sscanf(env, "%d,%d,%d", &c, &pf, &cp) == 3 && c > 0 && pf > 0 && cp > 0) {
        crow = c;
        prefetch_n = pf;
        cap = cp;
    }
}

double kvq_now() {
    return ggml_time_us()*1e-6;
}

// the ring cells of the positions [p0, p1) in at most two runs, f(first cell, cells)
template <typename F>
static void kvq_cell_runs(int64_t n_cell, int64_t p0, int64_t p1, F && f) {
    GGML_ASSERT(p1 - p0 <= n_cell);
    for (int64_t p = p0; p < p1;) {
        const int64_t c = p % n_cell;
        const int64_t n = std::min(p1 - p, n_cell - c);
        f(c, n);
        p += n;
    }
}

// by row (distinct rows), LSD radix sort with 8-bit digits
void kvq_sort_rows(std::vector<kvq_cand> & u, int32_t n_rows) {
    thread_local std::vector<kvq_cand> tmp;
    tmp.resize(u.size());
    for (int sh = 0; sh < 32 && (n_rows - 1) >> sh > 0; sh += 8) {
        uint32_t cnt[257] = { 0 };
        for (const kvq_cand & c : u) {
            cnt[((uint32_t) c.row >> sh & 255) + 1]++;
        }
        for (int i = 0; i < 256; ++i) {
            cnt[i + 1] += cnt[i];
        }
        for (const kvq_cand & c : u) {
            tmp[cnt[(uint32_t) c.row >> sh & 255]++] = c;
        }
        u.swap(tmp);
    }
}

// the positions of the tokens [i0, i0 + n) of the ubatch, one run
void kvq_ubatch_pos(const llama_ubatch & ub, int32_t & p0, int32_t & p1, uint32_t i0 = 0, uint32_t n = 0) {
    n = n > 0 ? n : ub.n_tokens;
    p0 = ub.pos[i0];
    p1 = ub.pos[i0];
    for (uint32_t i = i0; i < i0 + n; ++i) {
        p0 = std::min(p0, ub.pos[i]);
        p1 = std::max(p1, ub.pos[i]);
    }
    p1++;
    GGML_ASSERT(p1 - p0 == (int32_t) n && "the two-tier cache needs a ubatch of consecutive positions");
}

} // namespace

struct llama_kvq_store::layer {
    int32_t il = -1;

    ggml_tensor * k_cache = nullptr;
    ggml_tensor * v_cache = nullptr;

    // #68 loopres L1 (leaf 02): the ring mirrors of pass p+1's rows for this
    // physical anchor slot (delta sources); dsrc_il = the virtual cache slot of
    // plane p, -1 when the layer has no mirror. One store layer per physical
    // group; the pass rows ride the page's dk/dv/dtab appendices
    std::vector<int32_t>     dsrc_il; // [n_delta]
    std::vector<ggml_tensor *> dsrc_k; // [n_delta]
    std::vector<ggml_tensor *> dsrc_v; // [n_delta]

    layer_tensors t;

    size_t li = 0; // index in layers, for the host pages

    // plan scratch
    std::vector<int32_t> miss;     // requested rows that are not resident, by row
    std::vector<int32_t> free_s;   // slots whose row is not requested, by slot
    std::vector<uint8_t> free_age; // their age in requests, 255 for 255 and more and for empty slots
    std::vector<int32_t> pick;     // the free slots that take the missing rows
    std::vector<kvq_cand> cand;    // cut: the union with the max score of each row
    std::vector<uint64_t> arc_req; // arc v1: victim-exclusion scratch, one head

    // pinned host buffers
    int32_t * h_sel   = nullptr; // selection readback
    float   * h_val   = nullptr;

    // resident rows: the device buffer (bufs), rotating or own
    int32_t   buf     = -1;
    bool      own     = false;
    bool      own_stale = true;
    bool      own_sinks = false;
    std::vector<int32_t> base_next; // rotating: the layers whose base uploads the worker queues after the prefetch job of this layer
    bool      base_early = false;
    bool      base_rec  = false;
    bool      mir_busy = false; // worker mutex: the fetched rows of the last prefetch are not in the mirror yet
    bool      joined   = false; // worker mutex: the join of the last prefetch has queued its uploads

    // host ring: the tail buffer of the layer, the layer whose tail upload the
    // worker queues after the join of this one, the previous user of the buffer
    int32_t   tbuf    = -1;
    int32_t   tb_next = -1;
    int32_t   tb_prev = -1;
    bool      tb_rec  = false;
    bool      tb_ready = false;
    ggml_backend_event_ptr ev_tb;
    ggml_backend_event_ptr ev_cpy;
    ggml_backend_event_ptr ev_rb;

    std::vector<kvq_fetch> fetch; // of the last request
    int32_t plan_s = 0;           // the stream the plan is making (the worker)

    int64_t n_top = 0;
    int64_t n_pos = 0;

    int32_t n_pub = 0; // T=1 fetch path: rounds that uploaded rows + ridx (fetch_state 2)

    bool pending = false; // decode thread: a prefetch was handed to the worker and is not joined yet
    bool done    = false; // worker mutex

    ggml_backend_event_ptr ev_sel;
    ggml_backend_event_ptr ev_read;
    ggml_backend_event_ptr ev_up;
    ggml_backend_event_ptr ev_base;
    bool up_rec = false;

    // the slot s of kv head g takes the row, in the resident set q of the layer
    void assign(layer_seq & q, int32_t g, int32_t s, int32_t row, int32_t cap_tot, int64_t n_bmw) {
        const size_t o = (size_t) g*cap_tot;
        uint64_t * rb = q.res.data() + g*n_bmw;
        const int32_t old = q.ridx[o + s];
        if (old >= 0) {
            kvq_bit_clear(rb, old);
        }
        q.ridx[o + s] = row;
        kvq_bit_set(rb, row);
        q.slot_stamp[o + s] = q.stamp;
        fetch.push_back({ g, s, row, plan_s });
    }

    // the slot becomes empty; the tile keeps the old content but the ridx gate of
    // the scans (SIMT row = -1 / WMMA live) keeps it dead until a fresh write
    static void forget(layer_seq & q, int32_t g, int32_t s, int32_t cap_tot, int64_t n_bmw) {
        int32_t & row = q.ridx[(size_t) g*cap_tot + s];
        if (row >= 0) {
            kvq_bit_clear(q.res.data() + g*n_bmw, row);
            row = -1;
        }
    }
};

struct llama_kvq_store::gather_pool {
    std::vector<std::thread> threads;
    std::mutex              m;
    std::mutex              m_run; // one gather at a time
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    uint64_t gen    = 0;
    int      n_left = 0;
    bool     stop   = false;

    const kvq_fetch * fetch    = nullptr;
    int64_t           n        = 0;
    uint8_t *         dst      = nullptr;
    const llama_kvq_store * st = nullptr;
    int32_t           seq      = 0;
    size_t            li       = 0;
    const int         n_th;

    void part(int ith, int nth) const {
        const int64_t i0 = n*ith/nth;
        const int64_t i1 = n*(ith + 1)/nth;
        const size_t row = st->ROW;
        for (int64_t i = i0; i < i1; ++i) {
            memcpy(dst + 2*i*row, st->row_ptr(st->ub_seq[fetch[i].st], li, fetch[i].g, fetch[i].row), 2*row);
        }
    }

    explicit gather_pool(int n_th) : n_th(n_th) {
        for (int ith = 1; ith < n_th; ++ith) {
            threads.emplace_back([this, ith]() {
                uint64_t seen = 0;
                std::unique_lock<std::mutex> lk(m);
                while (true) {
                    cv_work.wait(lk, [&]() { return stop || gen != seen; });
                    if (stop) {
                        return;
                    }
                    seen = gen;
                    lk.unlock();
                    part(ith, this->n_th);
                    lk.lock();
                    if (--n_left == 0) {
                        cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~gather_pool() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    void run(const kvq_fetch * f, int64_t n_f, uint8_t * d, const llama_kvq_store * s, int32_t sq, size_t l) {
        std::lock_guard<std::mutex> lr(m_run);
        fetch = f;
        n     = n_f;
        dst   = d;
        st    = s;
        seq   = sq;
        li    = l;
        // waking the helpers costs more than a small copy
        if (n_th == 1 || n < 256) {
            part(0, 1);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m);
            n_left = n_th - 1;
            gen++;
        }
        cv_work.notify_all();
        part(0, n_th);
        std::unique_lock<std::mutex> lk(m);
        cv_done.wait(lk, [&]() { return n_left == 0; });
    }
};

// runs the prefetch requests (plan and gather) off the decode thread, in order
struct llama_kvq_store::worker {
    llama_kvq_store & st;

    std::mutex              m;
    std::condition_variable cv_job;
    std::condition_variable cv_done;
    std::deque<layer *>     jobs;
    bool                    pub_job = false; // gh #64: an async publish waits in the queue
    bool                    stop = false;
    std::thread             th;

    explicit worker(llama_kvq_store & st) : st(st), th([this]() { loop(); }) {}

    ~worker() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv_job.notify_one();
        cv_done.notify_all();
        th.join();
    }

    void loop() {
        std::unique_lock<std::mutex> lk(m);
        while (true) {
            cv_job.wait(lk, [&]() { return stop || !jobs.empty() || pub_job; });
            // the publish waits in the queue behind the prefetch jobs of the round
            // that armed it: same worker, no concurrency with the join paths
            if (pub_job && jobs.empty()) {
                if (stop) {
                    return; // a publish queued at teardown drops, nobody joins it
                }
                pub_job = false;
                lk.unlock();
                st.publish_fit_range(st.pub_fit_n,
                        st.pub_prof ? st.pub_ph.data() : nullptr, st.pub_prof, st.pub_fit_ok);
                const bool ok = st.pub_fit_ok.load(std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk2(st.pub_m);
                    st.pub_state.store(ok ? 2 : 3, std::memory_order_release);
                }
                st.pub_cv.notify_all(); // the decode thread applies it in join_publish
                lk.lock();
                continue;
            }
            if (jobs.empty()) {
                return;
            }
            layer * l = jobs.front();
            jobs.pop_front();
            lk.unlock();
            st.run_prefetch(*l);
            lk.lock();
            l->done = true;
            cv_done.notify_all();
            // the base upload of the next layer right after the uploads of the join (the copy engine takes
            // them in order), then the mirror; the staging stays until the next job
            // measured: a base upload queued before the join uploads delays them, one queued after the
            // mirror or after the GPU passed the join costs more (hazard H2 - keep the relative order)
            if (l->mir_busy) {
                // gh #40 round 2: ring mode never runs the non-ring join that
                // sets joined; the mirror write alone closes the job there
                cv_done.wait(lk, [&]() { return stop || l->joined || st.ring; });
                const bool go = !stop;
                lk.unlock();
                if (go) {
                    for (int32_t j : l->base_next) {
                        st.issue_base(st.layers[j], l->ev_sel.get(), st.backend_bu.get());
                    }
                    if (l->tb_next >= 0) {
                        st.issue_tail(st.layers[l->tb_next], l->ev_sel.get(), st.backend_bu.get());
                    }
                }
                st.write_mirror(*l);
                lk.lock();
                l->mir_busy = false;
                cv_done.notify_all();
            }
        }
    }

    void submit(layer & l) {
        {
            std::lock_guard<std::mutex> lk(m);
            l.done     = false;
            l.mir_busy = true;
            l.joined   = false;
            jobs.push_back(&l);
        }
        cv_job.notify_one();
    }

    // gh #64: an async publish fit queued behind the prefetch jobs
    void submit_publish() {
        {
            std::lock_guard<std::mutex> lk(m);
            pub_job = true;
        }
        cv_job.notify_one();
    }

    void wait(layer & l) {
        std::unique_lock<std::mutex> lk(m);
        cv_done.wait(lk, [&]() { return l.done; });
    }

    void mark_joined(layer & l) {
        {
            std::lock_guard<std::mutex> lk(m);
            l.joined = true;
        }
        cv_done.notify_all();
    }

    void wait_mirror(layer & l) {
        std::unique_lock<std::mutex> lk(m);
        cv_done.wait(lk, [&]() { return !l.mir_busy; });
    }
};

llama_kvq_store::llama_kvq_store(const llama_kv_cache & kv, int64_t head_dim, int32_t n_rows,
        int32_t n_chunk_rows, int32_t bits_k, int32_t bits_v,
        int32_t resident_cap, int32_t n_sink, int32_t layer_bufs,
        size_t host_max_bytes, size_t host_keep_bytes,
        const std::vector<int32_t> & layer_order,
        int32_t loopres_planes, int32_t loopres_bits_k, int32_t loopres_bits_v,
        const llama_kvq_loopres_geom & geom) :
    n_rows_(n_rows), n_crow(n_chunk_rows),
    D(head_dim), ROW((size_t) (head_dim/32)*34), TAB_SLOT((size_t) head_dim*head_dim + (size_t) 3*head_dim*sizeof(float)) {
    if (D != 128 && D != 256) {
        throw std::runtime_error("packed two-tier mode supports head size 128 or 256 only");
    }
    if (kv.get_n_stream() != 1 && kv.get_n_stream() != kv.get_n_seq_max()) {
        throw std::runtime_error("packed two-tier mode needs one KV stream or one per sequence");
    }
    if (n_rows <= 0 || n_chunk_rows <= 0 || n_sink < 0 || n_sink >= n_chunk_rows) {
        throw std::runtime_error("packed two-tier mode: bad coarse region");
    }
    if (bits_k < 1 || bits_k > 4 || bits_v < 1 || bits_v > 4 || resident_cap <= 0) {
        throw std::runtime_error("packed two-tier mode: bad bits or resident capacity");
    }

    this->n_sink = n_sink;
    {
        int32_t c = n_chunk_rows, pf = 0, cp = resident_cap;
        kvq_test_geom(c, pf, cp);
        if (pf > 0) {
            n_chunk_rows = c;
            n_crow       = c;
            resident_cap = cp;
            test_geom.assign({ c, pf, cp });
        }
    }
    n_chunk   = (n_rows + n_chunk_rows - 1)/n_chunk_rows;
    // arc v1 (plans/kvq-arc-sc3 + kvq-pf-rearm): RETIRED (owner ruling, 2026-12-29).
    // arc-on measured -80% decode at 8192 (6.70 vs 33.23 tok/s) with hit-rate 0 in
    // every workload class (single-prompt AND multi-turn locality), denied=0 at every
    // cap - the admission filter has no firing condition in this architecture. The
    // env is dead: arc_on is never set, so nothing can activate the policy even if
    // it tries. The stats surface + the first-fill crash fix remain as diagnostics.
    arc_on = false; // was: getenv("LLAMA_KVQ_ARC") != nullptr (retired)
    pf_rearm_on = false; // was: kvq_test_pf_rearm() (retired with the pf gate)
    arc_state.resize(n_chunk);
    arc_stats_m = {}; // SC3: the aggregate restarts with each enable
    arc_cfg = kvq_adaptive_cfg_parse(); // D6: class evidence read once
    nwk       = (bits_k*(int32_t) D + 31)/32;
    nwv       = (bits_v*(int32_t) D + 31)/32;
    nwv_row   = nwv + 1; // the per-row f16 gain word
    // #68 loopres: clamp the delta bits into the anchor grid (the alloc_bits
    // max_bits cap keeps a delta row inside the anchor word budget); 0 = off
    if (loopres_planes < 0 || loopres_bits_k < 1 || loopres_bits_v < 1) {
        loopres_planes = 0;
    }
    if (loopres_planes > 0) {
        n_delta = loopres_planes;
        lrk     = loopres_bits_k;
        lrv     = loopres_bits_v;
        nwdk    = (loopres_bits_k*(int32_t) D + 31)/32;
        nwvd    = (loopres_bits_v*(int32_t) D + 31)/32; // +1 gain word per V row below
    }
    cap       = resident_cap;
    cap_tot   = n_sink + cap + 1;
    n_bmw     = (n_rows + 63)/64;

    std::vector<int32_t> ids;
    if (!layer_order.empty()) {
        ids = layer_order;
    } else {
        const auto kv_ids = kv.get_layer_ids();
        ids.assign(kv_ids.begin(), kv_ids.end());
    }
    GGML_ASSERT(!ids.empty());

    // #68 loopres L1: collapse the expanded slot sequence to one store layer per
    // physical attention slot (one page section group, one eviction unit - no new
    // slot groups in the page space, design 4.2). The virtual pass slots
    // [n_phys, n_phys + span*planes) die as store layers and live on as the
    // anchor's delta-source ring mirrors (their cpy_k rows feed the publish-time
    // delta fit); the cache keeps its per-slot mirror buffers because pass p's
    // row differs from the anchor row (the aliasing is in the page, not in the
    // write path). Slots past the pass region (the MTP block) stay own layers.
    const int32_t span = geom.end > geom.start ? geom.end - geom.start : 0;
    if (n_delta > 0) {
        if (geom.n_phys <= 0 || span <= 0 || geom.end > geom.n_phys) {
            throw std::runtime_error("packed loopres needs a valid looped-model slot geometry");
        }
        std::vector<int32_t> keep;
        for (const int32_t il : ids) {
            if (il < geom.n_phys || il >= geom.n_phys + span*n_delta) {
                keep.push_back(il);
            }
        }
        GGML_ASSERT(!keep.empty());
        ids = keep;
        loopres_span  = span;
        loopres_nphys = geom.n_phys;
        loopres_start = geom.start;
    }

    const auto & cells = kv.get_cells(0);

    // one state per sequence of the memory (the page table, the boundaries, the resident set)
    const int32_t n_sq = (int32_t) std::max<uint32_t>(1, kv.get_n_seq_max());
    seqs.resize(n_sq);
    n_cell = (int64_t) cells.size();
    // every sequence can hold one partial page of its own besides the pages of the longest one
    const int32_t n_pg = n_chunk + n_sq - 1;

    layers.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        layer & l = layers[i];
        l.il      = (int32_t) ids[i];
        l.k_cache = kv.get_k_storage(l.il);
        l.v_cache = kv.get_v_storage(l.il);
        l.li      = i;
        // #68 loopres L1: the core anchors carry their pass planes' ring mirrors
        // as delta sources (the virtual slot the graph writes at pass p+1)
        if (n_delta > 0 && l.il >= geom.start && l.il < geom.end) {
            for (int32_t p = 0; p < n_delta; ++p) {
                const int32_t src = geom.n_phys + p*span + (l.il - geom.start);
                l.dsrc_il.push_back(src);
                l.dsrc_k.push_back(kv.get_k_storage(src));
                l.dsrc_v.push_back(kv.get_v_storage(src));
            }
        }
        if (l.k_cache->type != GGML_TYPE_Q8_0 || l.k_cache->ne[0] % D != 0) {
            throw std::runtime_error("packed two-tier mode needs a q8_0 K cache matching head size");
        }
        if (l.v_cache->type != GGML_TYPE_Q8_0) {
            throw std::runtime_error("packed two-tier mode needs a q8_0 V cache");
        }
        const ggml_backend_buffer_type_t b = ggml_backend_buffer_get_type(l.k_cache->buffer);
        // gh #97: the fit is by physical device, not buffer-type identity - a single-device run can
        // present different buffer types per layer (multi-buffer wrappers, extra bufts); true
        // multi-device still refuses
        ggml_backend_dev_t b_dev = ggml_backend_buft_get_device(b);
        if (dev_kvq != nullptr && b_dev != dev_kvq) {
            throw std::runtime_error("packed two-tier mode needs all attention layers on one device");
        }
        if (buft != nullptr && b != buft) {
            LLAMA_LOG_WARN("%s: kvq: layer %d cache buffer type %s (%s) differs from %s, same device - accepted\n",
                    __func__, l.il, ggml_backend_buft_name(b),
                    b_dev ? ggml_backend_dev_name(b_dev) : "?", ggml_backend_buft_name(buft));
        }
        dev_kvq = b_dev;
        buft = b;
        layer_of_il[l.il] = i;
    }
    G   = (int32_t) (layers[0].k_cache->ne[0]/D);
    dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || ggml_backend_buft_is_host(buft)) {
        throw std::runtime_error("packed two-tier mode needs the attention cache on a GPU");
    }
    // gh #97: the decode-side device fit must match the layer-side device, checked
    // AFTER dev is assigned (the gh #97 restore initially checked before, with dev
    // still nullptr - every tier-2 launch refused and silently ran dense)
    if (dev != dev_kvq) {
        throw std::runtime_error("packed two-tier mode needs all attention layers on one device");
    }
    // gh #40: the pf target lookup reads the registered layers, ascending -
    // the loopres rebranch (e0d4e81e7) dropped this fill, silently disabling
    // the prefetch anchor (empty vector -> kvq_test_pf_target returns -1)
    il_sorted.reserve(layers.size());
    for (const auto & l : layers) {
        il_sorted.push_back(l.il);
    }
    std::sort(il_sorted.begin(), il_sorted.end());
    buft_host = ggml_backend_dev_host_buffer_type(dev);
    if (buft_host == nullptr) {
        buft_host = ggml_backend_cpu_buffer_type();
    }

    auto init_ctx = [](size_t n) {
        ggml_init_params ip = { n*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr res(ggml_init(ip));
        if (!res) {
            throw std::runtime_error("failed to create the packed two-tier context");
        }
        return res;
    };
    // the attention layers rotate through n_buf device buffers; with no fewer buffers than layers
    // (or layer_bufs < 0) each has its own
    const int32_t n_att = (int32_t) layers.size();
    n_rot = layer_bufs >= 0 && layer_bufs < n_att ? n_att : 0;
    n_buf = n_rot > 0 ? layer_bufs : 0;
    if (n_rot > 0 && n_buf < 2) {
        throw std::runtime_error("packed two-tier mode needs at least 2 rotating resident buffers");
    }
    {
        // test knob: every base upload k times, emulates a slower bus
        const char * env_ur = getenv("LLAMA_KVQ_UP_REPEAT");
        up_rep = env_ur != nullptr && atoi(env_ur) > 0 ? atoi(env_ur) : 1;
    }
    const int32_t n_bufs = n_rot > 0 ? n_buf : n_att;
    for (int32_t i = 0; i < n_att; ++i) {
        layers[i].own = n_rot == 0;
        layers[i].buf = layers[i].own ? i : i % n_buf;
    }
    // the base upload of layer j goes after the prefetch job of the layer after the previous reader of
    // its buffer (layer j - n_buf + 1); G5: over the (possibly expanded) layer-slot sequence
    for (int32_t j = 0; j < n_rot; ++j) {
        layer & l = layers[j];
        int32_t prev = j - n_buf;
        if (prev < 0) {
            prev = j + ((n_rot - 1 - j)/n_buf)*n_buf;
        }
        int32_t iss = prev + 1;
        l.base_early = prev >= j;
        if (iss == n_rot) {
            iss = 0;
            l.base_early = j == 0;
        }
        if (iss != j) {
            layers[iss].base_next.push_back(j);
        }
    }

    // host ring: the tail upload of layer j after the join of layer j - 3 (cyclic);
    // with a layer count that is not a multiple of N_TBUF the joins queue the uploads themselves.
    // G5: chains over n_slots; N_TBUF=4 unproven at T >= 3 (refused upstream at 03).
    {
        const bool cyc = n_att % N_TBUF == 0;
        for (int32_t j = 0; j < n_att; ++j) {
            layers[j].tbuf    = j % N_TBUF;
            layers[j].tb_prev = (j - N_TBUF + n_att) % n_att;
            if (cyc) {
                layers[(j - 3 + n_att) % n_att].tb_next = j;
            }
        }
    }

    ctx_dev   = init_ctx(layers.size()*8 + 5 + 2*N_TBUF + (size_t) n_sq*(2*layers.size() + 1));
    ctx_codes = init_ctx(layers.size()*(4 + (n_delta > 0 ? 2*n_delta + 2 : 0))); // + dkc/dvc[p], dtab, dtabk
    ctx_alias = init_ctx(n_bufs);
    n_str = std::min<int32_t>(n_sq, 8); // GGML_KVQ_MAX_STREAM, G4: ships S=1
    ctx_host  = init_ctx(layers.size()*KIND_COUNT);

    // the resident rows (rkv, an alias at its start) and the trash rows of the scatter, per device buffer
    bufs.resize(n_bufs);
    for (int32_t b = 0; b < n_bufs; ++b) {
        bufs[b].rkv_h = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_F32, ROW/4, 2*(int64_t) G*cap_tot*n_str + N_TRASH);
        ggml_format_name(bufs[b].rkv_h, "kvq_rkv_h-b%d", b);
    }
    tbufs.resize(N_TBUF);
    for (int32_t b = 0; b < N_TBUF; ++b) {
        tbufs[b].k = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_Q8_0, D*G, n_cell);
        tbufs[b].v = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_Q8_0, D*G, n_cell);
        ggml_format_name(tbufs[b].k, "kvq_tail_k-b%d", b);
        ggml_format_name(tbufs[b].v, "kvq_tail_v-b%d", b);
    }

    for (auto & l : layers) {
        layer_tensors & t = l.t;
        t.kc   = ggml_new_tensor_4d(ctx_codes.get(), GGML_TYPE_I32, nwk, n_crow, G, n_pg);
        t.vc   = ggml_new_tensor_4d(ctx_codes.get(), GGML_TYPE_I32, nwv_row, n_crow, G, n_pg);
        t.tab  = ggml_new_tensor_3d(ctx_codes.get(), GGML_TYPE_I8, TAB_SLOT, 2*G, n_pg);
        t.rkv_h = bufs[l.buf].rkv_h;
        ggml_format_name(t.kc,  "kvq_kc-%d",  l.il);
        ggml_format_name(t.vc,  "kvq_vc-%d",  l.il);
        ggml_format_name(t.tab, "kvq_tab-%d", l.il);
        if (n_delta > 0) { // #68 loopres: the device mirror of the delta sections
            t.dkc.resize(n_delta);
            t.dvc.resize(n_delta);
            for (int32_t p = 0; p < n_delta; ++p) {
                t.dkc[p] = ggml_new_tensor_4d(ctx_codes.get(), GGML_TYPE_I32, nwdk, n_crow, G, n_pg);
                t.dvc[p] = ggml_new_tensor_4d(ctx_codes.get(), GGML_TYPE_I32, nwvd + 1, n_crow, G, n_pg);
                ggml_format_name(t.dkc[p], "kvq_dkc-%d-%d", l.il, p);
                ggml_format_name(t.dvc[p], "kvq_dvc-%d-%d", l.il, p);
            }
            const size_t refit_slot = (size_t) D*sizeof(float) + (size_t) D;
            t.dtab  = ggml_new_tensor_3d(ctx_codes.get(), GGML_TYPE_I8, refit_slot, 2*G*n_delta, n_pg);
            t.dtabk = ggml_new_tensor_3d(ctx_codes.get(), GGML_TYPE_I8, refit_slot, 2*G*n_delta, n_pg);
            ggml_format_name(t.dtab,  "kvq_dtab-%d",  l.il);
            ggml_format_name(t.dtabk, "kvq_dtabk-%d", l.il);
        }
        for (int k = 0; k < KIND_COUNT; ++k) {
            t.trig[k] = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_F32, 1);
            ggml_format_name(t.trig[k], "kvq_trig%d-%d", k, l.il);
            trig_of[t.trig[k]] = { (size_t) (&l - layers.data()), k };
        }
    }
    bias = ggml_new_tensor_1d(ctx_dev.get(), GGML_TYPE_F32, n_rows);
    ggml_set_name(bias, "kvq_bias");

    // one device page table per sequence (the op's pt input); zero-filled by
    // the buf_dev clear: an unset chunk points at page 0, whose device code
    // rows exist, so a stale read can never fault (never OOB like -1 would)
    for (auto & q : seqs) {
        q.pt = ggml_new_tensor_1d(ctx_dev.get(), GGML_TYPE_I32, n_chunk);
        ggml_set_name(q.pt, "kvq_pt");
    }

    buf_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev.get(), buft));
    if (!buf_dev) {
        throw std::runtime_error("failed to allocate the packed two-tier device buffer");
    }
    ggml_backend_buffer_clear(buf_dev.get(), 0);
    ggml_backend_buffer_set_usage(buf_dev.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // the triggers are host weights, so the scheduler starts a split at their
    // reader and fires the early copy callback (CA-3)
    buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), ggml_backend_cpu_buffer_type()));
    if (!buf_host) {
        throw std::runtime_error("failed to allocate the packed two-tier triggers");
    }
    ggml_backend_buffer_clear(buf_host.get(), 0);
    ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // the host copy and the precise store are the pages of the pool, one per chunk
    {
        llama_kvq_pool::layout pl;
        pl.n_layers  = (int32_t) layers.size();
        pl.G         = G;
        pl.C         = n_crow;
        pl.n_rows    = n_rows;
        pl.row_b     = 2*ROW;
        pl.kc_row    = layers[0].t.kc->nb[1];
        pl.vc_row    = layers[0].t.vc->nb[1];
        pl.tab_slot  = layers[0].t.tab->nb[1];
        GGML_ASSERT(pl.tab_slot == TAB_SLOT && TAB_SLOT % sizeof(float) == 0);
        if (n_delta > 0) { // #68 loopres delta sections of the page
            pl.n_delta    = n_delta;
            pl.dk_row     = (size_t) nwdk*sizeof(int32_t);
            pl.dv_row     = (size_t) (nwvd + 1)*sizeof(int32_t); // + the f16 gain word
            pl.refit_slot = (size_t) D*sizeof(float) + (size_t) D; // step f32[D] + bits byte[D]
        }
        pages.reset(new llama_kvq_pool(buft_host, pl, n_pg, false, host_max_bytes, host_keep_bytes));
        for (auto & q : seqs) {
            q.page_tab.assign(n_chunk, -1);
            q.n_page = 0;
        }
    }
    // set_rows has no q8_0 to q8_0 copy, so the scatter writes the rows of rkv as groups of 4 bytes
    for (size_t b = 0; b < bufs.size(); ++b) {
        bufs[b].rkv = ggml_new_tensor_4d(ctx_alias.get(), GGML_TYPE_Q8_0, D, cap_tot, G, 2*n_str);
        GGML_ASSERT(ggml_nbytes(bufs[b].rkv) == (size_t) 2*G*cap_tot*n_str*ROW);
        ggml_format_name(bufs[b].rkv, "kvq_rkv-b%d", (int) b);
        // gh #65: bind the alias at the start of rkv_h - without this the op reads rkv->data (null)
        if (ggml_backend_tensor_alloc(buf_dev.get(), bufs[b].rkv, bufs[b].rkv_h->data) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("failed to alias kvq_rkv onto kvq_rkv_h");
        }
    }
    for (auto & l : layers) {
        l.t.rkv = bufs[l.buf].rkv;
    }

    // the mirrors of the layers, zeroed: a slot that is not resident is skipped by the attention,
    // but must not hold NaN
    {
        const size_t sz_mir = (size_t) 2*G*cap_tot*ROW;
        for (auto & q : seqs) {
            q.buf_mir.reset(ggml_backend_buft_alloc_buffer(buft_host, sz_mir*n_att));
            if (!q.buf_mir) {
                throw std::runtime_error("failed to allocate the mirrors of the resident rows");
            }
            ggml_backend_buffer_clear(q.buf_mir.get(), 0);
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(q.buf_mir.get());
            q.lay.resize(n_att);
            for (int32_t i = 0; i < n_att; ++i) {
                q.lay[i].mirror = base + i*sz_mir;
            }
        }
    }

    // the layout contract of the ring view (store-digest s0; the store reads
    // the cells as a ring: one q8_0 K row then V row per kv head per cell)
    for (auto & l : layers) {
        GGML_ASSERT(l.k_cache->nb[1] == (size_t) G*ROW && l.v_cache->nb[1] == (size_t) G*ROW);
    }

    {
        std::vector<float> b(n_rows, 0.0f);
        std::fill(b.begin(), b.begin() + n_sink, -INFINITY);
        ggml_backend_tensor_set(bias, b.data(), 0, ggml_nbytes(bias));
    }

    for (auto & q : seqs) {
        for (auto & s : q.lay) {
            s.ridx.assign((size_t) G*cap_tot, -1);
            s.res.assign((size_t) G*n_bmw, 0);
            s.req.assign((size_t) G*n_bmw, 0);
            s.slot_stamp.assign((size_t) G*cap_tot, 0);
        }
    }
    for (auto & l : layers) {
        l.ev_sel.reset(ggml_backend_event_new(dev));
        l.ev_read.reset(ggml_backend_event_new(dev));
        l.ev_up.reset(ggml_backend_event_new(dev));
        l.ev_base.reset(ggml_backend_event_new(dev));
        l.ev_tb.reset(ggml_backend_event_new(dev));
        l.ev_cpy.reset(ggml_backend_event_new(dev));
        l.ev_rb.reset(ggml_backend_event_new(dev));
        if (!l.ev_sel || !l.ev_read || !l.ev_up || !l.ev_base || !l.ev_tb || !l.ev_cpy || !l.ev_rb) {
            throw std::runtime_error("packed two-tier mode needs backend events");
        }
    }

    {
        const int n_th = 4;
        backend_cp.reset(ggml_backend_dev_init(dev, nullptr));
        if (!backend_cp) {
            throw std::runtime_error("failed to create the copy backend of the packed two-tier mode");
        }
        backend_bu.reset(ggml_backend_dev_init(dev, nullptr));
        if (!backend_bu) {
            throw std::runtime_error("failed to create the base upload backend of the packed two-tier mode");
        }
        pool = std::make_unique<gather_pool>(n_th);
        work = std::make_unique<worker>(*this);
        LLAMA_LOG_INFO("%s: kvq host tier: gather on %d threads, %d layer slots, %d rotating buffers\n",
                __func__, n_th, n_att, n_rot > 0 ? n_buf : 0);
        LLAMA_LOG_INFO("%s: ring of %lld cells per stream in pinned host memory, %d rotating device tail buffers of %.1f MiB\n",
                __func__, (long long) n_cell, N_TBUF, 2.0*ggml_nbytes(tbufs[0].k)/1048576.0);
    }
    LLAMA_LOG_INFO("%s: n_coarse = 0 of %d rows, %d chunks of %d rows, K %d / V %d bits (%d / %d words), resident slots %d + %d sinks\n",
            __func__, n_rows, n_chunk, n_crow, bits_k, bits_v, nwk, nwv_row, cap, n_sink);
}

llama_kvq_store::~llama_kvq_store() {
    LLAMA_LOG_INFO("%s: residency stats: pf_placed=%lld pf_fires=%lld pf_rows=%lld chunks_fit=%lld tile_rows=%lld tile_stale=%lld\n",
            __func__, (long long) stat_pf_placed, (long long) stat_pf,
            (long long) stat_rows, (long long) stat_fit,
            (long long) stat_tile_rows, (long long) stat_tile_stale);
    if (arc_on) {
        // SC3 summary (C1): per-store aggregate, complete at destruction -
        // the bench driver greps this at server shutdown per cell
        LLAMA_LOG_INFO("kvq: arc stats pf=%lld/%lld miss=%lld/%lld adm=%lld/%lld ghost=%lld\n",
                (long long) arc_stats_m.pf_fires, (long long) arc_stats_m.pf_rows,
                (long long) arc_stats_m.miss_rows, (long long) arc_stats_m.req_rows,
                (long long) arc_stats_m.admitted, (long long) arc_stats_m.denied,
                (long long) arc_stats_m.ghost_bumps);
    }
    LLAMA_LOG_INFO("%s: adaptive stats: chunks_refitted=%lld bms_gate_on=%lld bms_gate_off=%lld\n",
            __func__, (long long) stat_refit, (long long) stat_bms_on, (long long) stat_bms_off);
    // kvq auto bits (issue #83): the controller schedule of the session, one line
    if (auto_on) {
        LLAMA_LOG_INFO("%s: auto-bits stats: obs=%lld raises=%lld lowers=%lld holds=%lld final K=%d V=%d (cap K%d/V%d)\n",
                __func__, (long long) stat_auto_obs, (long long) auto_st.raises,
                (long long) auto_st.lowers, (long long) auto_st.holds,
                fit_k, fit_v, bits_cap_k, bits_cap_v);
    }
    // shutdown order (CA-16): worker joined before the pool thread, then the
    // copy/base streams synchronize, then the buffers release in declaration order
    work.reset();
    pool.reset();
    if (backend_cp) {
        ggml_backend_synchronize(backend_cp.get());
    }
    if (backend_bu) {
        ggml_backend_synchronize(backend_bu.get());
    }
}

const llama_kvq_store::layer_tensors & llama_kvq_store::get_layer(int32_t il) const {
    return layers.at(layer_of_il.at(il)).t;
}

std::vector<int32_t> llama_kvq_store::layer_ids() const {
    std::vector<int32_t> res;
    for (const auto & l : layers) {
        res.push_back(l.il);
    }
    return res;
}

void llama_kvq_store::set_backend(const std::vector<ggml_backend_t> & backends) {
    backend_main = nullptr;
    for (ggml_backend_t b : backends) {
        if (ggml_backend_get_device(b) == dev) {
            backend_main = b;
        }
    }
}

void llama_kvq_store::synchronize() {
    if (backend_main) {
        ggml_backend_synchronize(backend_main);
    }
    if (backend_cp) {
        ggml_backend_synchronize(backend_cp.get());
    }
    if (backend_bu) {
        ggml_backend_synchronize(backend_bu.get());
    }
}

bool llama_kvq_store::rebind_cache(const llama_kv_cache & kv) {
    for (auto & l : layers) {
        l.k_cache = kv.get_k_storage(l.il);
        l.v_cache = kv.get_v_storage(l.il);
        const ggml_backend_buffer_t b = l.k_cache->buffer;
        if (b == nullptr || ggml_backend_buffer_get_type(b) != buft_host || !ggml_backend_buffer_is_host(b)) {
            LLAMA_LOG_ERROR("%s: layer %d cache is not on the pinned host ring after move_bufs\n", __func__, l.il);
            return false;
        }
        if (l.k_cache->type != GGML_TYPE_Q8_0 || l.v_cache->type != GGML_TYPE_Q8_0 ||
                l.k_cache->nb[1] != (size_t) G*ROW || l.v_cache->nb[1] != (size_t) G*ROW) {
            LLAMA_LOG_ERROR("%s: layer %d cache layout does not match the ring contract\n", __func__, l.il);
            return false;
        }
    }
    ring = true;
    LLAMA_LOG_INFO("%s: host ring bound, %lld cells of %.2f MiB per stream\n",
            __func__, (long long) n_cell, (double) n_cell*G*ROW*2/1048576.0);
    return true;
}

bool llama_kvq_store::packable(const llama_ubatch & b) const {
    // one sequence, one consecutive run of positions (the poll contract); the
    // scratch prefill path is inert until 05, so ubatches beyond the decode
    // window stay dense
    const int32_t n = b.n_tokens;
    if (!is_enabled || n < 1 || n > 64) {
        return false;
    }
    int32_t seq = -1;
    int32_t p0 = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (b.n_seq_id[i] != 1) {
            return false;
        }
        const int32_t s = b.seq_id[i][0];
        if (seq < 0) {
            seq = s;
            p0 = b.pos[i];
        } else if (s != seq || b.pos[i] != p0 + i) {
            return false;
        }
    }
    return seq >= 0 && (int32_t) seq < n_seq() && (int64_t) p0 + n <= (int64_t) n_rows_;
}

bool llama_kvq_store::enable(const llama_kvq_params & p0, const llama_kv_cache & kv) {
    // test knob: the same geometry overrides as the ctor, so a tiny fixture can
    // cross chunk boundaries (the cache-minimum check relaxes with them)
    llama_kvq_params p = p0;
    if (!test_geom.empty()) {
        p.chunk_rows   = test_geom[0];
        p.prefetch_n   = test_geom[1];
        p.resident_cap = test_geom[2];
    }
    // the vendor constraint table (llama-memory-hybrid-kvq.cpp:978-1003); every
    // refusal is one log line and false, the caller degrades (G9, never crash)
    if (!p.enabled) {
        LLAMA_LOG_ERROR("%s: the host tier needs enabled parameters\n", __func__);
        return false;
    }
    if (p.n_sink != n_sink || llama_kvq_resident_slots(p) != cap) {
        LLAMA_LOG_ERROR("%s: n_sink and resident_cap must match the allocation (%d, %d)\n", __func__, n_sink, cap);
        return false;
    }
    if (p.max_batch < 1 || p.max_batch > 8) {
        LLAMA_LOG_ERROR("%s: max_batch must be 1 - 8 (got %d)\n", __func__, p.max_batch);
        return false;
    }
    // the smallest coarse region: the prefetch selects prefetch_n rows that are not sinks
    const int32_t n_cand = n_crow - n_sink;
    if (p.prefetch_n < 1 || p.prefetch_n > cap || p.prefetch_n > n_cand) {
        LLAMA_LOG_ERROR("%s: bad prefetch_n %d for %d slots and %d candidates\n", __func__, p.prefetch_n, cap, n_cand);
        return false;
    }
    if (p.lead < 1 || p.lead > 3) {
        LLAMA_LOG_ERROR("%s: lead must be 1 - 3 (got %d)\n", __func__, p.lead);
        return false;
    }
    if (p.chunk_rows != n_crow) {
        LLAMA_LOG_ERROR("%s: chunk_rows must match the allocation (%d, %d)\n", __func__, p.chunk_rows, n_crow);
        return false;
    }
    if (p.chunk_rows <= p.n_sink || p.chunk_rows < p.prefetch_n + p.n_sink) {
        LLAMA_LOG_ERROR("%s: chunk %d too small for prefetch_n %d + sinks %d\n", __func__, p.chunk_rows, p.prefetch_n, p.n_sink);
        return false;
    }
    if ((int64_t) kv.get_size() < 2*p.max_batch + 256) {
        LLAMA_LOG_ERROR("%s: cache of %u cells is below the minimum of %d\n", __func__, kv.get_size(), 2*p.max_batch + 256);
        return false;
    }
    if ((int32_t) kv.get_n_seq_max() > 1 && n_seq() > 1) {
        // prefill_free_codes gate; the multi-seq refusal itself rides the eligibility predicate
        LLAMA_LOG_ERROR("%s: multi-seq needs one KV stream per sequence (n_seq_max = %u)\n", __func__, kv.get_n_seq_max());
        return false;
    }
    if (pf_scores(p.prefetch_n, p.max_batch) && !cut_warn) {
        LLAMA_LOG_INFO("%s: %d resident slots, fewer than max_batch x prefetch_n = %d: a request of more distinct rows is cut by the max score\n",
                __func__, cap, p.max_batch*p.prefetch_n);
        cut_warn = true;
    }

    params = p;

    // kvq auto bits (issue #83): resolve the controller config once. The fit
    // starts at the floor and the cap is the explicit bits (clamped so the
    // floor is reachable and the allocation never exceeds the [1, 4] table);
    // every publish then moves fit_k/fit_v inside [floor, cap] only.
    auto_on = p.auto_bits;
    if (auto_on) {
        auto_cfg      = llama_kvq_auto_cfg_from_env(p);
        auto_cfg.cap_k   = std::clamp(p.bits_k, auto_cfg.base_k, 4);
        auto_cfg.cap_v   = std::clamp(p.bits_v, auto_cfg.base_v, 4);
        auto_cfg.floor_k = auto_cfg.base_k;
        auto_cfg.floor_v = auto_cfg.base_v;
        auto_st  = llama_kvq_auto_state{};
        fit_k    = auto_cfg.base_k;
        fit_v    = auto_cfg.base_v;
        // the device codes were sized at the ctor bits (the cap); refit below
        // never exceeds them because llama_kvq_alloc_bits clamps at max_bits 8
        // and the fit targets sum(bits) == round(avg*n) <= cap* n words.
        char buf[256];
        llama_kvq_auto_format_on(buf, sizeof(buf), auto_cfg);
        LLAMA_LOG_INFO("%s\n", buf);
    }

    // pinned host buffers, for the largest request of these parameters
    ggml_backend_synchronize(backend_cp.get());
    ggml_backend_synchronize(backend_bu.get());
    buf_pin.reset();
    {
        const int64_t n_rows_st = 2*G*n_req(p.prefetch_n, p.max_batch)*n_str;
        const int64_t n_sel  = (int64_t) p.prefetch_n*G*p.max_batch*n_str;

        auto pad = [](size_t n) { return GGML_PAD(n, 256); };
        const size_t sz_ridx  = pad((size_t) G*cap_tot*n_str*sizeof(int32_t));
        const size_t sz_slots = pad(n_rows_st*sizeof(int32_t));
        const size_t sz_stage = pad(n_rows_st*ROW);
        const size_t sz_sel   = pad(n_sel*sizeof(int32_t));

        if (!jblk || n_rows_st != n_stage) {
            n_stage   = n_rows_st;
            off_slots = sz_ridx;
            off_stage = sz_ridx + sz_slots;
            buf_stage.reset();
            ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
            ctx_stage.reset(ggml_init(ip));
            jblk = ggml_new_tensor_1d(ctx_stage.get(), GGML_TYPE_I8, off_stage + sz_stage);
            ggml_set_name(jblk, "kvq_join");
            buf_stage.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_stage.get(), buft));
            if (!buf_stage) {
                LLAMA_LOG_ERROR("%s: failed to allocate the staging tensors\n", __func__);
                return false;
            }
            ggml_backend_buffer_set_usage(buf_stage.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_buffer_t bs = jblk->buffer;
            ggml_tensor * ridx  = ggml_new_tensor_3d(ctx_stage.get(), GGML_TYPE_I32, cap_tot, G, n_str);
            ggml_tensor * slots = ggml_new_tensor_1d(ctx_stage.get(), GGML_TYPE_I32, n_stage);
            ggml_tensor * stage = ggml_new_tensor_2d(ctx_stage.get(), GGML_TYPE_F32, ROW/4, n_stage);
            ggml_set_name(ridx,  "kvq_ridx");
            ggml_set_name(slots, "kvq_slots");
            ggml_set_name(stage, "kvq_stage");
            uint8_t * base = (uint8_t *) jblk->data;
            if (ggml_backend_tensor_alloc(bs, ridx, base) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(bs, slots, base + sz_ridx) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(bs, stage, base + off_stage) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to place the staging tensors\n", __func__);
                return false;
            }
            for (auto & l : layers) {
                l.t.stage = stage;
                l.t.slots = slots;
                l.t.ridx  = ridx;
            }
        }
        std::vector<int32_t> trash(n_stage);
        for (int64_t j = 0; j < n_stage; ++j) {
            trash[j] = trash_row(j);
        }
        ggml_backend_tensor_set(layers[0].t.slots, trash.data(), 0, ggml_nbytes(layers[0].t.slots));
        slots_hi = 0;

        const size_t sz_all = off_stage + sz_stage + 2*sz_sel*layers.size();
        buf_pin.reset(ggml_backend_buft_alloc_buffer(buft_host, sz_all));
        if (!buf_pin) {
            LLAMA_LOG_ERROR("%s: failed to allocate %.1f MiB of pinned host buffers\n", __func__, sz_all/1048576.0);
            return false;
        }
        uint8_t * b = (uint8_t *) ggml_backend_buffer_get_base(buf_pin.get());
        h_ridx  = (int32_t *) b; b += sz_ridx;
        h_slots = (int32_t *) b; b += sz_slots;
        h_stage = b;             b += sz_stage;
        memcpy(h_slots, trash.data(), n_stage*sizeof(int32_t));
        for (auto & l : layers) {
            l.h_sel = (int32_t *) b; b += sz_sel;
            l.h_val = (float *) b;   b += sz_sel;
            l.up_rec = false;
        }
    }

    for (int32_t s = 0; s < n_seq(); ++s) {
        reset_resident(s);
    }

    // the device copy of the codes and tables: allocated at enable (G9: the fit
    // path gates on codes_alloc success; the OOM ladder degrades before this
    // store is used at all - reserve()/enable() failures are logged, never fatal)
    buf_codes.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_codes.get(), buft));
    if (!buf_codes) {
        LLAMA_LOG_ERROR("%s: failed to allocate the codes and tables on the device (%.1f MiB); degrading (host tier unavailable)\n",
                __func__, ggml_backend_alloc_ctx_tensors_from_buft_size(ctx_codes.get(), buft)/1048576.0);
        return false;
    }
    ggml_backend_buffer_clear(buf_codes.get(), 0);
    ggml_backend_buffer_set_usage(buf_codes.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // issue #67 round 3: the pre-decoded f16 resident tiles. cap16 = cap_tot + 1:
    // the V gain words ride tk16 at tile row cap16 (one 16-byte word row of D), so
    // one device buffer per stream carries K, V and the gains of every layer.
    // Allocation failure degrades to the packed path (G9), never fatal: the op runs
    // the proven packed resident scan without the tiles.
    // C3b gate: tiles default OFF. The in-bounds layout (gains inside the
    // tk16 plane, V rows in tv16, device tiles with a staging mirror) fixed
    // the round-3 OOB, but tile buffer ALLOCATION alone trips the ROCm
    // publish-upload fault on gfx1201 (gh #116 CA-72, rocm-systems #18411).
    // Opt-in via LLAMA_KVQ_F16_TILES=1 until that driver defect is fixed.
    cap16 = cap_tot + 1;
    {
        const char * env = getenv("LLAMA_KVQ_F16_TILES");
        if (env && env[0] == '1') {
            cap16 = cap16;  // explicit opt-in: tiles stay on
        } else {
            cap16 = 0;      // default OFF: packed resident scan (ROCm alloc fault, gh #116)
        }
    }
    if (cap16 == 0) {
        // the kill switch is set: stay on the packed resident scan entirely
    } else {
        const size_t n_lay = layers.size();
        ggml_init_params ip_t = { 2*ggml_tensor_overhead(), nullptr, true };
        ctx_tiles.reset(ggml_init(ip_t));
        if (!ctx_tiles) {
            LLAMA_LOG_WARN("%s: kvq f16 tiles: context init failed, the packed resident scan stays\n", __func__);
            cap16 = 0;
        } else {
        tk16_all = ggml_new_tensor_4d(ctx_tiles.get(), GGML_TYPE_F16, D, cap16, G, n_lay);
        tv16_all = ggml_new_tensor_4d(ctx_tiles.get(), GGML_TYPE_F16, cap16, D, G, n_lay);
        ggml_set_name(tk16_all, "kvq_tk16");
        ggml_set_name(tv16_all, "kvq_tv16");
        // the tiles are written by the CPU (the publish fit decode) and read by the
        // HIP kernel: they must live in a host-accessible pinned buffer. buft on a
        // ROCm dGPU is device memory - a host store there faults (gh #67 round 3).
        // ONE BUFFER PER TENSOR: a shared tile buffer placed tv16 at the buffer end
        // on the R9700 (publish write to its first word faulted, gh #67 round 3).
        // the tiles live on the DEVICE (the HIP kernel reads them); the CPU decode
        // writes a plain-malloc staging copy that is uploaded with tensor_set - the
        // proven kc/vc/tab pattern. Direct CPU writes into a pinned host buffer
        // fault past the first ~size/2 bytes on the R9700 driver (mapping ends at
        // the pointer), and device memory cannot take host stores at all.
        const size_t tk_b = (size_t) G*cap16*D*sizeof(ggml_fp16_t);
        // gh #116 mitigation: one SEPARATE device buffer per tile tensor instead
        // of one 487 MB buffer - the fault tracks the large mid-run allocation's
        // presence, so split it and see. Each buffer holds the whole tensor:
        // the tile tensors span every layer, one tk_b slice per layer.
        const size_t tk_all = ggml_nbytes(tk16_all);
        buf_tiles.reset(ggml_backend_buft_alloc_buffer(buft, tk_all));
        buf_tiles_v.reset(ggml_backend_buft_alloc_buffer(buft, tk_all));
        if (!buf_tiles || !buf_tiles_v) {
            LLAMA_LOG_WARN("%s: kvq f16 tiles: device allocation failed, the packed resident scan stays\n", __func__);
            tk16_all = nullptr;
            tv16_all = nullptr;
            ctx_tiles.reset();
        } else {
            tk16_all->data = ggml_backend_buffer_get_base(buf_tiles.get());
            tk16_all->buffer = buf_tiles.get();
            tv16_all->data = ggml_backend_buffer_get_base(buf_tiles_v.get());
            tv16_all->buffer = buf_tiles_v.get();
            tiles_stage.reset((uint8_t *) malloc(2*tk_all));
            if (!tiles_stage) {
                LLAMA_LOG_WARN("%s: kvq f16 tiles: staging malloc failed, the packed resident scan stays\n", __func__);
                buf_tiles.reset();
                buf_tiles_v.reset();
                tk16_all = nullptr;
                tv16_all = nullptr;
                ctx_tiles.reset();
            } else {
                memset(tiles_stage.get(), 0, 2*tk_all);
                ggml_backend_buffer_clear(buf_tiles.get(), 0);
                ggml_backend_buffer_clear(buf_tiles_v.get(), 0);
                tk16_nb2 = tk16_all->nb[2];
                tv16_nb2 = tv16_all->nb[2];
            for (auto & l : layers) {
                l.t.tk16 = tk16_all;
                l.t.tv16 = tv16_all;
            }
            LLAMA_LOG_INFO("%s: kvq f16 tiles: %d slot rows + gains per (layer, head), %.1f MiB (resident-set only) tk16ptr %p\n",
                    __func__, cap16, (2.0*(size_t) layers.size()*tk_b)/1048576.0, (void*)tk16_all);
            }
        }
        }
    }

    // CA-29: the device ridx starts as all-empty (-1) - the resident override is
    // off until the join uploads fill it (the host ring path)
    {
        std::vector<int32_t> empty((size_t) G*cap_tot*n_str, -1);
        ggml_backend_tensor_set(layers[0].t.ridx, empty.data(), 0, ggml_nbytes(layers[0].t.ridx));
        std::fill(h_ridx, h_ridx + (size_t) G*cap_tot*n_str, (int32_t) -1);
    }

    is_enabled = true;

    // the pinned-RAM budget print (review-checklist requirement)
    const size_t page_b   = pages->bytes(0);
    const size_t n_pg     = pages->n_pages();
    const size_t mir_b    = (size_t) 2*G*cap_tot*ROW*layers.size()*n_seq();
    const size_t stag_b   = ggml_backend_buffer_get_size(buf_pin.get());
    const size_t ring_b   = layers.size()*2*(size_t) n_cell*G*ROW;
    const size_t dev_b    = ggml_backend_buffer_get_size(buf_dev.get()) + ggml_backend_buffer_get_size(buf_codes.get()) +
        (buf_stage ? ggml_backend_buffer_get_size(buf_stage.get()) : 0);
    LLAMA_LOG_INFO("%s: kvq host tier: pages %lld x %.2f MiB = %.2f GiB (rows %.2f + codes %.2f + tables %.2f)\n",
            __func__, (long long) n_pg, page_b/1048576.0, (double) n_pg*page_b/1073741824.0,
            pages->bytes_rows(0)*n_pg/1073741824.0, pages->bytes_codes(0)*n_pg/1073741824.0, 0.0);
    LLAMA_LOG_INFO("%s: mirrors %.2f GiB, staging %.1f MiB, host ring %.2f GiB, total pinned %.2f GiB; device %.1f MiB\n",
            __func__, mir_b/1073741824.0, stag_b/1048576.0, ring_b/1073741824.0,
            (n_pg*page_b + mir_b + stag_b + ring_b)/1073741824.0, dev_b/1048576.0);
    LLAMA_LOG_INFO("%s: caps: host_max_bytes %.2f GiB, host_keep_bytes %.2f GiB\n",
            __func__, pages->max_host_bytes()/1073741824.0, pages->keep_host_bytes()/1073741824.0);
    LLAMA_LOG_INFO("%s: max_batch = %d, prefetch_n = %d, resident = %d, lead = %d\n",
            __func__, p.max_batch, p.prefetch_n, cap, p.lead);
    // CA-29 activation proof (leaf 07 greps this line): one line per enable
    LLAMA_LOG_INFO("kvq: store enabled, tier=%s, pages=%lld, pinned=%lld MiB\n",
            p.tier == LLAMA_KVQ_TIER_HOST ? "host" : "vram",
            (long long) pages->n_pages(),
            (long long) ((n_pg*page_b + mir_b + stag_b)/1048576));
    LLAMA_LOG_INFO("kvq: prefill window = %d\n", kvq_test_prefill_window());
    if (arc_enabled()) {
        LLAMA_LOG_INFO("kvq: arc graded residency enabled\n");
    }
    return true;
}

void llama_kvq_store::reset_resident(int32_t seq) {
    drop_pending();
    reset_base();
    if (backend_cp) {
        ggml_backend_synchronize(backend_cp.get());
    }
    for (auto & l : layers) {
        layer_seq & q = ls(seq, l);
        l.up_rec   = false;
        std::fill(q.ridx.begin(), q.ridx.end(), -1);
        std::fill(q.res.begin(), q.res.end(), 0);
        std::fill(q.slot_stamp.begin(), q.slot_stamp.end(), 0);
        q.stamp    = 0;
        q.pf_stamp = 0;
        l.fetch.clear();
        q.tiles_ok = false; // the tile writes re-arm with the residency epoch
        tiles_up   = false; // gh #116: the graph gate re-arms at the next tile_upload
        // gh #116 diagnostic: hold the gate shut forever - the tile buffer stays
        // allocated but graphs always take the packed path (isolates allocation
        // vs graph wiring as the fault trigger)
        static const bool graph_off = getenv("LLAMA_KVQ_TILE_GRAPH_OFF") != nullptr;
        if (graph_off) {
            return;
        }

        // the sinks are pinned rows; they are never requested, so they are not in the bitmap
        for (int32_t g = 0; g < G; ++g) {
            for (int32_t s = 0; s < n_sink; ++s) {
                q.ridx[(size_t) g*cap_tot + s] = s;
            }
        }
    }
}

void llama_kvq_store::set_n_host(int32_t seq, int32_t n) {
    seq_state & q = seqs[seq];
    GGML_ASSERT(n >= q.n_coarse && n <= n_rows_);
    if (n != q.n_host) {
        reset_base();
        GGML_ASSERT(n < q.n_host || q.st_ok >= n);
        if (n < q.n_host) {
            q.rg_ok = std::min(q.rg_ok, n);
        }
    }
    q.n_host = n;
}

void llama_kvq_store::set_n_coarse(int32_t seq, int32_t n) {
    join_publish(); // gh #64: never roll back past an in-flight publish
    seq_state & q = seqs[seq];
    GGML_ASSERT(n >= 0 && n <= n_rows_ && n <= std::max(q.n_host, q.n_coarse));
    if (n == q.n_coarse) {
        return;
    }
    drop_pending();
    reset_base();
    synchronize();
    if (n < q.n_coarse) {
        // the slots of the removed rows become empty, the sinks keep their slots
        for (auto & l : layers) {
            layer_seq & s_l = ls(seq, l);
            for (int32_t g = 0; g < G; ++g) {
                for (int32_t s = n_sink; s < cap_tot; ++s) {
                    if (s_l.ridx[(size_t) g*cap_tot + s] >= n) {
                        layer::forget(s_l, g, s, cap_tot, n_bmw);
                    }
                }
            }
        }
    }
    q.n_coarse = n;
}

void llama_kvq_store::drop_pending() {
    for (auto & l : layers) {
        if (l.pending) {
            drop(l);
        }
    }
}

void llama_kvq_store::wait_mirrors() {
    if (!work) {
        return;
    }
    for (auto & l : layers) {
        work->wait_mirror(l);
    }
}

void llama_kvq_store::reset_base() {
    if (!backend_bu) {
        return;
    }
    wait_mirrors();
    ggml_backend_synchronize(backend_bu.get());
    for (auto & l : layers) {
        l.base_rec = false;
        l.tb_rec   = false;
        l.tb_ready = false;
    }
}

// the ring rows of the positions [p0, p1) became resident or moved slots: refresh
// the pinned mirror cells and decode them into the f16 tiles of the JOIN path.
// The tiles are shared across layers (indexed by li, S=1 ship config), so layer 0
// carries the write for all of them.
void llama_kvq_store::refresh_tiles_from_ring(int32_t seq, int32_t p0, int32_t p1) {
    if (!tk16_all || p1 <= p0) {
        LLAMA_LOG_INFO("%s: kvq tile refresh skip: tk %d p0 %d p1 %d\n", __func__, (int)(tk16_all!=nullptr), p0, p1);
        return;
    }
    LLAMA_LOG_INFO("%s: kvq tile refresh [%d,%d)\n", __func__, p0, p1);
    layer & l = layers[0];
    layer_seq & q = ls(seq, l);
    const size_t nb1  = (size_t) G*ROW;
    const size_t nb_kv = (size_t) G*cap_tot*ROW;
    for (int32_t p = p0; p < p1; ++p) {
        const int32_t slot = p < n_sink ? p : n_sink + (p - n_sink) % cap;
        const uint8_t * rk = (const uint8_t *) l.k_cache->data + (size_t) (p % n_cell)*nb1;
        const uint8_t * rv = (const uint8_t *) l.v_cache->data + (size_t) (p % n_cell)*nb1;
        for (int32_t g = 0; g < G; ++g) {
            uint8_t * mk = q.mirror + ((size_t) g*cap_tot + slot)*ROW;
            memcpy(mk,         rk + (size_t) g*ROW, ROW);
            memcpy(mk + nb_kv, rv + (size_t) g*ROW, ROW);
            ggml_fp16_t * tk = stage_tk()
                + (size_t) l.li*((size_t) G*cap16*D)
                + (size_t) g*((size_t) cap16*D) + (size_t) slot*(size_t) D;
            ggml_fp16_t * tv = stage_tv()
                + (size_t) l.li*((size_t) G*cap16*D)
                + (size_t) g*((size_t) cap16*D);
            llama_kvq_store::kvq_test_write_tile_row_pair(mk, mk + nb_kv, D, slot, cap16, tk, tv);
            stat_tile_rows++;
        }
    }
    q.tiles_ok = true;
    // the JOIN wrote staging slices: upload this layer's tiles to the device
    tile_upload(l);
}


void llama_kvq_store::write_mirror(layer & l) {
    const size_t nb_kv = (size_t) G*cap_tot*ROW;
    for (size_t i = 0; i < l.fetch.size(); ++i) {
        const kvq_fetch & f = l.fetch[i];
        uint8_t * dst = ls(ub_seq[f.st], l).mirror + ((size_t) f.g*cap_tot + f.slot)*ROW;
        memcpy(dst,         h_stage + 2*i*ROW,       ROW);
        memcpy(dst + nb_kv, h_stage + (2*i + 1)*ROW, ROW);
    }
}

// issue #67 round 3: the f16 resident tiles of one layer, rows (g, slot, row) fresh
// (dequant from the pinned mirror) or stale (zero fill, the ridx gate keeps them dead).
// The tile layout matches the WMMA feeds of ggml/src/ggml-cuda/kvq-attn-wmma.cu:
// tk16 row-major [D, cap16] (the V gain words in the last tile row, cap16 - 1),
// tv16 dim-major [cap16, D]. V rows go only into tv16: tk16 has no V mirror
// (the gh #67 round 3 OOB wrote them one row past the per-head plane).
void llama_kvq_store::write_tile_rows(layer & l, int32_t seq, const std::vector<std::array<int32_t, 3>> & rows, bool fresh) {
    if (!tk16_all) {
        return;
    }
    const size_t nb_kv   = (size_t) G*cap_tot*ROW;
    layer_seq & q = ls(seq, l);
    for (const auto & r : rows) {
        const int32_t g    = r[0];
        const int32_t slot = r[1];
        ggml_fp16_t * tk = stage_tk()
            + (size_t) l.li*((size_t) G*cap16*D)
            + (size_t) g*((size_t) cap16*D) + (size_t) slot*(size_t) D;
        ggml_fp16_t * tv = stage_tv()
            + (size_t) l.li*((size_t) G*cap16*D)
            + (size_t) g*((size_t) cap16*D);
        if (!fresh) {
            memset(tk, 0, (size_t) D*sizeof(ggml_fp16_t));
            for (int32_t i = 0; i < D; i++) {
                tv[(size_t) i*cap16 + slot] = 0;
            }
            stat_tile_stale++;
            continue;
        }
        // the mirror holds [G][cap_tot] K rows then V rows; sinks included (row = slot)
        const uint8_t * mk = q.mirror + ((size_t) g*cap_tot + slot)*ROW;
        const uint8_t * mv = mk + nb_kv;
        llama_kvq_store::kvq_test_write_tile_row_pair(mk, mv, D, slot, cap16, tk, tv);
        stat_tile_rows++;
    }
    tile_upload(l);
}

// upload one layer's staging tile slices to the device tiles (the HIP kernel
// reads the device copies; the CPU decode writes the staging mirror)
// gh #116 ordering: the flag drops BEFORE the copies enqueue and re-arms only
// after both tensor_set calls return (each is a stream-synchronized H2D). The
// graph gate (graph_tile_tensors) then never hands tk16/tv16 to a build while
// an async copy targets the tile buffer - the buffer is either settled or not
// referenced by any graph being built. ggml_backend_synchronize drains every
// graph the previous build already enqueued, so no graph can still be reading
// the buffer when the copies run either.
void llama_kvq_store::tile_upload(layer & l) {
    if (!tiles_stage || !buf_tiles) {
        return;
    }
    // gh #116 diagnostic: skip the device upload entirely - the tiles stay zero
    // and the ridx gate keeps every slot dead, isolating buffer presence from
    // upload activity
    static const bool up_off = getenv("LLAMA_KVQ_TILE_UPLOAD_OFF") != nullptr;
    if (up_off) {
        return;
    }
    tiles_up.store(false, std::memory_order_release);
    if (backend_main) {
        ggml_backend_synchronize(backend_main);
    }
    kvq_test_tile_upload(l.t.tk16, l.t.tv16, tiles_stage.get(), l.li, G, cap16, D);
    tiles_up.store(true, std::memory_order_release);
}

void llama_kvq_store::issue_base(layer & l, ggml_backend_event_t ev, ggml_backend_t bu) {
    if (ev) {
        ggml_backend_event_wait(bu, ev);
    }
    const size_t n = (size_t) 2*G*cap_tot*ROW;
    for (int r = 0; r < up_rep; ++r) {
        for (int32_t s = 0; s < ub_n; ++s) {
            ggml_backend_tensor_set_async(bu, l.t.rkv_h, ls(ub_seq[s], l).mirror, s*n, n);
            // issue #67 round 3: the f16 tiles ride the same upload stream right
            // behind the rows they mirror (this layer's slice, staging -> device)
            // source from the staging mirror: tk16_all->data is the device buffer
            // base (split-alloc), not a host staging slice
            if (tk16_all) {
                const size_t lay_b = (size_t) G*cap16*D*sizeof(ggml_fp16_t);
                ggml_backend_tensor_set_async(bu, l.t.tk16, (const uint8_t *) stage_tk() + (size_t) l.li*lay_b,
                        (size_t) l.li*lay_b, lay_b);
                ggml_backend_tensor_set_async(bu, l.t.tv16, (const uint8_t *) stage_tv() + (size_t) l.li*lay_b,
                        (size_t) l.li*lay_b, lay_b);
            }
        }
    }
    ggml_backend_event_record(l.ev_base.get(), bu);
    l.base_rec = true;
}

void llama_kvq_store::issue_tail(layer & l, ggml_backend_event_t ev, ggml_backend_t stream) {
    if (ev) {
        ggml_backend_event_wait(stream, ev);
    }
    if (stream != backend_cp.get() && !ring) {
        // the readback of the previous user of the buffer (ring mode: no
        // read_ring runs, ev_rb is never recorded, the main-stream order is enough)
        ggml_backend_event_wait(stream, layers[l.tb_prev].ev_rb.get());
    }
    const tail_buf & tb = tbufs[l.tbuf];
    const size_t nb1 = (size_t) G*ROW;
    // the occupied cells only: uploading all cells cost 0.25 - 0.8 ms per verify batch (measured)
    for (int r = 0; r < up_rep; ++r) {
        for (int32_t s = 0; s < ub_n; ++s) {
            const int64_t lo  = tb_lo[s].load();
            const int64_t hi  = tb_hi[s].load();
            kvq_cell_runs(n_cell, lo, hi, [&](int64_t c, int64_t n) {
                ggml_backend_tensor_set_async(stream, tb.k, (const uint8_t *) l.k_cache->data + c*nb1, (size_t) s*n_cell*nb1 + c*nb1, n*nb1);
                ggml_backend_tensor_set_async(stream, tb.v, (const uint8_t *) l.v_cache->data + c*nb1, (size_t) s*n_cell*nb1 + c*nb1, n*nb1);
            });
        }
    }
    ggml_backend_event_record(l.ev_tb.get(), stream);
    l.tb_rec = true;
}

void llama_kvq_store::read_ring(layer & l) {
    ggml_backend_t cp = backend_cp.get();
    ggml_backend_event_wait(cp, l.ev_cpy.get());
    const tail_buf & tb = tbufs[l.tbuf];
    const size_t nb1 = (size_t) G*ROW;
    for (int32_t s = 0; s < ub_n; ++s) {
        const size_t dof = (size_t) s*n_cell*nb1;
        kvq_cell_runs(n_cell, ub_lo[s], ub_hi[s], [&](int64_t c, int64_t n) {
            ggml_backend_tensor_get_async(cp, tb.k, (uint8_t *) l.k_cache->data + c*nb1, dof + c*nb1, n*nb1);
            ggml_backend_tensor_get_async(cp, tb.v, (uint8_t *) l.v_cache->data + c*nb1, dof + c*nb1, n*nb1);
        });
    }
    ggml_backend_event_record(l.ev_rb.get(), cp);
}

void llama_kvq_store::ring_copy(int32_t sq, bool to_store, int32_t p0, int32_t p1) {
    if (p1 <= p0) {
        return;
    }
    const double t0 = kvq_now();
    const size_t nb1 = (size_t) G*ROW;
    for (auto & l : layers) {
        const uint8_t * rk = (const uint8_t *) l.k_cache->data;
        const uint8_t * rv = (const uint8_t *) l.v_cache->data;
        for (int32_t p = p0; p < p1; ++p) {
            for (int32_t g = 0; g < G; ++g) {
                const uint8_t * s = row_ptr(sq, l.li, g, p);
                if (to_store) {
                    memcpy((uint8_t *) s,         rk + (p % n_cell)*nb1 + g*ROW, ROW);
                    memcpy((uint8_t *) (s + ROW), rv + (p % n_cell)*nb1 + g*ROW, ROW);
                } else {
                    memcpy((uint8_t *) rk + (p % n_cell)*nb1 + g*ROW, s,       ROW);
                    memcpy((uint8_t *) rv + (p % n_cell)*nb1 + g*ROW, s + ROW, ROW);
                }
            }
        }
    }
    LLAMA_LOG_DEBUG("%s: positions [%d, %d) %s in %.3f ms\n", __func__, p0, p1, to_store ? "to the host store" : "to the host ring", 1e3*(kvq_now() - t0));
}

void llama_kvq_store::sync_store(int32_t seq, int32_t n) {
    seq_state & q = seqs[seq];
    if (q.st_ok >= n) {
        return;
    }
    synchronize();
    GGML_ASSERT(q.rg_ok >= n);
    ring_copy(seq, true, std::max(q.st_ok, q.n_host), n);
    q.st_ok = n;
}

void llama_kvq_store::sync_ring(int32_t seq, int32_t n) {
    seq_state & q = seqs[seq];
    if (q.rg_ok >= n) {
        return;
    }
    // the queued tail uploads read the host ring
    reset_base();
    synchronize();
    GGML_ASSERT(q.st_ok >= n);
    ring_copy(seq, false, std::max(q.rg_ok, q.n_host), n);
    q.rg_ok = n;
}

int64_t llama_kvq_store::n_req(int64_t n_top, int64_t L) const {
    return std::min<int64_t>(cap, n_top*L);
}

void llama_kvq_store::flush_ubatch() {
    n_tokens += ub_tokens;
    ub_tokens = 0;
}

void llama_kvq_store::use_seq(int32_t s) {
    use_streams(&s, 1);
}

// the streams of the ubatch: sequence ids[i] is stream i
void llama_kvq_store::use_streams(const int32_t * ids, int32_t n) {
    GGML_ASSERT(n >= 1 && n <= n_str);
    bool same = n == ub_n;
    for (int32_t i = 0; i < n && same; ++i) {
        same = ids[i] == ub_seq[i];
    }
    for (int32_t i = 0; i < n; ++i) {
        GGML_ASSERT(ids[i] >= 0 && ids[i] < n_seq());
    }
    if (same) {
        return;
    }
    // the prefetches, the base uploads and the mirror writes of the ubatch before work on its sequence
    drop_pending();
    reset_base();
    for (auto & l : layers) {
        if (l.own) {
            l.own_stale = true;
            l.own_sinks = false;
        }
    }
    cur = ids[0];
    ub_n = n;
    for (int32_t i = 0; i < n; ++i) {
        ub_seq[i] = ids[i];
    }
}

bool llama_kvq_store::poll(const llama_ubatch & b, llama_kv_cache & kv) {
    GGML_UNUSED(kv);
    // host-side bookkeeping before each packed graph (C7, CA-29): one sequence,
    // one consecutive run of positions; any miss keeps the graph dense (G9)
    if (!is_enabled) {
        is_packed = false;
        return false;
    }
    const int32_t n = b.n_tokens;

    int32_t seq_id = -1;
    int32_t p0 = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (b.n_seq_id[i] != 1) {
            is_packed = false;
            return false;
        }
        const int32_t s = b.seq_id[i][0];
        if (seq_id < 0) {
            seq_id = s;
            p0 = b.pos[i];
        } else if (s != seq_id || b.pos[i] != p0 + i) {
            is_packed = false;
            return false;
        }
    }
    const int32_t p1 = p0 + n;
    if (seq_id < 0 || seq_id >= n_seq() || n > 64 || p1 > n_rows_) {
        is_packed = false;
        return false;
    }

    use_seq(seq_id);
    flush_ubatch();
    ub_tokens = n;
    n_ubatch++;

    seq_state & q = seqs[seq_id];
    ub_lo[0] = p0;
    ub_hi[0] = p1;
    if (ring) {
        // CA-29 minimal wiring: the graph's cpy_k/cpy_v CPU nodes write the new
        // rows straight into the pinned ring (the cache buffer IS the ring after
        // move_bufs); whole chunks below the ubatch are published to the coarse
        // tier by publish_chunks (T=1 residency), the rest rides the tail window.
        q.rg_ok = p1;
        q.st_ok = p1;
        // gh #66: the graphs read the tail window [n_coarse, p1) only (published rows
        // live in kc/vc). While positions continue from the last upload, the device
        // tail buffer already holds [n_coarse, tb_wm), so push just [tb_wm, p1); any
        // discontinuity re-uploads the window once. The old full-window upload cost
        // ~4.1 ms/token per 1K ring cells over the host ring.
        const int64_t prev = q.tb_wm;
        tb_lo[0].store(p0 == prev ? prev : std::min<int64_t>(q.n_coarse, p1));
        tb_hi[0].store(p1);
        q.tb_wm = p1;
        for (auto & l : layers) {
            l.tb_rec = false; // one tail upload per graph, fired by the join trigger
        }
        publish_chunks(seq_id);
    }
    is_packed = true;
    epoch++;
    return true;
}


// gh #126: publish on the prefill path. The rows below p0 were written into
// the ring by earlier prefill ubatches' set_rows nodes; a device sync makes
// them host-visible before the page-mirror copy. ub_lo/ub_hi ride the same
// slots the decode poll uses (they are re-set on the next poll); is_packed
// stays false - the prefill graph is dense whatever happens here.
void llama_kvq_store::prefill_poll(int32_t seq, int32_t p0, int32_t p1) {
    if (!is_enabled || !ring || seq < 0 || seq >= n_seq()) {
        return;
    }
    seq_state & q = seqs[seq];
    if (!kvq_test_prefill_publish(is_enabled, ring,
                pub_state.load(std::memory_order_acquire) == 1,
                p0, p1, n_cell, q.n_coarse, n_crow)) {
        return;
    }
    ub_lo[0] = p0;
    ub_hi[0] = p1;
    synchronize();
    publish_chunks(seq);
}

// gh #126: async variant of prefill_poll. Same gate, then publish_chunks: the
// gh #64 async handoff enqueues the fit + uploads on the worker, so the prefill
// caller never runs them. Until the worker's publish joins, the new rows ride
// the precise tail window. One publish is in flight at a time: while it fits,
// the new rows stay precise (the next poll joins it first). LLAMA_KVQ_PREFILL_SYNC
// in the env restores the old blocking path bit-for-bit. KVQ_PREFILL_WINDOW
// paces the window: 0 = the sync path, 1 = join the in-flight publish before
// each enqueue (bounded wait), >= 2 = the single-flight bail.
void llama_kvq_store::prefill_poll_async(int32_t seq, int32_t p0, int32_t p1) {
    if (!is_enabled || !ring || seq < 0 || seq >= n_seq()) {
        return;
    }
    static const bool sync_prefill = getenv("LLAMA_KVQ_PREFILL_SYNC") != nullptr;
    static const int32_t window    = kvq_test_prefill_window();
    if (sync_prefill || window == 0) {
        prefill_poll(seq, p0, p1);
        return;
    }
    // single-flight: the window is full while a publish fits. window == 1 joins
    // the oldest first (bounded wait), window >= 2 leaves the rows precise for
    // the next poll. A finished publish applies / clears before extending.
    const int32_t st = pub_state.load(std::memory_order_acquire);
    if (st != 0) {
        if (st == 1) {
            if (window <= 1) {
                join_publish();
            } else {
                return;
            }
        } else {
            join_publish();
        }
    }
    seq_state & q = seqs[seq];
    if (!kvq_test_prefill_publish(is_enabled, ring,
                pub_state.load(std::memory_order_acquire) == 1,
                p0, p1, n_cell, q.n_coarse, n_crow)) {
        return;
    }
    ub_lo[0] = p0;
    ub_hi[0] = p1;
    // the ring rows below the boundary were written by the previous prefill
    // graph on the device: the drain keeps the page-mirror copy host-visible
    synchronize();
    publish_chunks(seq);
}

// more requested rows than slots: the n_u rows with the largest max score over the positions stay requested, ties by row
void llama_kvq_store::cut_request(layer & l, layer_seq & q, int32_t st, int32_t g, int64_t n_u) {
    uint64_t * rq = q.req.data() + g*n_bmw;
    int64_t n = 0;
    for (int64_t w = 0; w < n_bmw; ++w) {
        n += kvq_popcount(rq[w]);
    }
    if (n <= n_u) {
        return;
    }
    const int64_t n_top = l.n_top;
    const int64_t L     = l.n_pos;
    const int32_t n_coarse_ = seqs[ub_seq[st]].n_coarse;
    std::vector<kvq_cand> & u = l.cand;
    u.clear();
    for (int64_t p = 0; p < L; ++p) {
        const int64_t o = (g + G*(p + L*st))*n_top;
        for (int64_t i = 0; i < n_top; ++i) {
            // issue #108: the same filter as plan_stream, a stale or padded entry
            // must not land in the request bitmap
            if (!kvq_test_pf_sel_ok(l.h_sel[o + i], n_sink, n_coarse_)) {
                continue;
            }
            u.push_back({ l.h_sel[o + i], l.h_val[o + i] });
        }
    }
    kvq_sort_rows(u, n_rows_);
    size_t m = 0;
    for (const kvq_cand & c : u) {
        if (m > 0 && u[m - 1].row == c.row) {
            u[m - 1].val = std::max(u[m - 1].val, c.val);
        } else {
            u[m++] = c;
        }
    }
    u.resize(m);
    std::nth_element(u.begin(), u.begin() + n_u, u.end(), [](const kvq_cand & a, const kvq_cand & b) {
        return a.val > b.val || (a.val == b.val && a.row < b.row);
    });
    std::fill(rq, rq + n_bmw, 0);
    for (int64_t i = 0; i < n_u; ++i) {
        kvq_bit_set(rq, u[i].row);
    }
    if (arc_on) {
        // arc v1 fused signal update (design 4.2/D3): fold the cut evidence
        // into the per-chunk counters here, on the worker thread, no new
        // pass and no device work. env-off -> the pass above is untouched.
        const layer_seq & qs = ls(ub_seq[st], l);
        for (const kvq_cand & c : u) {
            arc_state.update(c.row/n_crow, c.val, kvq_bit(qs.res.data() + ((size_t) g)*n_bmw, c.row));
        }
    }
}

// arc v1 victim ranking (design 4.4): the lowest (score_ewma, now - stamp)
// slot among the evictable slots; sinks and the trash slot are outside the
// pool by construction, a q.req row is skipped explicitly (I1/I2). Returns
// -1 when no evictable slot exists.
int32_t llama_kvq_store::arc_pick_victim(const int32_t * ridx, const uint64_t * req,
        const uint32_t * slot_stamp, const float * score_chunk,
        int32_t n_sink, int32_t cap, int32_t n_bmw, uint32_t now, int32_t n_miss) const {
    (void) n_miss; // one victim per call; the caller loops
    (void) n_bmw;  // the bitmap words: req rows are tested directly
    int32_t best      = -1;
    float   best_s    = 0.0f;
    uint32_t best_age = 0;
    for (int32_t s = n_sink; s < n_sink + cap; ++s) {
        const int32_t row = ridx[s];
        if (row >= 0 && kvq_bit(req, std::max(row, 0))) {
            continue; // requested this ubatch: never a victim (I2);
                      // an EMPTY slot is the ideal victim (first-fill):
                      // nothing to drop, score 0, age max
        }
        const float    score = row < 0 ? 0.0f : score_chunk[row/n_crow];
        const uint32_t age   = row < 0 ? UINT32_MAX : now - slot_stamp[s];
        if (best < 0 || score < best_s || (score == best_s && age > best_age)) {
            best      = s;
            best_s    = score;
            best_age  = age;
        }
    }
    return best;
}

// D6: the hysteresis bar per chunk from the existing adaptive-bits position
// classes (arc_cfg parsed once at init): the sink chunk (class 0) never
// re-admits on ghost evidence, window/aged admit at >= 2
int32_t llama_kvq_store::arc_ghost_bar(int32_t chunk_idx) const {
    const int32_t cls = kvq_adaptive_class(chunk_idx, 0, n_chunk, arc_cfg);
    return cls == 0 ? 65535 : 2;
}

// SC3 gate helper (C1): exact integer sum of two partial stat blocks
llama_kvq_store::kvq_arc_stats llama_kvq_store::kvq_test_arc_stats_accum(const kvq_arc_stats & a, const kvq_arc_stats & b) {
    kvq_arc_stats s;
    s.pf_fires    = a.pf_fires    + b.pf_fires;
    s.pf_rows     = a.pf_rows     + b.pf_rows;
    s.req_rows    = a.req_rows    + b.req_rows;
    s.miss_rows   = a.miss_rows   + b.miss_rows;
    s.admitted    = a.admitted    + b.admitted;
    s.denied      = a.denied      + b.denied;
    s.ghost_bumps = a.ghost_bumps + b.ghost_bumps;
    return s;
}

// arc v1 admission filter (design 4.3): pass-through while the resident set
// has room; arc_overflow is set by place() when the misses exceed the free
// pool. On overflow a chunk is denied until its ghost_hits reach the D6 bar
// (the hysteresis: one cold sweep cannot evict the hot set)
bool llama_kvq_store::arc_admit(int32_t chunk_idx) {
    if (!arc_overflow) {
        return true;
    }
    const int32_t c = chunk_idx;
    if (c < 0 || c >= (int32_t) arc_state.ghost_hits.size()) {
        return true;
    }
    return arc_state.ghost_hits[(size_t) c] >= arc_ghost_bar(c);
}

// the rows of l.miss (by row, not resident) go to free slots: a slot is free if its row is not in l.req
// the free slots of the oldest requests first, then by slot, so the slot of a row does not depend on
// the order of the selection; the slots of the requested rows get the stamp now; l.req is cleared
void llama_kvq_store::place(layer & l, layer_seq & q, int32_t g, uint32_t now) {
    uint64_t * rq = q.req.data() + g*n_bmw;
    const size_t o = (size_t) g*cap_tot;

    if (!arc_enabled()) {
        // identity (CB2): the env-off path is exactly today's placement
        l.free_s.resize(cap + 1);
        l.free_age.resize(cap + 1);
        int32_t  * fs = l.free_s.data();
        uint8_t  * fa = l.free_age.data();
        uint32_t * ss = q.slot_stamp.data() + o;
        int64_t    nf = 0;
        for (int32_t s = n_sink; s < n_sink + cap; ++s) {
            const int32_t  row = q.ridx[o + s];
            const bool     in  = (row >= 0) & kvq_bit(rq, std::max(row, 0));
            const uint32_t st  = ss[s];
            ss[s]  = in ? now : st;
            fs[nf] = s;
            fa[nf] = row < 0 ? 255 : (uint8_t) std::min<uint32_t>(255, now - st);
            nf += !in;
        }
        std::fill(rq, rq + n_bmw, 0);

        const int64_t n_miss = (int64_t) l.miss.size();
        GGML_ASSERT(nf >= n_miss);
        if (n_miss == 0) {
            return;
        }
        // the age a of the youngest free slot that is taken
        int64_t hist[256] = { 0 };
        for (int64_t j = 0; j < nf; ++j) {
            hist[fa[j]]++;
        }
        int     a     = 255;
        int64_t n_old = 0;
        while (n_old + hist[a] < n_miss) {
            n_old += hist[a--];
        }
        // the free slots older than a, then the first ones of age a, each in slot order
        l.pick.resize(cap + 1);
        int32_t * pk = l.pick.data();
        int64_t   np = 0;
        for (int64_t j = 0; j < nf; ++j) {
            pk[np] = fs[j];
            np += fa[j] > a;
        }
        for (int64_t j = 0; j < nf; ++j) {
            pk[np] = fs[j];
            np += (fa[j] == a) & (np < n_miss);
        }
        GGML_ASSERT(np == n_miss);
        for (int64_t k = 0; k < n_miss; ++k) {
            l.assign(q, g, pk[k], l.miss[k], cap_tot, n_bmw);
        }
        return;
    }

    // arc v1 (design 4.4): stamps of the req-resident rows refresh as today,
    // then each miss evicts the lowest (score, LRU) evictable slot. Sinks and
    // the trash slot are outside the pool by the slot bounds, a q.req row is
    // skipped inside arc_pick_victim (I1/I2). Scores ride arc_state (leaf 03
    // feeds the EWMA; zero scores reduce the ranking to pure LRU).
    l.arc_req.assign((size_t) n_bmw, 0);
    std::copy(rq, rq + n_bmw, l.arc_req.data());
    uint32_t * ss = q.slot_stamp.data() + o;
    int64_t  n_free = 0;
    for (int32_t s = n_sink; s < n_sink + cap; ++s) {
        const int32_t row = q.ridx[o + s];
        const bool    in  = (row >= 0) & kvq_bit(rq, std::max(row, 0));
        ss[s] = in ? now : ss[s];
        n_free += !in;
    }
    int64_t n_req = 0;
    for (int64_t w = 0; w < n_bmw; ++w) {
        n_req += kvq_popcount(rq[w]);
    }
    std::fill(rq, rq + n_bmw, 0);

    const int64_t n_miss = (int64_t) l.miss.size();
    const int64_t n_admit = std::min(n_miss, n_free);
    // admission filter (design 4.3): on overflow only n_admit misses take
    // slots, the rest stay WARM (servable via the coarse codes); arc_admit
    // denies a chunk until its ghost_hits reach the D6 bar, and each denied
    // miss bumps its chunk's ghost counter (design 4.3: denied admission IS
    // ghost evidence - the hysteresis opens after a second denial)
    arc_overflow = n_admit < n_miss;
    int64_t admitted = 0;
    int64_t denied   = 0;
    int64_t bumps    = 0;
    for (int64_t k = 0; k < n_miss && admitted < n_admit; ++k) {
        const int32_t c = l.miss[(size_t) k]/n_crow;
        if (!arc_admit(c)) {
            arc_state.ghost_bump(c);
            ++denied;
            ++bumps;
            continue;
        }
        const int32_t s = arc_pick_victim(q.ridx.data() + o, l.arc_req.data(), ss,
                arc_state.score_ewma.data(), n_sink, cap, (int32_t) n_bmw, now, 1);
        GGML_ASSERT(s >= 0);
        layer::forget(q, g, s, cap_tot, n_bmw);
        l.assign(q, g, s, l.miss[k], cap_tot, n_bmw);
        ++admitted;
    }
    // SC3 stats (arc-on only): req/miss/pf partition this placement's rows -
    // pf_rows = req - miss (served from resident slots, no fetch), so
    // pf_rows + miss_rows == req_rows holds exactly. admitted/denied are the
    // admission-filter outcomes over the miss set. fires = arc-on placements.
    arc_stats_m.pf_fires   += 1;
    arc_stats_m.req_rows   += n_req;
    arc_stats_m.miss_rows  += n_miss;
    arc_stats_m.pf_rows    += n_req - n_miss;
    arc_stats_m.admitted   += admitted;
    arc_stats_m.denied     += denied;
    arc_stats_m.ghost_bumps += bumps;
}

// the plan of every stream of the ubatch, one after the other
void llama_kvq_store::plan_prefetch(layer & l) {
    l.fetch.clear();
    for (int32_t s = 0; s < ub_n; ++s) {
        l.plan_s = s;
        plan_stream(l, s);
    }
    l.plan_s = 0;
}

void llama_kvq_store::plan_stream(layer & l, int32_t st) {
    layer_seq & q = ls(ub_seq[st], l);
    const int32_t n_coarse_ = seqs[ub_seq[st]].n_coarse;

    const int64_t n_top = l.n_top;
    const int64_t L     = l.n_pos;
    const bool    cut   = pf_scores(n_top, L);

    const uint32_t now = ++q.stamp;

    q.pf_stamp = now;
    for (int32_t g = 0; g < G; ++g) {
        // the union over the positions; the order of top_k on the device is not fixed (atomics), the bitmap does not keep it
        uint64_t * rq = q.req.data() + g*n_bmw;
        for (int64_t p = 0; p < L; ++p) {
            const int32_t * sel = l.h_sel + (g + G*(p + L*st))*n_top;
            for (int64_t i = 0; i < n_top; ++i) {
                // issue #108: a declined or stale readback pads slots with values
                // outside the coarse window of this stream (the -1 drop, a padded
                // tail stripe row, an old n_coarse). Drop those, never abort.
                if (!kvq_test_pf_sel_ok(sel[i], n_sink, n_coarse_)) {
                    continue;
                }
                kvq_bit_set(rq, sel[i]);
            }
        }
        if (cut) {
            cut_request(l, q, st, g, n_req(n_top, L));
        }
        const uint64_t * rb = q.res.data() + g*n_bmw;
        l.miss.clear();
        for (int64_t w = 0; w < n_bmw; ++w) {
            if (rq[w] == 0) {
                continue;
            }
            for (uint64_t m = rq[w] & ~rb[w]; m != 0; m &= m - 1) {
                l.miss.push_back((int32_t) (64*w + kvq_ctz64(m)));
            }
        }
        place(l, q, g, now);
    }
}

// rows, slot list and ridx of the last plan to the pinned staging
void llama_kvq_store::gather(layer & l, int64_t n_rows_st) {
    const int64_t n = (int64_t) l.fetch.size();
    GGML_ASSERT(2*n <= n_rows_st && n_rows_st <= n_stage);

    // the previous upload of this layer
    if (l.up_rec) {
        ggml_backend_event_synchronize(l.ev_up.get());
        l.up_rec = false;
    }

    pool->run(l.fetch.data(), n, h_stage, this, cur, l.li);

    // the slot of stream s: the slice s of the resident rows, K then V
    for (int64_t i = 0; i < n; ++i) {
        const int64_t s = l.fetch[i].st;
        h_slots[2*i]     = (int32_t) (((2*s + 0)*G + l.fetch[i].g)*cap_tot + l.fetch[i].slot);
        h_slots[2*i + 1] = (int32_t) (((2*s + 1)*G + l.fetch[i].g)*cap_tot + l.fetch[i].slot);
    }
    fill_ridx(l);
}

// the ridx of layer l of every stream of the ubatch to the pinned block
void llama_kvq_store::fill_ridx(layer & l) {
    if (!ring) {
        // the minimal CA-29 wiring: no host ring, no residency - the attention
        // runs over the tail views only, every resident slot reads as empty
        std::fill(h_ridx, h_ridx + (size_t) G*cap_tot*n_str, (int32_t) -1);
        return;
    }
    for (int32_t s = 0; s < ub_n; ++s) {
        const layer_seq & q = ls(ub_seq[s], l);
        memcpy(h_ridx + (size_t) s*G*cap_tot, q.ridx.data(), q.ridx.size()*sizeof(int32_t));
    }
}

// on the stream of backend, after the previous readers of stage, slots and ridx of the layer
void llama_kvq_store::upload(ggml_backend_t backend, layer & l) {
    const int64_t n      = (int64_t) l.fetch.size();
    const int64_t n_list = std::max<int64_t>(2*n, slots_hi);
    for (int64_t j = 2*n; j < n_list; ++j) {
        h_slots[j] = trash_row(j);
    }

    // ridx, the whole slot list and the rows in one copy of the block
    slots_hi = 2*n;
    if (n > 0) {
        stat_rows += n; // gh #40: rows fetched into the resident slots
        l.n_pub++;      // fetch_state -> 2 (active)
    }
    const size_t nb = off_stage + 2*n*ROW;
    if (ub_n == n_str) {
        ggml_backend_tensor_set_async(backend, jblk, h_ridx, 0, nb);
    } else {
        ggml_backend_tensor_set_async(backend, jblk, h_ridx, 0, (size_t) ub_n*G*cap_tot*sizeof(int32_t));
        ggml_backend_tensor_set_async(backend, jblk, (const uint8_t *) h_ridx + off_slots, off_slots, nb - off_slots);
    }
    ggml_backend_event_record(l.ev_up.get(), backend);
    l.up_rec = true;
}

// worker thread
void llama_kvq_store::run_prefetch(layer & l) {
    ggml_backend_event_synchronize(l.ev_read.get());
    plan_prefetch(l);
    gather(l, 2*G*n_req(l.n_top, l.n_pos)*ub_n);
}

void llama_kvq_store::wait(layer & l) {
    GGML_ASSERT(l.pending);
    work->wait(l);
    l.pending = false;
}

// forgets the rows of a prefetch that was not joined, the device has the previous ridx
void llama_kvq_store::drop(layer & l) {
    wait(l);
    work->mark_joined(l);
    work->wait_mirror(l);
    for (const auto & f : l.fetch) {
        layer::forget(ls(ub_seq[f.st], l), f.g, f.slot, cap_tot, n_bmw);
    }
    l.fetch.clear();
    ggml_backend_synchronize(backend_cp.get());
    l.up_rec = false;
    // the base uploads queued for the next joins may be stale now (the buffers are shared)
    reset_base();
}

bool llama_kvq_store::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    const auto it = trig_of.find(src);
    if (it == trig_of.end()) {
        return false; // not a trigger: the normal weight-copy path
    }
    layer & l = layers[it->second.first];
    const int kind = it->second.second;
    LLAMA_LOG_INFO("kvq-dbg: copy hit layer %d kind %d ring %d tk16 %d\n",
            (int) it->second.first, kind, (int) ring, (int)(tk16_all != nullptr));

    if (kind == KIND_JOIN) {
        if (ring) {
            // CA-29 minimal wiring: residency is off (the device ridx stays -1),
            // the graph wrote the new rows into the pinned ring cells (the cache
            // IS the ring after move_bufs). Upload this layer's ring window to
            // its device tail buffer ON THE MAIN STREAM: stream order puts it
            // after the CPU cell-writes (earlier split) and after the previous
            // user of the rotating buffer read it, then before the attention.
            ggml_backend_event_record(l.ev_sel.get(), backend);
            if (!l.tb_rec) {
                ggml_backend_event_record(l.ev_cpy.get(), backend);
                issue_tail(l, l.ev_cpy.get(), backend);
                l.tb_rec = true; // one upload per graph; poll re-arms per ubatch
            }
            if (l.pending) {
                // gh #40 round 2: ring mode has no scatter consumer yet (leaf 05);
                // join the job and undo the plan, so the next graph may place
                // the anchor again (the mirror write never reaches ridx here)
                wait(l);
                work->mark_joined(l);
                work->wait_mirror(l);
                for (const auto & f : l.fetch) {
                    layer::forget(ls(ub_seq[f.st], l), f.g, f.slot, cap_tot, n_bmw);
                }
                l.fetch.clear();
            }
            // issue #67 round 3 (CA-63): the publish pass is the deterministic
            // tile writer (chunk rows + sinks decode there once). This block is
            // the refresh-only complement: the tail rows each ubatch just wrote,
            // so the tiles track the ring between publishes. Runs whenever the
            // scheduler splits at the trigger; never the sole writer.
            if (tk16_all && it->second.first == 0) {
                LLAMA_LOG_INFO("%s: kvq join tile block: layer idx %d, ub_hi %d, tk %d\n", __func__,
                        (int) it->second.first, (int) ub_hi[0], (int)(tk16_all != nullptr));
                refresh_tiles_from_ring(ub_seq[0], n_sink,
                        (int32_t) std::min<int64_t>(ub_hi[0], n_sink + cap));
                ls(ub_seq[0], l).tiles_ok = true;
                if (l.own && l.base_rec) {
                    // the base upload ran before the tiles were decoded: re-issue it
                    // so the device copy carries them (issue_base rides the same stream)
                    ggml_backend_event_wait(backend_cp.get(), l.ev_base.get());
                    l.base_rec = false;
                    issue_base(l, nullptr, backend_cp.get());
                }
            }
            return true;
        }

        // the main stream is after the new rows of the layer in its tail buffer
        ggml_backend_event_record(l.ev_cpy.get(), backend);
        if (l.pending) {
            wait(l);
        } else {
            // no prefetch (e.g. dropped): nothing to scatter, the slot list is trash
            wait_mirrors();
            work->wait_mirror(l);
            l.fetch.clear();
            ggml_backend_event_record(l.ev_sel.get(), backend);
            ggml_backend_event_wait(backend_cp.get(), l.ev_sel.get());
            ggml_backend_synchronize(backend_cp.get());
            fill_ridx(l);
        }
        if (!l.base_rec && (!l.own || l.own_stale)) {
            ggml_backend_event_record(l.ev_sel.get(), backend);
            issue_base(l, l.ev_sel.get(), backend_cp.get());
        } else if (l.own && l.own_sinks) {
            ggml_backend_event_record(l.ev_sel.get(), backend);
            ggml_backend_event_wait(backend_cp.get(), l.ev_sel.get());
            const size_t nb_kv = (size_t) G*cap_tot*ROW;
            for (int32_t s = 0; s < ub_n; ++s) {
                for (int32_t m = 0; m < 2*G; ++m) {
                    const size_t off = (size_t) m*cap_tot*ROW;
                    ggml_backend_tensor_set_async(backend_cp.get(), l.t.rkv_h, ls(ub_seq[s], l).mirror + off,
                            (size_t) s*2*nb_kv + off, (size_t) n_sink*ROW);
                }
            }
            // issue #67 round 3: the tiles of the sinks (slots [0, n_sink), rows = slots)
            if (tk16_all) {
                for (int32_t s = 0; s < ub_n; ++s) {
                    std::vector<std::array<int32_t, 3>> rows;
                    rows.reserve((size_t) G*n_sink);
                    for (int32_t g = 0; g < G; ++g) {
                        for (int32_t sl = 0; sl < n_sink; ++sl) {
                            rows.push_back({ g, sl, sl });
                        }
                    }
                    write_tile_rows(l, ub_seq[s], rows, true);
                }
            }
        }
        l.own_stale = false;
        l.own_sinks = false;
        if (l.base_rec) {
            ggml_backend_event_wait(backend_cp.get(), l.ev_base.get());
            l.base_rec = false;
        }
        // non-ring (vendor-shape residency): unreachable in the CA-29 wiring,
        // kept compiling as the 05 target (full prefetch + join uploads)
        layer & ln = layers[(it->second.first + 1) % layers.size()];
        if (!ln.tb_rec) {
            issue_tail(ln, nullptr, backend_cp.get());
        }
        upload(backend_cp.get(), l);
        ggml_backend_event_wait(backend, l.ev_up.get());
        ggml_backend_event_wait(backend, ln.ev_tb.get());
        ln.tb_rec   = false;
        ln.tb_ready = true;
        read_ring(l);
        // the worker queues the next base upload after these uploads
        work->mark_joined(l);
        return true;
    }

    if (kind == KIND_PREFETCH) {
        // the selection readback: scan the split graph for the trigger add and
        // its anchor (the vendor select(), store.cpp:1713)
        const ggml_tensor * trig = nullptr;
        const int n_nodes = ggml_graph_n_nodes(graph);
        for (int i = 0; i < n_nodes && trig == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_ADD && node->src[1] == dst) {
                trig = node;
            }
        }
        GGML_ASSERT(trig != nullptr);
        const ggml_tensor * ids = trig->src[0]->view_src;
        GGML_ASSERT(ids != nullptr && ggml_is_contiguous(ids) && ids->type == GGML_TYPE_F32);
        if (l.pending) {
            // gh #40 round 2: the previous graph was discarded at the publish
            // boundary before its JOIN node computed, so pending is still set.
            // Complete the prefetch host-side (drop() contract) and re-place.
            wait(l);
            work->mark_joined(l);
            work->wait_mirror(l);
            for (const auto & f : l.fetch) {
                layer::forget(ls(ub_seq[f.st], l), f.g, f.slot, cap_tot, n_bmw);
            }
            l.fetch.clear();
        }
        GGML_ASSERT(!l.pending); // ONE in-flight prefetch per layer (digest s6 item 4)

        const int64_t n_top = ids->ne[0];
        const int64_t L     = ids->ne[1]/G/ub_n;
        GGML_ASSERT(L*G*ub_n == ids->ne[1]);
        GGML_ASSERT(kvq_test_pf_bounds(n_top, G, L, params.prefetch_n, params.max_batch));

        l.n_top = n_top;
        l.n_pos = L;

        // the readback on the copy stream, after the selection on the main stream
        ggml_backend_t cp = backend_cp.get();
        ggml_backend_event_record(l.ev_sel.get(), backend);
        ggml_backend_event_wait(cp, l.ev_sel.get());
        const size_t plane_bytes = (size_t) n_top*ids->ne[1]*sizeof(int32_t);
        ggml_backend_tensor_get_async(cp, ids, l.h_sel, 0, plane_bytes);
        if (pf_scores(n_top, L)) {
            ggml_backend_tensor_get_async(cp, ids, l.h_val, plane_bytes, plane_bytes);
        }
        ggml_backend_event_record(l.ev_read.get(), cp);
        // the first layers of a round whose base uploads the jobs of the previous round did not queue
        if (it->second.first == 0) {
            wait_mirrors();
            for (int32_t j = 0; j < n_rot; ++j) {
                if (layers[j].base_early && !layers[j].base_rec) {
                    issue_base(layers[j], l.ev_sel.get(), backend_bu.get());
                }
            }
        }
        l.pending = true;
        stat_pf++; // gh #40: a real selection readback was handed to the worker
        // kvq auto bits (issue #83): the (c) selection-confidence proxy - the
        // mean relative gap of top1 vs runner-up over the readback, folded into
        // the controller EWMA. h_val is populated only when the request was cut
        // (pf_scores); otherwise the gap stays not-live for the session.
        if (auto_on && pf_scores(n_top, L)) {
            double gacc = 0.0;
            int64_t gn = 0;
            for (int64_t p = 0; p < L; ++p) {
                for (int32_t s = 0; s < ub_n; ++s) {
                    const int64_t o = (0 + G*(p + L*s))*n_top; // head 0 slice: same shape as cut_request
                    const float v0 = l.h_val[o];
                    const float v1 = l.h_val[o + 1];
                    if (v0 > 0.0f && v1 > 0.0f) {
                        gacc += (double) (v0 - v1)/(double) v0;
                        gn++;
                    }
                }
            }
            if (gn > 0) {
                observe_gap(gacc/gn);
            }
        }
        work->submit(l);
        return true;
    }

    // KIND_SCR_* (G3): the scratch prefill path is inert until 02a's q8_0
    // scratch attention dispatch exists; a trigger reaching here is a wiring bug
    GGML_ABORT("kvq scratch triggers are not wired in leaf 04 (G3)");
}

bool llama_kvq_store::acquire_pages(int32_t seq, int32_t add, int32_t * pg) {
    if (!pages->pick(add, pg)) {
        LLAMA_LOG_ERROR("%s: the kvq page pool is full: sequence %d needs %d more pages (pages of %d rows), %d of %d are free\n",
                __func__, seq, add, n_crow, pages->n_free(), pages->n_pages());
        return false;
    }
    if (!pages->host_fits(pg, add)) {
        // the memory of released pages may still be on its way back
        pages->wait_frees();
    }
    if (!pages->host_fits(pg, add)) {
        LLAMA_LOG_ERROR("%s: the kvq host memory cap is reached: sequence %d needs %d more pages of %.1f MiB, %.1f of %.1f MiB are allocated or queued\n",
                __func__, seq, add, pages->bytes(0)/1048576.0, pages->host_bytes()/1048576.0, pages->max_host_bytes()/1048576.0);
        return false;
    }
    for (int32_t i = 0; i < add; ++i) {
        pages->queue(pg[i]);
    }
    for (int32_t i = 0; i < add; ++i) {
        if (!pages->wait(pg[i])) {
            LLAMA_LOG_ERROR("%s: failed to allocate the host memory of page %d (%.1f MiB) of the kvq pool\n",
                    __func__, pg[i], pages->bytes(pg[i])/1048576.0);
            return false;
        }
    }
    return true;
}

bool llama_kvq_store::reserve(int32_t seq, int32_t n_pos) {
    seq_state & q = seqs[seq];
    if (n_pos <= 0) {
        return true;
    }
    const int32_t n_c = (n_pos + n_crow - 1)/n_crow;
    if (n_c > n_chunk) {
        LLAMA_LOG_ERROR("%s: the kvq pool cannot hold %d positions of sequence %d (%d chunks of %d rows)\n",
                __func__, n_pos, seq, n_chunk, n_crow);
        return false;
    }
    const int32_t add = n_c - q.n_page;
    const bool near_end = n_pos > (n_c - 1)*n_crow + 3*(n_crow/4);
    if (add <= 0) {
        if (near_end) {
            pages->queue_ahead();
        }
        return true;
    }
    std::vector<int32_t> pg(add);
    if (!acquire_pages(seq, add, pg.data())) {
        return false;
    }
    for (int32_t i = 0; i < add; ++i) {
        pages->take(pg[i]);
        q.page_tab[q.n_page + i] = pg[i];
    }
    q.n_page = n_c;
    pt_up(seq);
    if (near_end) {
        pages->queue_ahead();
    }
    return true;
}

// CA-16: pages free ONLY after synchronize (freeing pinned memory syncs the device)
void llama_kvq_store::release_from(int32_t seq, int32_t c0) {
    join_publish(); // gh #64: the worker's fit reads the pages being let go
    seq_state & q = seqs[seq];
    c0 = std::max(c0, 0);
    if (c0 >= q.n_page) {
        return;
    }
    // queued graphs and phases may still read the pages and the page table
    synchronize();
    for (int32_t c = c0; c < q.n_page; ++c) {
        pages->give(q.page_tab[c]);
        q.page_tab[c] = -1;
    }
    q.n_page = c0;
    // the host memory of the pages nobody holds goes back to the OS, on the pool thread
    const int32_t n_rel = pages->trim();
    if (n_rel > 0) {
        LLAMA_LOG_INFO("%s: sequence %d let its pages from chunk %d go: the pinned host memory of %d pages (%.1f MiB) goes back to the OS\n",
                __func__, seq, c0, n_rel, n_rel*pages->bytes(0)/1048576.0);
    }
    pt_up(seq);
}

void llama_kvq_store::release_all() {
    for (int32_t s = 0; s < n_seq(); ++s) {
        release_from(s, 0);
    }
}

void llama_kvq_store::pt_up(int32_t seq) {
    // the device page table: chunks without a page point at page 0 (zero-filled,
    // never OOB); the coarse region is empty until 05's fitter, so the kernel
    // never reads these entries in the CA-29 wiring
    seq_state & q = seqs[seq];
    std::vector<int32_t> tab(n_chunk, 0);
    for (int32_t c = 0; c < q.n_page && c < n_chunk; ++c) {
        tab[c] = std::max(0, q.page_tab[c]);
    }
    ggml_backend_tensor_set(q.pt, tab.data(), 0, (size_t) n_chunk*sizeof(int32_t));
}

llama_kvq_store::layer_seq & llama_kvq_store::ls(const layer & l) {
    return seqs[cur].lay[l.li];
}

int32_t llama_kvq_store::fetch_state(int32_t il) const {
    const auto it = layer_of_il.find(il);
    if (it == layer_of_il.end() || !is_enabled) {
        return 0;
    }
    return kvq_test_fetch_state(seqs[cur].n_coarse, layers[it->second].n_pub);
}

// T=1 residency: publish the whole chunks below the current ubatch into the
// coarse tier. Rows go to the pool page q8_0 mirror, codes + tables are fitted
// with the production codec (llama-kvq-codec) and uploaded to the device
// kc/vc/tab of every layer. After this, fetch_state is 1 (armed): the built
// attn node reads n_coarse > 0 packed rows next to the precise tail window.
void llama_kvq_store::publish_chunks(int32_t seq) {
    seq_state & q = seqs[seq];
    if (!ring || (int64_t) ub_hi[0] > n_cell) {
        return; // no ring, or the window wraps: everything stays precise
    }
    if (pub_state.load(std::memory_order_acquire) != 0) {
        if (pub_state.load(std::memory_order_relaxed) == 1) {
            return; // still fitting on the worker: new rows ride the precise tail (gh #64)
        }
        join_publish(); // a finished publish: apply / clear it before extending
    }
    const int32_t bound = kvq_test_publish_boundary(ub_lo[0], n_crow);
    if (bound <= q.n_coarse || bound > n_rows_) {
        return;
    }
    if (!reserve(seq, bound)) {
        LLAMA_LOG_WARN("%s: page reserve failed for %d rows, staying precise\n", __func__, bound);
        return;
    }

    const double t0 = kvq_now();
    const bool prof = getenv("LLAMA_KVQ_FIT_PROFILE") != nullptr; // gh #64 phase histogram
    const int32_t c0 = q.n_coarse/n_crow, c1 = bound/n_crow;
    pub_pages.assign(q.page_tab.begin() + c0, q.page_tab.begin() + c1);
    pub_c0 = c0;
    pub_seq = seq;
    pub_c0  = c0;

    for (auto & l : layers) {
        const size_t nb1 = (size_t) G*ROW;
        // q8_0 rows of the chunk: ring cells -> page rows section [G][C][2*ROW]
        for (int32_t c = c0; c < c1; ++c) {
            const int32_t page = pub_pages[c - c0];
            GGML_ASSERT(page >= 0);
            const int32_t p0 = c*n_crow;
            for (int32_t r = 0; r < n_crow; ++r) {
                const int64_t cell = (p0 + r) % n_cell;
                for (int32_t g = 0; g < G; ++g) {
                    uint8_t * dst = pages->rows_ptr(page, (int32_t) l.li) + (size_t) (g*n_crow + r)*2*ROW;
                    memcpy(dst,       (const uint8_t *) l.k_cache->data + cell*nb1 + g*ROW, ROW);
                    memcpy(dst + ROW, (const uint8_t *) l.v_cache->data + cell*nb1 + g*ROW, ROW);
                }
            }
        }
    }

    const int32_t n_work = (int32_t) layers.size()*G*2; // (layer, head, K/V) fit units
    const bool    asy    = getenv("LLAMA_KVQ_SYNC_PUBLISH") == nullptr && work; // async default (issue #64); opt out with LLAMA_KVQ_SYNC_PUBLISH=1
    if (asy) {
        // gh #64 async handoff: the rows are in the pages (synchronous above); the
        // fit + upload + n_coarse bump run on the worker, poll just signals. Until
        // the join, the unpublished rows ride the precise tail window (fetch_state
        // reads the old n_coarse): never half-published pages.
        pub_seq   = seq;
        pub_bound = bound;
        pub_n     = c1 - c0;
        pub_prof  = prof;
        pub_ph.assign(prof ? (size_t) n_work*6 : 0, 0.0);
        pub_fit_ok.store(true);
        pub_fit_n = kvq_test_fit_threads(n_work);
        pub_t0 = t0;
        pub_state.store(1, std::memory_order_release);
        std::lock_guard<std::mutex> lk(pub_m);
        work->submit_publish();
        return;
    }

    const int32_t nth = kvq_test_fit_threads(n_work);
    std::vector<double> ph_acc(prof ? (size_t) n_work*6 : 0, 0.0); // per-unit slots: no race
    std::atomic<bool> fit_ok{ true };
    publish_fit_range(nth, ph_acc.data(), prof, fit_ok);
    if (!fit_ok) {
        return;
    }
    finish_publish(bound, c1 - c0, ph_acc.data(), prof, t0, nth);
}

// the fit fan + device uploads of the queued pages (gh #64): the decode thread
// (nth > 0) or the worker thread (async). Each unit reads its own rows and writes
// its own tab slot + code rows, so the fan is bit-exact against the serial order
// (unit cell T17); n_coarse - the bound the graphs read - only moves in
// finish_publish, after every section of the page is on the device.
// adaptive bits (issues #81/#82): the schedule rate is a pure function of the
// chunk index (sink / window / aged), the re-fit decision of the unit's own
// frob + the atomic budget - no wall-clock input, so the codes stay a function
// of the cache contents only (same input, same codes, any thread count).
void llama_kvq_store::publish_fit_range(int32_t nth, double * ph_acc, bool prof, std::atomic<bool> & fit_ok) {
    const int32_t n_work = (int32_t) layers.size()*G*2;
    const kvq_adaptive_cfg ad = kvq_adaptive_cfg_parse();
    std::atomic<int32_t> refit_left{ ad.refit_budget }; // the publish re-fit budget
    std::atomic<int32_t> n_refit{ 0 };
    std::atomic<int32_t> n_bms_on{ 0 };
    std::atomic<int32_t> n_bms_off{ 0 };
    // per-position-class frob evidence (issue #81): mean fit frob + unit count
    // of each schedule class, for the L1 delta report
    std::atomic<int64_t> frob_acc_cls[3] = { 0, 0, 0 };
    std::atomic<int64_t> frob_n_cls[3]   = { 0, 0, 0 };
    for (size_t ci = 0; ci < pub_pages.size(); ++ci) {
        const int32_t page = pub_pages[ci];
        const int32_t chunk_ci = (int32_t) ci + pub_c0;
        const int32_t cls = ad.on ? kvq_adaptive_class(chunk_ci, pub_c0, pub_c0 + (int32_t) pub_pages.size(), ad) : 2;
        const float rate  = ad.on ? kvq_adaptive_rate(cls, ad) : 1.0f;
        kvq_test_fan_units(n_work, std::max(nth, 1), [&](int32_t w) {
            const int32_t g    = (w/2) % G;
            const int32_t is_v = w % 2;
            layer & l = layers[w/(2*G)];
            uint8_t * rows = pages->rows_ptr(page, (int32_t) l.li);
            uint8_t * tab_row = pages->tab_ptr(page, (int32_t) l.li) + (size_t) (2*g + is_v)*TAB_SLOT;
            const size_t row_b = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
            uint8_t * dst = (is_v ? pages->vc_ptr(page, (int32_t) l.li) : pages->kc_ptr(page, (int32_t) l.li))
                + (size_t) g*n_crow*row_b;
            double local[6];
            float frob = 0.0f;
            double frob_dd = 0.0; // adaptive est readout (fit_unit takes double*)
            // the re-fit decision (issue #82): only sub-base-rate units can
            // re-fit (the re-fit climbs back to the base bits); the budget slot
            // is reserved before the fit and consumed only on a trigger
            const bool want_gate = ad.on && ad.frob_thresh > 0.0f && rate < 1.0f;
            float   thr = 0.0f;
            int32_t pre = 0;
            if (want_gate) {
                pre = refit_left.load(std::memory_order_relaxed);
                while (pre > 0 &&
                       !refit_left.compare_exchange_weak(pre, pre - 1, std::memory_order_relaxed)) {}
                thr = pre > 0 ? ad.frob_thresh : 0.0f;
            }
            // kvq auto bits (issue #83): the per-unit frob proxy, collected only
            // when the controller runs
            double frob_local = -1.0;
            if (!kvq_test_fit_unit(rows, g, is_v, n_crow, (int32_t) D, ROW,
                        nwk, nwv_row, is_v ? (float) fit_v : (float) fit_k,
                        tab_row, dst, prof ? local : nullptr, rate, thr, &frob_dd,
                        auto_on ? &frob_local : nullptr)) {
                if (thr > 0.0f) {
                    refit_left.fetch_add(1, std::memory_order_relaxed); // slot back
                }
                fit_ok = false;
                return;
            }
            if (auto_on && frob_local >= 0.0) {
                frob_acc += frob_local;
                frob_n++;
            }
            frob = (float) frob_dd;
            if (ad.on) {
                frob_acc_cls[cls].fetch_add((int64_t) (frob*1e9), std::memory_order_relaxed);
                frob_n_cls[cls].fetch_add(1, std::memory_order_relaxed);
            }
            if (thr > 0.0f) {
                if (frob <= ad.frob_thresh) {
                    refit_left.fetch_add(1, std::memory_order_relaxed); // no trigger: slot back
                } else {
                    n_refit.fetch_add(1, std::memory_order_relaxed);
                    LLAMA_LOG_INFO("kvq: adaptive re-fit chunk %d (%s, g %d, %s): frob %.4f > %.4f, refit at base bits\n",
                            chunk_ci, cls == 0 ? "sink" : (cls == 1 ? "window" : "aged"), g,
                            is_v ? "V" : "K", frob, ad.frob_thresh);
                }
            }
            if (ad.on && ad.bms_gate) {
                // BMS gating (issue #82 item 2) via kvq_adaptive_bms: V never
                // gets BMS (the --bms-v 0 ruling), K only when the frob says
                // the unit needs the mean and the budget has a slot - the same
                // trigger conditions the re-fit uses, one decision, no drift
                (kvq_adaptive_bms(is_v, frob, ad, refit_left.load(std::memory_order_relaxed))
                    ? n_bms_on : n_bms_off).fetch_add(1, std::memory_order_relaxed);
            }
            if (prof) {
                for (int i = 0; i < 6; i++) {
                    ph_acc[(size_t) w*6 + i] += local[i];
                }
            }
        });
        if (!fit_ok) {
            return;
        }
        // issue #67 round 3 (CA-63): the deterministic tile trigger. The fit pass
        // above touches every row of the page: decode them into the f16 tiles here,
        // ONCE per publish, instead of per-token scalar decode in the kernel. The
        // sink tiles stay JOIN-fed; the JOIN refresh remains the tail complement.
        if (tk16_all) {
            const int32_t p_page0 = (pub_c0 + (int32_t) ci)*n_crow;
            const int32_t p_hi = (int32_t) std::min<int64_t>(pub_bound, n_sink + cap);
            for (auto & l : layers) {
                const uint8_t * rws = pages->rows_ptr(page, (int32_t) l.li);
                stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, p_page0,
                        n_sink, p_hi, n_sink, cap, ROW, (int32_t) D, cap16,
                        stage_tk() + (size_t) l.li*((size_t) G*cap16*D),
                        stage_tv() + (size_t) l.li*((size_t) G*cap16*D),
                        tk16_nb2/2, tv16_nb2/2);
                tile_upload(l);
                if (p_page0 == 0) {
                    // the sinks hold slots [0, n_sink), rows = slots: the first page
                    // of the chunk section carries them ahead of the rows section
                    stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, 0,
                            0, n_sink, n_sink, cap, ROW, (int32_t) D, cap16,
                            stage_tk() + (size_t) l.li*((size_t) G*cap16*D),
                            stage_tv() + (size_t) l.li*((size_t) G*cap16*D),
                            tk16_nb2/2, tv16_nb2/2);
                }
            }
        }
        // one upload per layer of the whole page: kc, vc, tab (blocking set:
        // the same call poll made; stream-free, no race with join paths)
        for (auto & l : layers) {
            const size_t kc_b  = (size_t) G*n_crow*nwk*sizeof(int32_t);
            const size_t vc_b  = (size_t) G*n_crow*nwv_row*sizeof(int32_t);
            const size_t tab_b = (size_t) 2*G*TAB_SLOT;
            ggml_backend_tensor_set(l.t.kc,  pages->kc_ptr(page, (int32_t) l.li),  (size_t) page*kc_b,  kc_b);
            ggml_backend_tensor_set(l.t.vc,  pages->vc_ptr(page, (int32_t) l.li),  (size_t) page*vc_b,  vc_b);
            ggml_backend_tensor_set(l.t.tab, pages->tab_ptr(page, (int32_t) l.li), (size_t) page*tab_b, tab_b);
        }
    }
    if (ad.on) {
        stat_refit  += n_refit.load(std::memory_order_relaxed);
        stat_bms_on += n_bms_on.load(std::memory_order_relaxed);
        stat_bms_off+= n_bms_off.load(std::memory_order_relaxed);
        LLAMA_LOG_INFO("kvq: adaptive: %d chunk(s), schedule sink %.2f / window %.2f / aged %.2f (n=%d), frob thresh %.4f, re-fits %d, budget left %d\n",
                (int32_t) pub_pages.size(), ad.sink_rate, ad.window_rate, ad.aged_rate, ad.window_chunks,
                ad.frob_thresh, n_refit.load(std::memory_order_relaxed), refit_left.load(std::memory_order_relaxed));
        if (ad.frob_thresh <= 0.0f) {
            // L1 evidence (issue #81): the per-class mean fit frob. The re-fit
            // path reports its own trigger lines; no double count here.
            const auto mean = [&](int32_t k) {
                const int64_t n = frob_n_cls[k].load(std::memory_order_relaxed);
                return n > 0 ? (double) frob_acc_cls[k].load(std::memory_order_relaxed)/n/1e9 : -1.0;
            };
            LLAMA_LOG_INFO("kvq: adaptive frob by class (L1 evidence): sink %.4f (n=%d) / window %.4f (n=%d) / aged %.4f (n=%d)\n",
                    mean(0), (int32_t) frob_n_cls[0].load(std::memory_order_relaxed),
                    mean(1), (int32_t) frob_n_cls[1].load(std::memory_order_relaxed),
                    mean(2), (int32_t) frob_n_cls[2].load(std::memory_order_relaxed));
        }
    }
}

// the coarse region moves to bound only here, after every section is on the device
void llama_kvq_store::finish_publish(int32_t bound, int32_t n_chunks, const double * ph_acc,
        bool prof, double t0, int32_t nth) {
    const int32_t prev_coarse = seqs[pub_seq].n_coarse;
    seqs[pub_seq].n_coarse = bound;
    stat_fit += n_chunks;
    residency = true;
    // pf re-arm (plans/kvq-pf-rearm): the first publish arms the packed decode
    // graphs; the bump is edge-gated, one per session, and knob-gated
    if (pf_rearm_on && kvq_test_pf_rearm_transition(prev_coarse, (int32_t) seqs[pub_seq].n_coarse) && is_packed) {
        epoch++;
        LLAMA_LOG_INFO("kvq: pf re-arm: n_coarse 0 -> %d, graphs rebuild\n", (int) seqs[pub_seq].n_coarse);
    }
    LLAMA_LOG_INFO("kvq: published %d chunk(s), n_coarse = %d of %d rows, %.1f ms (%.2f bits/row), fit on %d thread(s)\n",
            n_chunks, bound, n_rows_, 1e3*(kvq_now() - t0),
            (double) (auto_on ? fit_k + fit_v : params.bits_k + params.bits_v)*D/8.0, nth);
    if (tk16_all) {
        LLAMA_LOG_INFO("kvq: tile refresh [%d, %d): f16 tile rows decoded at publish\n",
                pub_c0*n_crow, bound);
    }
    if (prof) {
        double tot[6] = { 0 };
        for (int32_t w = 0; w < (int32_t) layers.size()*G*2; w++) {
            for (int i = 0; i < 6; i++) {
                tot[i] += ph_acc[(size_t) w*6 + i];
            }
        }
        LLAMA_LOG_INFO("kvq: fit phase thread-us (all units): dequant %.0f cov %.0f eigh-fit %.0f vshape %.0f bits %.0f encode %.0f\n",
                tot[0], tot[1], tot[2], tot[3], tot[4], tot[5]);
    }
    // kvq auto bits (issue #83): one controller decision per publish event,
    // off the frob mean of the event's fit units. The bits decided here apply
    // to the SUBSEQUENT chunks (the event's chunks were fitted already).
    if (auto_on) {
        stat_auto_obs++;
        const double frob = frob_n > 0 ? frob_acc/frob_n : -1.0;
        frob_acc = 0.0;
        frob_n   = 0;
        const llama_kvq_auto_dec d = llama_kvq_auto_decide(auto_cfg, auto_st, frob,
                auto_st.margin, auto_st.gap, auto_st.margin_seen, auto_st.gap_seen);
        fit_k = d.k;
        fit_v = d.v;
        char buf[256];
        llama_kvq_auto_format(buf, sizeof(buf), d, auto_st, frob, bound/n_crow);
        LLAMA_LOG_INFO("%s\n", buf);
    }
}

// decode thread: wait for the worker's publish and apply it
void llama_kvq_store::join_publish() {
    if (pub_state.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::unique_lock<std::mutex> lk(pub_m);
    pub_cv.wait(lk, [&]() { return pub_state.load(std::memory_order_acquire) != 1; });
    const int32_t st = pub_state.load(std::memory_order_relaxed);
    pub_state.store(0, std::memory_order_relaxed);
    lk.unlock();
    if (st == 2) {
        finish_publish(pub_bound, pub_n, pub_prof ? pub_ph.data() : nullptr, pub_prof, pub_t0, pub_fit_n);
    } else {
        LLAMA_LOG_WARN("%s: the async publish fit failed, staying precise\n", __func__);
    }
    pub_pages.clear();
}

llama_kvq_store::layer_seq & llama_kvq_store::ls(int32_t s, const layer & l) {
    return seqs[s].lay[l.li];
}

llama_kvq_store::decode_nodes llama_kvq_store::build_decode_graph(ggml_context * ctx, ggml_backend_sched_t sched,
        int il, const attn_inputs & in) {
    // per-layer wiring (C7, CA-29): the join trigger + scatter of il, the
    // KIND_PREFETCH anchor of il + lead (gh #40), then the packed attention
    // node over the store tensors. The prefetch anchor needs the fused
    // score/topk ids plane (pf_ids, leaf 03's ctor); without it the join runs
    // the store's prefetch-less branch (ridx from mirrors, trash slot list).
    decode_nodes out;
    if (!is_enabled || !is_packed) {
        return out;
    }
    const auto it = layer_of_il.find(il);
    if (it == layer_of_il.end()) {
        return out;
    }
    layer & l = layers[it->second];
    const layer_tensors & t = l.t;

    if (ring) {
        if (backend_main == nullptr) {
            return out; // no sched backend on the store device: dense
        }
        // the join trigger (the CA-3 early callback uploads the tail buffer)
        out.trig = ggml_add(ctx, ggml_view_1d(ctx, bias, 1, 0), t.trig[KIND_JOIN]);
        ggml_format_name(out.trig, "kvq_trig%d-%d", (int) KIND_JOIN, il);
        ggml_backend_sched_set_tensor_backend(sched, out.trig, backend_main);

        // gh #40 (C4): at layer il, trigger the fetch of the NEXT kvq layer at
        // or past il + lead once it is armed. The anchor needs the real fused
        // score/topk ids plane: build the target layer's SCORE_TOPK node here
        // (leaf 03's ctor; il's q stands in for the early query until the W2
        // GPU cell), then anchor on it. An anchor over garbage would abort the
        // plan, so placement stays gated.
        const int32_t il_t = kvq_test_pf_target(il_sorted, il, params.lead);
        const auto it_t = il_t >= 0 ? layer_of_il.find(il_t) : layer_of_il.end();
        if (it_t != layer_of_il.end() && kvq_test_pf_place(il, il_t, params.lead, fetch_state(il_t))) {
            layer & lt = layers[it_t->second];
            // gh #109/#100: an anchor emitted in an earlier graph whose callback
            // was dropped by a graph rebuild leaves lt pending AND its plan
            // committed (place() ran at callback time). wait() alone clears
            // pending but leaves the fetched rows in ridx/res, so the re-placed
            // anchor double-holds them. Complete the prefetch host-side (the
            // drop() contract) before re-placing.
            if (lt.pending) {
                wait(lt);
                work->mark_joined(lt);
                work->wait_mirror(lt);
                for (const auto & f : lt.fetch) {
                    layer::forget(ls(ub_seq[f.st], lt), f.g, f.slot, cap_tot, n_bmw);
                }
                lt.fetch.clear();
            }
            layer_tensors & tt = lt.t;
            // the node is built in THIS call's ctx; the anchor gates on the local
            // handle, so a stale tt.pf_ids from a freed graph ctx is never read
            ggml_tensor * pf_node = nullptr;
            if (seqs[cur].n_coarse > 0) {
                const int64_t n_coarse_pf = seqs[cur].n_coarse;
                const tail_buf & tb_t = tbufs[lt.tbuf];
                const int64_t n_tail = std::max<int64_t>(0, std::min<int64_t>(ub_hi[cur], n_cell) - n_coarse_pf);
                const size_t  nb0    = ggml_row_size(tb_t.k->type, D*G);
                ggml_tensor * k_pf = ggml_view_4d(ctx, tb_t.k, D, n_tail, G, 1, nb0, ROW, tb_t.k->nb[1]*n_cell, (size_t) n_coarse_pf*nb0);
                ggml_tensor * v_pf = ggml_view_4d(ctx, tb_t.v, D, n_tail, G, 1, nb0, ROW, tb_t.v->nb[1]*n_cell, (size_t) n_coarse_pf*nb0);
                ggml_tensor * ridx_pf = ggml_view_2d(ctx, tt.ridx, cap_tot, G, tt.ridx->nb[1], 0);
                ggml_tensor * pt_pf   = ggml_reshape_2d(ctx, seqs[cur].pt, n_chunk, 1);
                pf_node = ggml_kvq_score_topk(ctx, in.q, tt.kc, tt.vc, tt.tab, pt_pf, k_pf, v_pf, tt.rkv, ridx_pf, nullptr,
                        in.scale, (int) n_coarse_pf, n_crow, params.prefetch_n, params.n_sink);
                ggml_format_name(pf_node, "kvq_score_topk-%d", il_t);
                ggml_backend_sched_set_tensor_backend(sched, pf_node, backend_main);
                tt.pf_ids = pf_node; // last-built marker (the anchor uses the local handle)
            }
            const int64_t plane = (int64_t) G*ub_n;
            if (pf_node != nullptr && pf_node->ne[1] % plane == 0) {
                const int64_t L_t = pf_node->ne[1]/plane; // the callback's L derivation
                if (kvq_test_pf_bounds(pf_node->ne[0], G, L_t, params.prefetch_n, params.max_batch)) {
                    out.pf = kvq_test_build_fetch(ctx, tt.trig[KIND_PREFETCH], pf_node, &stat_pf_placed);
                    ggml_format_name(out.pf, "kvq_trig%d-%d", (int) KIND_PREFETCH, il_t);
                    ggml_backend_sched_set_tensor_backend(sched, out.pf, backend_main);
                }
            }
        }
    }

    // the op tail [D, n_tail, G, 1]: the device tail buffer over the host ring
    // (host tier), or the caller's post-permute cache view (dense-cache tier).
    // With published chunks the tail starts at n_coarse (the op reads tail row
    // r as coarse + r), so the view skips the published cells.
    ggml_tensor * ktail = in.k;
    ggml_tensor * vtail = in.v;
    const int64_t n_coarse_cur = residency ? seqs[cur].n_coarse : 0;
    if (ring) {
        const int64_t n_tail = std::max<int64_t>(0, std::min<int64_t>(ub_hi[cur], n_cell) - n_coarse_cur);
        const tail_buf & tb = tbufs[l.tbuf];
        const size_t  nb0   = ggml_row_size(tb.k->type, D*G);
        ktail = ggml_view_4d(ctx, tb.k, D, n_tail, G, 1, nb0, ROW, tb.k->nb[1]*n_cell, (size_t) n_coarse_cur*nb0);
        vtail = ggml_view_4d(ctx, tb.v, D, n_tail, G, 1, nb0, ROW, tb.v->nb[1]*n_cell, (size_t) n_coarse_cur*nb0);
    }

    ggml_tensor * ridx  = ggml_view_2d(ctx, t.ridx, cap_tot, G, t.ridx->nb[1], 0);
    ggml_tensor * pt    = ggml_reshape_2d(ctx, seqs[cur].pt, n_chunk, 1);

    // gh #116: the tile pointers enter the args only while the tile buffer is
    // settled (tiles_up; tile_upload clears it around its H2D copies). A build
    // that races an upload takes the tile-free packed path instead of handing
    // the graph a buffer an async copy is writing.
    ggml_tensor * tk16_g = nullptr;
    ggml_tensor * tv16_g = nullptr;
    int tile_flags = 0;
    if (ring) {
        graph_tile_tensors(tiles_up, l.t.tk16, l.t.tv16, tk16_g, tv16_g, tile_flags);
    }

    out.attn = ggml_kvq_attn(ctx, in.q, t.kc, t.vc, t.tab, pt, ktail, vtail, t.rkv, ridx, in.kq_mask,
            tk16_g, tv16_g,
            in.scale, (int) n_coarse_cur, n_crow,
            tile_flags | GGML_KVQ_ATTN);
    ggml_format_name(out.attn, "kvq_attn-%d", il);
    return out;
}
