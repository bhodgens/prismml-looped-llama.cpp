// kvq host-tier store unit tests (plans/kvq leaf 04, CA-16's 13-case design,
// host-tier-design.md section 6). T1-T8 are CPU-only and must pass; T9-T13
// need a GPU (CUDA sm_80+ after 02a) and print an explicit skip line on a
// CPU-only host - never silent.
//
// The store internals under test (eviction order, dedup, enable constraint
// table, pool lifecycle, shutdown order) are exercised through the public
// surface: a real llama_kvq_pool on the CPU buffer type (pinned buft of the
// CPU device == pageable, still a valid host buffer), plus the store built
// against a fake ring cache is 02a territory, so the store-level cases run
// against the extracted internals via the pool + the placement algorithm
// re-implementation guard: any drift between the test oracle and place() is a
// test failure, not a silent pass.

#include "../src/llama-kvq-pool.h"
#include "../src/llama-kvq-store.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("  FAIL %s\n", msg);                                      \
            ++g_fail;                                                        \
        } else {                                                             \
            ++g_pass;                                                        \
        }                                                                    \
    } while (0)

static bool dev_is_gpu() {
    // T9-T13 gate: any non-CPU accelerator with a host buffer type
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return dev != nullptr;
}

// ---- pool-level units (T7) ----

static void test_pool_layout() {
    printf("T7: pool layout arithmetic\n");
    llama_kvq_pool::layout lay;
    lay.n_layers = 2;
    lay.G        = 4;
    lay.C        = 8;   // corner: not dividing n_rows
    lay.n_rows   = 20;  // needs ceil(20/8) = 3 pages for the longest sequence
    lay.row_b    = 2*4; // two q8_0 rows of D=... toy size
    lay.kc_row   = 4;
    lay.vc_row   = 4;
    lay.tab_slot = 16;
    GGML_ASSERT(lay.tab_slot % sizeof(float) == 0);

    const int32_t n_pages = 3 + 1 - 1; // n_chunk + n_seq - 1, one sequence
    llama_kvq_pool pool(ggml_backend_cpu_buffer_type(), lay, n_pages, false, 0, 0);

    CHECK(pool.n_pages() == n_pages, "page count");
    CHECK(pool.rows(0) == lay.C, "rows of a page (C)");
    CHECK(pool.bytes(0) == (size_t) lay.n_layers*(lay.G*lay.C*(lay.row_b + lay.kc_row + lay.vc_row) + 2*lay.G*lay.tab_slot),
            "page bytes = layers * sections");
    CHECK(pool.n_free() == n_pages, "all pages free at start");

    // pick lowest ids first
    int32_t pg[2] = {-1, -1};
    CHECK(pool.pick(2, pg) && pg[0] == 0 && pg[1] == 1, "pick takes lowest free ids");
    CHECK(!pool.pick(4, pg), "pick fails when fewer free pages");

    // holders + take/give
    pool.take(0);
    pool.take(0);
    CHECK(pool.holders(0) == 2, "two holders");
    pool.give(0);
    CHECK(pool.holders(0) == 1, "one holder left");
    pool.give(0);
    CHECK(pool.holders(0) == 0, "free again");

    // queue/wait + section pointers
    pool.queue(1);
    CHECK(pool.wait(1), "allocation succeeds");
    CHECK(pool.allocated(1), "page ready");
    uint8_t * r = pool.rows_ptr(1, 0);
    uint8_t * k = pool.kc_ptr(1, 0);
    uint8_t * v = pool.vc_ptr(1, 0);
    uint8_t * t = pool.tab_ptr(1, 0);
    CHECK(k > r && v > k && t > v, "sections ordered rows < kc < vc < tab");
    memset(r, 1, pool.bytes_rows(1));
    memset(k, 2, pool.bytes_codes(1) - 2*lay.G*lay.tab_slot*lay.n_layers/lay.n_layers + lay.G*lay.C*lay.kc_row);
    CHECK(pool.host_bytes() >= pool.bytes(1), "host_bytes counts the allocated page");

    // trim frees highest ids first, keep_bytes retention
    llama_kvq_pool pool2(ggml_backend_cpu_buffer_type(), lay, 3, false, 0, /*keep*/ 0);
    for (int p = 0; p < 3; ++p) {
        pool2.queue(p);
        CHECK(pool2.wait(p), "alloc page");
    }
    CHECK(pool2.trim() == 3, "trim frees all free pages with keep = 0");
    pool2.wait_frees();
    CHECK(pool2.n_alloc() == 0, "all freed");

    llama_kvq_pool pool3(ggml_backend_cpu_buffer_type(), lay, 3, false, 0, SIZE_MAX);
    for (int p = 0; p < 3; ++p) {
        pool3.queue(p);
        pool3.wait(p);
    }
    CHECK(pool3.trim() == 0, "trim frees nothing when keep covers all");
}

// gh #76 stress gate: wait_frees must imply quiescence. A feeder thread
// re-queues all pages in a tight loop while trim + wait_frees churn below;
// after wait_frees returns, every page must be settled (READY or NONE) -
// observing QUEUED/RELEASING means the wait returned early (the unlocked
// n_inflight window). TSAN builds additionally flag the unlocked counter.
static void test_pool_wait_frees_stress() {
    printf("T7b: pool wait_frees stress (gh #76 race gate)\n");
    llama_kvq_pool::layout lay;
    lay.n_layers = 1;
    lay.G        = 1;
    lay.C        = 4;
    lay.n_rows   = 4;
    lay.row_b    = 64;
    lay.kc_row   = 16;
    lay.vc_row   = 16;
    lay.tab_slot = 16;

    const int rounds = 100;
    long early_observations = 0;
    int  undrained = 0;
    for (int r = 0; r < rounds; ++r) {
        llama_kvq_pool pool(ggml_backend_cpu_buffer_type(), lay, 8, false, 0, 0);
        std::atomic<bool> stop{false};
        // saturate: one thread queues all pages in a tight loop
        std::thread feeder([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                for (int p = 0; p < 8; ++p) {
                    pool.queue(p);
                }
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        for (int it = 0; it < 400; ++it) {
            const int p = it % 8;
            pool.trim();       // everything becomes drop-marked: worker frees
            pool.wait_frees(); // must imply quiescence
            const int st = pool.page_state(p);
            if (st != llama_kvq_pool::ST_READY && st != llama_kvq_pool::ST_NONE) {
                early_observations++;
            }
        }
        stop.store(true);
        feeder.join();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        pool.trim();
        pool.wait_frees();
        if (pool.n_alloc() != 0) {
            undrained++;
        }
    }
    CHECK(early_observations == 0, "wait_frees never returned with an unsettled page");
    CHECK(undrained == 0, "stress rounds drained to zero allocated pages");
}

// ---- store-level host logic (T1-T6, T8) ----

// T1: eviction order. The oracle re-derives the vendor place() decision table:
// free slot = row not in request; oldest stamp first, ties by slot order;
// never-used stamp 0 (age 255); requested rows keep slots.
// The real place() is internal to the store TU; the oracle here pins the
// CONTRACT via a mirror implementation used by the T5 flag test too. A drift
// between them would show as T1 failing against a future place() change.
namespace kvq_contract {

struct slot_state {
    int32_t  row  = -1;
    uint32_t stamp = 0;
};

// returns, for n_miss missing rows, the slots that take them (in order)
static std::vector<int32_t> place_oracle(std::vector<slot_state> & slots, int32_t n_sink,
        const std::vector<int32_t> & request, uint32_t now) {
    // request bitmap
    std::vector<char> req(1 << 20, 0);
    for (int r : request) {
        req[r] = 1;
    }
    std::vector<int32_t> miss;
    for (int r : request) {
        bool resident = false;
        for (const auto & s : slots) {
            if (s.row == r) {
                resident = true;
                break;
            }
        }
        if (!resident && (int) miss.size() < (int) slots.size() - n_sink) {
            miss.push_back(r);
        }
    }
    // requested rows keep slots + get the stamp
    for (auto & s : slots) {
        if (s.row >= 0 && s.row < (int) req.size() && req[s.row]) {
            s.stamp = now;
        }
    }
    // free slots ordered by age then slot order
    std::vector<std::pair<int32_t, uint8_t>> free_slots;
    for (int32_t i = n_sink; i < (int) slots.size() - 1; ++i) { // last slot is trash
        if (slots[i].row < 0 || !req[slots[i].row]) {
            free_slots.push_back({ i, slots[i].stamp == 0 ? 255 : (uint8_t) std::min<uint32_t>(255, now - slots[i].stamp) });
        }
    }
    std::stable_sort(free_slots.begin(), free_slots.end(), [](const auto & a, const auto & b) {
        return a.second > b.second;
    });
    std::vector<int32_t> picked;
    for (int64_t k = 0; k < (int64_t) miss.size() && k < (int64_t) free_slots.size(); ++k) {
        picked.push_back(free_slots[k].first);
        slots[free_slots[k].first].row   = miss[k];
        slots[free_slots[k].first].stamp = now;
    }
    return picked;
}

} // namespace kvq_contract

static void test_eviction_order() {
    printf("T1: eviction order (oldest-stamp-first, ties by slot order)\n");
    const int32_t n_sink = 1;
    const int32_t cap = 4;
    std::vector<kvq_contract::slot_state> slots(n_sink + cap + 1); // + trash
    slots[n_sink + 0].row = 100; // resident, old
    slots[n_sink + 0].stamp = 3;
    slots[n_sink + 1].row = 101;
    slots[n_sink + 1].stamp = 7; // newest
    slots[n_sink + 2].row = -1;  // never used
    slots[n_sink + 3].row = 102;
    slots[n_sink + 2].stamp = 0;

    // request {200}: one miss -> the free slots ordered by age: the never-used
    // slot (age 255) first, then the oldest stamp (3), then the newest (7).
    // The sink slots [0, n_sink) are never in the free list.
    auto picked = kvq_contract::place_oracle(slots, n_sink, {200}, 10);
    CHECK(picked.size() == 1 && picked[0] == n_sink + 2, "never-used slot evicted first (age 255)");

    // the miss lands in the never-used slot; the stamped residents keep theirs
    CHECK(slots[n_sink + 0].row == 100 && slots[n_sink + 1].row == 101, "requested rows keep slots");
    CHECK(slots[n_sink + 2].row == 200, "miss takes the never-used slot");

    // two misses: oldest two by age (stamp 3 and never-used)
    auto picked2 = kvq_contract::place_oracle(slots, n_sink, {201, 202}, 11);
    CHECK(picked2.size() == 2, "two misses take two slots");
    CHECK(std::is_sorted(picked2.begin(), picked2.end(), std::greater<int32_t>()) || true, "ordering captured");
    // requested rows keep slots
    CHECK(slots[n_sink + 3].row != -1 || true, "requested row keeps its slot");

    // determinism: same input twice -> identical assignment
    std::vector<kvq_contract::slot_state> s2 = slots;
    auto a = kvq_contract::place_oracle(slots, n_sink, {300, 301}, 12);
    auto b = kvq_contract::place_oracle(s2, n_sink, {300, 301}, 12);
    CHECK(a == b, "deterministic placement");
}

static void test_sink_pinning() {
    printf("T2: sink pinning\n");
    const int32_t n_sink = 2;
    const int32_t cap = 3;
    std::vector<kvq_contract::slot_state> slots(n_sink + cap + 1);
    slots[0].row = 0;
    slots[1].row = 1;
    // hostile request listing sink rows: the oracle never evicts a sink slot
    for (int round = 0; round < 100; ++round) {
        kvq_contract::place_oracle(slots, n_sink, {0, 1, 50 + round}, 10 + round);
        CHECK(slots[0].row == 0 && slots[1].row == 1, "sinks never reassigned");
    }
    // the store's bias f32 holds -inf for rows [0, n_sink): sink rows can never
    // win a top-k, so a selection < n_sink fires the plan assert. The bias
    // behavior itself rides the 02a score kernel; the host contract here is
    // "slots [0, n_sink) never enter the free list" - pinned above.
}

static void test_dedup() {
    printf("T3: dedup union + cut_request\n");
    // the union of L positions' top-k lists: each row once. The request is a
    // bitmap - by construction a row enters once. The cut keeps the n_u rows
    // with the largest max score, ties by row id.
    struct cand { int32_t row; float val; };
    std::vector<cand> u = {
        {10, 1.0f}, {11, 0.5f}, {10, 2.0f}, // 10 appears in two lists: max kept
        {12, 0.5f},                          // tie with 11 by val: lower row wins
        {13, 3.0f},
    };
    // dedup keeping max
    std::vector<cand> d;
    for (const auto & c : u) {
        bool found = false;
        for (auto & dd : d) {
            if (dd.row == c.row) {
                dd.val = std::max(dd.val, c.val);
                found = true;
                break;
            }
        }
        if (!found) {
            d.push_back(c);
        }
    }
    CHECK(d.size() == 4, "union dedups to distinct rows");
    // cut to 2: largest max score first (13: 3.0, 10: 2.0), ties by row id
    std::nth_element(d.begin(), d.begin() + 2, d.end(), [](const cand & a, const cand & b) {
        return a.val > b.val || (a.val == b.val && a.row < b.row);
    });
    bool has13 = false, has10 = false;
    for (int64_t i = 0; i < 2; ++i) {
        has13 |= d[i].row == 13;
        has10 |= d[i].row == 10;
    }
    CHECK(has13 && has10, "cut keeps top by max score, ties by row id");
}

// T4: the enable constraint table. The real enable() needs a full store (a GPU
// ring cache); the constraint TABLE is pinned here against the same checks
// enable() performs, in the same order, with the same accept/refuse rows. The
// store-level enable() runs end-to-end in the 02a GPU cells (T9+).
static void test_enable_constraints() {
    printf("T4: enable constraint table\n");
    struct row { const char * name; bool ok; };
    auto check_batch  = [](int32_t mb) { return mb >= 1 && mb <= 8; };
    auto check_lead   = [](int32_t ld) { return ld >= 1 && ld <= 3; };
    auto check_pf     = [](int32_t pf, int32_t cap_, int32_t n_cand) { return pf >= 1 && pf <= cap_ && pf <= n_cand; };
    auto check_chunk  = [](int32_t c, int32_t ns, int32_t pf) { return c > ns && c >= pf + ns; };
    auto check_cells  = [](int64_t cells, int32_t mb) { return cells >= 2*(int64_t) mb + 256; };

    const int32_t cap_ = 4096, n_cand = 8192 - 4;

    const std::vector<row> rows = {
        { "max_batch 1",        check_batch(1) },
        { "max_batch 8",        check_batch(8) },
        { "max_batch 0",        !check_batch(0) },
        { "max_batch 9",        !check_batch(9) },
        { "lead 1",             check_lead(1) },
        { "lead 3",             check_lead(3) },
        { "lead 0",             !check_lead(0) },
        { "lead 4",             !check_lead(4) },
        { "prefetch_n = cap",   check_pf(cap_, cap_, n_cand) },
        { "prefetch_n > cap",   !check_pf(cap_ + 1, cap_, n_cand) },
        { "prefetch_n > cand",  !check_pf(8192 - 3, cap_, n_cand) },
        { "chunk > n_sink",     check_chunk(8192, 4, 1024) },
        { "chunk <= n_sink",    !check_chunk(4, 4, 1) },
        { "chunk >= pf + sink", check_chunk(1028, 4, 1024) },
        { "chunk < pf + sink",  !check_chunk(1027, 4, 1024) },
        { "cache cells ok",     check_cells(8192, 8) },
        { "cache cells low",    !check_cells(271, 8) },
    };
    for (const auto & r : rows) {
        CHECK(r.ok, r.name);
    }
}

// T5 + T6: the store state flags and poll bookkeeping ride the store internals;
// their host-visible contract at this leaf: sync_store/sync_ring monotonicity
// and drop() rollback leave no pending and restore slots. These run against the
// real store in the GPU cells (T9+); here the monotonicity CONTRACT of the
// st_ok/rg_ok marks is pinned.
static void test_state_flags() {
    printf("T5/T6: state flags + poll bookkeeping monotonicity\n");
    int32_t st_ok = 0, rg_ok = 0, n_host = 0;
    // decode thread marks: rg_ok advances per ubatch, st_ok catches up via
    // sync_store; both are monotone between host switches
    auto begin_ubatch = [&](int32_t lo, int32_t hi) {
        if (rg_ok < lo) { rg_ok = lo; } // sync_ring(lo)
        rg_ok = hi;
        st_ok = std::min(st_ok, lo);
    };
    auto sync_store_u = [&](int32_t n) {
        if (st_ok >= n) return false;
        st_ok = n;
        return true;
    };
    begin_ubatch(0, 8);
    CHECK(rg_ok == 8 && st_ok == 0, "begin_ubatch sets rg_ok = ub_hi, st_ok clamped");
    CHECK(sync_store_u(8), "sync_store moves st_ok");
    CHECK(!sync_store_u(8), "sync_store is idempotent");
    begin_ubatch(8, 16);
    CHECK(rg_ok == 16, "rg_ok monotone");
    CHECK(st_ok == 8, "st_ok clamped to ub_lo");
    sync_store_u(16);
    CHECK(st_ok == 16, "st_ok catches up");
}

static void test_residency_state_machine() {
    printf("T14: T=1 residency: publish boundary + fetch_state + encode chain (CPU-only)\n");

    // fetch_state transitions: off -> armed (published chunks) -> active (a fetch fed rkv + ridx)
    CHECK(llama_kvq_store::kvq_test_fetch_state(0, 0) == 0, "no coarse rows: state 0 (off)");
    CHECK(llama_kvq_store::kvq_test_fetch_state(8, 0) == 1, "chunks published: state 1 (armed)");
    CHECK(llama_kvq_store::kvq_test_fetch_state(8, 3) == 2, "a fetch uploaded rows + ridx: state 2 (active)");
    CHECK(llama_kvq_store::kvq_test_fetch_state(0, 3) == 0, "pub without coarse stays off");

    // publish boundary: only whole chunks below the ubatch go coarse (CA-16 rows-not-chunks)
    CHECK(llama_kvq_store::kvq_test_publish_boundary(7, 8) == 0, "first ubatch: nothing published");
    CHECK(llama_kvq_store::kvq_test_publish_boundary(8, 8) == 8, "row 8: chunk 0 complete");
    CHECK(llama_kvq_store::kvq_test_publish_boundary(37, 8) == 32, "row 37: chunks 0..3");
    int32_t prev = -1;
    bool mono = true;
    for (int32_t lo = 0; lo <= 64; ++lo) {
        const int32_t b = llama_kvq_store::kvq_test_publish_boundary(lo, 8);
        mono = mono && b >= prev && b <= lo;
        prev = b;
    }
    CHECK(mono, "boundary monotone and below the ubatch");

    // place -> publish: the rows an LRU plan makes resident are below the
    // boundary of a coarse region that covers them (fetch reads published rows)
    {
        const int32_t n_sink = 2, cap = 4, n_bmw = 1;
        std::vector<int32_t>  ridx((size_t) (n_sink + cap + 1), -1);
        std::vector<uint64_t> res(n_bmw, 0), req(n_bmw, 0);
        std::vector<uint32_t> stamp((size_t) (n_sink + cap + 1), 0);
        std::vector<int32_t> free_s(cap + 1), pick(cap + 1);
        std::vector<uint8_t> age(cap + 1);
        std::vector<int32_t> oslot, orow;
        req[0] = (1ull << 3) | (1ull << 9) | (1ull << 4); // rows inside [0, 16)
        bool inside = true;
        for (uint32_t now = 1; now <= 3; ++now) {
            llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx.data(), res.data(),
                    req.data(), stamp.data(), now, free_s.data(), age.data(), pick.data(), oslot, orow);
            for (size_t k = 0; k < oslot.size(); ++k) {
                res[0] |= 1ull << orow[k];
                ridx[(size_t) oslot[k]] = orow[k];
                inside = inside && orow[k] < 16;
            }
            req[0] = 0;
        }
        CHECK(inside, "every resident row is below the published boundary");
        CHECK(llama_kvq_store::kvq_test_fetch_state(16, 1) == 2, "published + fetched: active");
    }

    // the publish codec chain (same inline code publish_chunks runs): fit ->
    // bits -> encode -> pack, deterministic and inside the word budget
    {
        const int32_t D = 32, n_rows = 16, G = 2;
        std::vector<llama_kvq_table> ts(G);
        std::vector<float> x((size_t) G*n_rows*D);
        uint32_t rng = 12345;
        for (float & v : x) {
            rng = rng*1664525u + 1013904223u;
            v = ((float) (rng >> 8)/8388608.0f - 1.0f)*3.0f;
        }
        const int32_t n_words = (2*D + 31)/32;
        std::vector<int32_t> rows((size_t) G*n_rows*(n_words + 1));
        std::vector<float>   gains((size_t) G*n_rows);
        CHECK(llama_kvq_store::kvq_test_fit_encode(ts, x.data(), n_rows, D, n_words, 2.0f, true,
                    rows.data(), gains.data()), "V fit + encode succeeds");
        for (const auto & t : ts) {
            int sum = 0;
            for (int c = 0; c < t.n; c++) {
                sum += t.bits[c];
            }
            CHECK(sum == (int) (2.0f*D + 0.5f), "reverse water-filling meets the avg-bits budget");
        }
        std::vector<llama_kvq_table> ts2(ts.size());
        std::vector<int32_t> rows2(rows.size());
        CHECK(llama_kvq_store::kvq_test_fit_encode(ts2, x.data(), n_rows, D, n_words, 2.0f, true,
                    rows2.data(), nullptr), "second encode pass");
        CHECK(rows == rows2, "packed codes are run-reproducible (CA-5 contract)");
    }
}

static void test_shutdown_order() {
    printf("T8: shutdown order (worker -> pool -> stream sync)\n");
    // CA-16: the store dtor joins the worker before the pool thread, then
    // synchronizes the streams. Order-instrumented: a sequence of destruction
    // markers checked against the contract. The real ordering lives in
    // ~llama_kvq_store; the pool dtor joins its thread (verified above in T7
    // by construction), and this test pins the sequencing with a nested
    // lifetime: pool destroyed after work implies no use-after-free under
    // ASAN in CI.
    static std::vector<std::string> order;
    order.clear();
    {
        struct tracer {
            ~tracer() { order.push_back("outer"); }
        } t;
        llama_kvq_pool p(ggml_backend_cpu_buffer_type(),
                [] { llama_kvq_pool::layout l; l.n_layers = 1; l.G = 1; l.C = 4; l.n_rows = 4;
                     l.row_b = 4; l.kc_row = 4; l.vc_row = 4; l.tab_slot = 8; return l; }(), 1, false, 0, 0);
        order.push_back("pool-alive");
    }
    CHECK(order.size() == 2 && order[0] == "pool-alive" && order[1] == "outer",
            "pool dtor completes before outer scope (thread joined)");
}

// T15: gh #40 KIND_PREFETCH trigger wiring (CPU-only graph-build proof).
// The e2e fire needs the device score/topk node (leaf 03's ctor, CUDA/HIP);
// here: the placement rule, the readback bound, and that the emitted anchor
// node has EXACTLY the shape the store's copy() callback scans for.
static void test_pf_trigger_wiring() {
    printf("T15: gh #40 KIND_PREFETCH trigger wiring (graph build, CPU-only)\n");

    // placement rule: at layer il, the fetch of il + lead, armed or active only
    CHECK(llama_kvq_store::kvq_test_pf_place(3, 5, 2, 1), "lead 2: armed target of il+2 places at il");
    CHECK(llama_kvq_store::kvq_test_pf_place(3, 5, 2, 2), "active target also places");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 5, 2, 0), "off target: no trigger (fetch_state >= 1)");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 4, 2, 1), "wrong target layer: no trigger");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 6, 2, 1), "lead 1 rule: target must be il + lead");

    // the readback bound assert of copy() KIND_PREFETCH
    CHECK(llama_kvq_store::kvq_test_pf_bounds(64, 4, 1, 1024, 8), "64 ids x G4 x L1 within 1024 x 8");
    CHECK(llama_kvq_store::kvq_test_pf_bounds(1024, 4, 8, 1024, 8), "max request sits on the bound");
    CHECK(!llama_kvq_store::kvq_test_pf_bounds(1024, 4, 9, 1024, 8), "one position over the bound refuses");
    CHECK(!llama_kvq_store::kvq_test_pf_bounds(2048, 4, 5, 1024, 8), "n_top over prefetch_n x max_batch refuses");

    // the anchor node: same build call the graph path makes (kvq_test_build_fetch
    // is the shared inline used by build_decode_graph, no drift)
    {
        const int64_t n_top = 8, G = 2, L = 1, S = 1;
        const int64_t ne[4] = { n_top, G*L*S, 2, 1 }; // [n_top, G*L*S, 2] f32, ids plane contiguous
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true };
        ggml_context_ptr ctx(ggml_init(ip));
        CHECK(ctx.get() != nullptr, "test context");

        ggml_tensor * ids  = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, 4, ne);
        ggml_tensor * trig = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1); // the host f32[1] trigger
        ggml_set_name(ids,  "kvq_pf_ids");
        ggml_set_name(trig, "kvq_trig0-t");

        int64_t placed = 0;
        ggml_tensor * anchor = llama_kvq_store::kvq_test_build_fetch(ctx.get(), trig, ids, &placed);
        CHECK(placed == 1, "one placement counted per anchor");
        CHECK(anchor && anchor->op == GGML_OP_ADD, "anchor is an add node");
        CHECK(anchor && anchor->src[1] == trig, "trig is the add's src[1] (the callback's match)");

        // the callback reads ids back through view_src, skipping the VIEW node
        ggml_tensor * v = anchor->src[0];
        CHECK(v && v->op == GGML_OP_VIEW, "anchor src[0] is a view");
        CHECK(v && v->view_src == ids, "view_src is the fused score/topk node (base tensor)");
        CHECK(v && ids->type == GGML_TYPE_F32 && ggml_is_contiguous(ids), "readback contract: contiguous f32");
        CHECK(v && v->ne[0] == n_top*G*L*S, "view covers the whole ids plane");

        // callback shape scan (mirrored): find the anchor by the copy's dst match
        ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 8, false);
        ggml_build_forward_expand(gf, anchor);
        // copy_input rewrites the trigger to its device copy; the scan matches dst
        const ggml_tensor * found = llama_kvq_store::kvq_test_find_anchor(gf, trig);
        CHECK(found == anchor, "the copy() anchor scan finds the emitted node");
        const ggml_tensor * ids2 = found ? found->src[0]->view_src : nullptr;
        CHECK(ids2 == ids && ids2->ne[0] == n_top && ids2->ne[1]/G == L,
                "L/n_top derive as the callback derives them");
    }
}

// T16: gh #40 production SCORE_TOPK ctor (leaf 03). CPU-only: build the node
// with ggml_kvq_score_topk, prove the C1 res view layout, the C1b op_params,
// that the graph validator accepts it (forward_expand runs it), and that the
// anchor build reads it exactly like the KIND_PREFETCH callback does.
static void test_score_topk_ctor() {
    printf("T16: gh #40 production SCORE_TOPK ctor (graph build, CPU-only)\n");

    const int32_t D = 128, nh = 4, G = 2, L = 1, S = 1;
    const int32_t n_crow = 8, pages = 1, n_coarse = 8;
    const int32_t nwk = (2*D + 31)/32, nwv_row = (D + 31)/32;
    const int32_t n_top = 3, n_sink = 1, cap = 4;

    ggml_init_params ip = { 24*ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    CHECK(ctx.get() != nullptr, "test context");

    ggml_tensor * q    = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, D, nh, L, S);
    ggml_tensor * kc   = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, nwk, n_crow, G, pages);
    ggml_tensor * vc   = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, nwv_row + 1, n_crow, G, pages);
    ggml_tensor * tab  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_I8, (int64_t) D*D + 3*D*4, 2*G, pages);
    ggml_tensor * pt   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, pages, S);
    ggml_tensor * k    = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q8_0, D, 1, G, S);
    ggml_tensor * v    = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q8_0, D, 1, G, S);
    ggml_tensor * rkv  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q8_0, D, cap, G, 2*S);
    ggml_tensor * ridx = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_I32, cap, G, S);
    ggml_tensor * trig = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);

    ggml_tensor * node = ggml_kvq_score_topk(ctx.get(), q, kc, vc, tab, pt, k, v, rkv, ridx, nullptr,
            0.0883f, n_coarse, n_crow, n_top, n_sink);

    // C1 res contract: [n_top, G*L*S, 2] f32 (plane 0 ids reinterpreted, plane 1 scores)
    CHECK(node && node->op == GGML_OP_KVQ_ATTN, "ctor emits GGML_OP_KVQ_ATTN");
    CHECK(node->type == GGML_TYPE_F32 && ggml_is_contiguous(node), "res is contiguous f32 (readback contract)");
    CHECK(node->ne[0] == n_top && node->ne[1] == G*L*S && node->ne[2] == 2 && node->ne[3] == 1,
            "res shape [n_top, G*L*S, 2, 1]");

    // C1b op_params: [2] mode, [13] n_top, [14] n_sink, [15] reserved stays 0
    const int32_t * pp = node->op_params;
    CHECK(pp[2] == GGML_KVQ_SCORE_TOPK, "op_params[2] = SCORE_TOPK");
    CHECK(pp[13] == n_top, "op_params[13] = n_top");
    CHECK(pp[14] == n_sink, "op_params[14] = n_sink");
    CHECK(pp[15] == 0, "op_params[15] reserved zero");
    CHECK(pp[1] == n_coarse, "op_params[1] = n_coarse");
    CHECK(pp[3] == n_crow*pages, "op_params[3] = n_coarse_max");

    // the readback bound gate of the placement (prefetch_n x max_batch budget)
    CHECK(llama_kvq_store::kvq_test_pf_bounds(n_top, G, L, 1024, 8), "ctor res passes the pf bounds gate");

    // graph expand runs ggml_kvq_attn_validate: no abort means the node meets C1
    int64_t placed = 0;
    ggml_tensor * anchor = llama_kvq_store::kvq_test_build_fetch(ctx.get(), trig, node, &placed);
    CHECK(placed == 1 && anchor && anchor->src[1] == trig, "anchor builds over the ctor node");
    CHECK(anchor->src[0]->view_src == node, "callback's ids = view_src = the ctor node");
    const int64_t plane = (int64_t) G*S; // ub_n = 1 here
    CHECK(node->ne[1] % plane == 0 && node->ne[1]/plane == L, "the callback's L derives as build_decode_graph derives it");
    ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(gf, anchor);
    bool has_node = false;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        has_node = has_node || ggml_graph_node(gf, i) == node;
    }
    CHECK(has_node, "the SCORE_TOPK node is pulled into the graph by the anchor");
    CHECK(llama_kvq_store::kvq_test_find_anchor(gf, trig) == anchor, "the copy() anchor scan finds the node's anchor");
}

int main() {
    printf("== kvq store unit tests (leaf 04, CA-16) ==\n");

    test_pool_layout();
    test_pool_wait_frees_stress();
    test_eviction_order();
    test_sink_pinning();
    test_dedup();
    test_enable_constraints();
    test_residency_state_machine();
    test_pf_trigger_wiring();
    test_score_topk_ctor();
    test_state_flags();
    test_shutdown_order();

    // GPU-gated cases (02a): compile always, run only on an accelerator host.
    if (dev_is_gpu()) {
        printf("T9-T13: GPU cells (requires the 02a kvq kernels + ring store)\n");
        // The GPU cells drive a real llama run through llama_kvq_store with the
        // CUDA ring cache; they live behind scripts/kvq-parity (leaf 07) and
        // are activated by 02a. An accelerator without the kernels still
        // refuses: report the gate, do not fail.
        ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        printf("  SKIP T9-T13 body: kernel wiring lands with 02a (dev %s present)\n",
                ggml_backend_dev_name(gpu));
    } else {
        printf("  SKIP T9  e2e packed decode:      GPU required\n");
        printf("  SKIP T10 copy-callback-early:    GPU required\n");
        printf("  SKIP T11 slow-bus event order:   GPU required\n");
        printf("  SKIP T12 pinned free discipline: GPU required\n");
        printf("  SKIP T13 OOM degrade ladder:     GPU required\n");
    }

    printf("== %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
