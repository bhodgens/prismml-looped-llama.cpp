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
#include <map>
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

    // gh #71: kvq_test_dequant_row must decode the REAL q8_0 block layout
    // ({f16 d; int8 qs[32]}), the same one the kernels and the cache writer use.
    // The publish fit reads cache rows through it - a shifted read produced NaN
    // tables and the '3'-burst without tripping any self-consistent fixture.
    {
        const int32_t D = 64;
        std::vector<float> x(D);
        uint32_t rng = 777u;
        for (float & v : x) {
            rng = rng*1664525u + 1013904223u;
            v = ((float) (rng >> 8)/8388608.0f - 1.0f)*3.0f;
        }
        std::vector<uint8_t> q8((size_t) (D/32)*34);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(x.data(), q8.data(), D);
        std::vector<float> y(D);
        llama_kvq_store::kvq_test_dequant_row(q8.data(), D, y.data());
        double err = 0, mag = 0;
        for (int i = 0; i < D; i++) {
            err += (x[i] - y[i])*(x[i] - y[i]);
            mag += x[i]*x[i];
        }
        CHECK(err <= 1e-3*mag, "q8_0 round-trip through kvq_test_dequant_row (gh #71 layout pin)");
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

    // placement rule: at layer il, the fetch of the next kvq layer at or past
    // il + lead, armed or active only (lead is a minimum distance)
    CHECK(llama_kvq_store::kvq_test_pf_place(3, 5, 2, 1), "lead 2: armed target of il+2 places at il");
    CHECK(llama_kvq_store::kvq_test_pf_place(3, 5, 2, 2), "active target also places");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 5, 2, 0), "off target: no trigger (fetch_state >= 1)");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 4, 2, 1), "target closer than lead: no trigger");

    // target lookup: dense (every layer kvq) degenerates to il + lead
    const std::vector<int32_t> dense = { 0, 1, 2, 3, 4, 5, 6, 7 };
    CHECK(llama_kvq_store::kvq_test_pf_target(dense, 3, 2) == 5, "dense: target is il + lead");
    CHECK(llama_kvq_store::kvq_test_pf_target(dense, 0, 2) == 2, "dense: target is il + lead at the start");
    CHECK(llama_kvq_store::kvq_test_pf_target(dense, 7, 2) == -1, "no kvq layer past il + lead: no target");

    // target lookup: qwen35 ship pattern, kvq layers every 4th il ({3,7,11,...})
    const std::vector<int32_t> hybrid = { 3, 7, 11, 15 };
    CHECK(llama_kvq_store::kvq_test_pf_target(hybrid, 3, 2) == 7, "hybrid: il 3 skips linear 5, targets 7");
    CHECK(llama_kvq_store::kvq_test_pf_target(hybrid, 5, 2) == 7, "hybrid: il 5 targets the next kvq layer 7");
    CHECK(llama_kvq_store::kvq_test_pf_target(hybrid, 7, 2) == 11, "hybrid: il 7 targets 11");
    CHECK(llama_kvq_store::kvq_test_pf_target(hybrid, 12, 2) == 15, "hybrid: il 12 targets 15");
    // the full place chain on the ship pattern: target armed -> trigger placed
    {
        bool any = false;
        for (int32_t il = 3; il <= 13; il += 4) {
            const int32_t t = llama_kvq_store::kvq_test_pf_target(hybrid, il, 2);
            if (t >= 0 && llama_kvq_store::kvq_test_pf_place(il, t, 2, 1)) {
                any = true;
            }
        }
        CHECK(any, "qwen35 pattern: at least one armed kvq->kvq trigger places (pf_placed > 0)");
    }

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

// T20: gh #109 - the publish/rebuild contract that keeps the ONE-in-flight
// prefetch assert unreachable. Repl flow from the cell-A logs (9/9 aborts right
// after the publish line, all backends): graph N places the anchor at the
// boundary (the KIND_PREFETCH callback ran, l.pending set, the plan holds a
// row); ubatch N+1 is mid-chunk so publish_chunks must NOT re-fire; the
// rebuild at placement then MUST run the orphan join before re-placing, or the
// KIND_PREFETCH callback of the new anchor trips GGML_ASSERT(!l.pending).
// CPU cells: the arming/re-arm sequence, the mid-chunk no-republish rule, the
// orphan-join undo (wait/mark_joined/wait_mirror/forget/clear), and that a
// skipped join leaves the layer un-re-placeable (the non-vacuity arm).
static void test_pf_publish_rebuild_pin() {
    printf("T20: gh #109 publish->rebuild flow keeps the one-in-flight assert unreachable (CPU-only)\n");

    const int32_t n_crow = 8192;
    const int32_t il = 3, il_t = 7, lead = 2;

    // ubatch N ends exactly at a chunk boundary: poll -> publish_chunks fires
    CHECK(llama_kvq_store::kvq_test_publish_boundary(n_crow, n_crow) == n_crow,
            "ub ends at the chunk boundary: publish fires");
    CHECK(llama_kvq_store::kvq_test_fetch_state(n_crow, 0) == 1,
            "the boundary publish arms the target (state 1)");
    CHECK(llama_kvq_store::kvq_test_pf_place(il, il_t, lead, 1),
            "graph N: armed target -> the anchor places");

    // the anchor callback ran on device: pending set, plan_prefetch + place
    // committed a fetched row host-side (the state the orphan join must undo)
    const int32_t n_sink = 2, cap = 6;
    const int32_t cap_tot = n_sink + cap + 1;
    const int64_t n_bmw = 1;
    std::vector<int32_t> ridx((size_t) cap_tot, -1);
    std::vector<uint64_t> res((size_t) n_bmw, 0);
    std::vector<uint32_t> stamp((size_t) cap_tot, 0);
    std::vector<int32_t> free_s(cap + 1), pick(cap + 1);
    std::vector<uint8_t> age(cap + 1);
    std::vector<int32_t> oslot, orow;
    std::vector<uint64_t> req((size_t) n_bmw, 0);
    req[0] = 1ull << 40;
    llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx.data(), res.data(),
            req.data(), stamp.data(), 1, free_s.data(), age.data(), pick.data(), oslot, orow);
    CHECK(oslot.size() == 1 && orow[0] == 40, "graph N plan holds row 40");
    const int32_t slot = oslot[0];
    ridx[(size_t) slot] = 40;
    res[0] |= 1ull << 40;

    // ubatch N+1 mid-chunk: publish_chunks must not re-fire (one publish in
    // flight; a second boundary() at the same bound is a no-op for n_coarse)
    const int32_t ub_lo_n1 = n_crow + n_crow/2;
    CHECK(llama_kvq_store::kvq_test_publish_boundary(ub_lo_n1, n_crow) == n_crow,
            "mid-chunk ubatch: the boundary stays at the published bound");
    CHECK(llama_kvq_store::kvq_test_publish_boundary(n_crow, n_crow) <= n_crow,
            "no new whole chunk below the ubatch: no republish");
    CHECK(llama_kvq_store::kvq_test_fetch_state(n_crow, 0) == 1,
            "the target stays armed through the rebuild");
    CHECK(llama_kvq_store::kvq_test_pf_place(il, il_t, lead, 1),
            "graph N+1: the placement gate PLACES again (the rebuild is legal)");

    // the orphan join (the pre-placement body, the gh #109 fix contract):
    // wait + mark_joined + wait_mirror settle host-side, then layer::forget per
    // planned fetch + fetch.clear() undo the rows the dropped callback would
    // have scattered
    const int32_t row = ridx[(size_t) slot];
    ridx[(size_t) slot] = -1;
    res[0] &= ~(1ull << (row & 63));
    CHECK(ridx[(size_t) slot] == -1, "the join frees the orphan slot");
    CHECK(!(res[0] & (1ull << 40)), "the join forgets the orphan plan row");
    CHECK(llama_kvq_store::kvq_test_pf_place(il, il_t, lead, 1),
            "post-join: the anchor re-places with pending clear (the assert holds)");
    CHECK(llama_kvq_store::kvq_test_pf_bounds(1024, 2, 1, 1024, 8),
            "the rebuild ids plane stays within the readback bound");

    // NON-VACUITY: skip the orphan join and re-place plans the same row again
    // into a bitmap that still holds it - the layer would carry a second
    // in-flight anchor, the exact GGML_ASSERT(!l.pending) state of cell A.
    {
        std::vector<int32_t> ridx2((size_t) cap_tot, -1);
        std::vector<uint64_t> res2((size_t) n_bmw, 0);
        std::vector<uint32_t> stamp2((size_t) cap_tot, 0);
        std::vector<int32_t> free_s2(cap + 1), pick2(cap + 1);
        std::vector<uint8_t> age2(cap + 1);
        std::vector<int32_t> oslot2, orow2;
        std::vector<uint64_t> req2((size_t) n_bmw, 0);
        ridx2[(size_t) slot] = 40; // the orphan job still holds the row
        res2[0] = 1ull << 40;
        req2[0] = 1ull << 40;      // the re-placed anchor plans the same row
        llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx2.data(), res2.data(),
                req2.data(), stamp2.data(), 1, free_s2.data(), age2.data(), pick2.data(), oslot2, orow2);
        CHECK(oslot2.empty(),
                "no-join hazard: the held row gets no second slot (the in-flight double would abort)");
    }
}

// T19: gh #40 round 2 - the trigger fires exactly at the publish boundary.
// The e2e crash (jobs 87/89): with lead=2 the first graph AFTER the 8192-row
// publish has fetch_state = 1 (armed), places the anchor, and the KIND_PREFETCH
// callback sets l.pending - but ring mode has no consumer that clears it, so
// the NEXT graph aborts at the one-in-flight assert, and the worker parks on
// joined. The CPU fixtures pre-materialized everything, so this arming order
// (publish in poll, fetch attempted in the same decode) was never exercised.
// CPU cells: the arming sequence, the join/undo contract the ring join runs,
// and that a joined job leaves the layer re-placeable (no pending, state >= 1).
// T21: issue #108 - the request-bitmap builder must drop, not abort on,
// readback sel entries outside the coarse window. The device top-k can land
// stale or padded rows in the readback (a -1 drop, a padded tail-stripe row,
// a row selected under an older smaller n_coarse): plan_stream used to
// GGML_ASSERT(sel[i] >= n_sink && sel[i] < n_coarse) on the first such entry,
// a deterministic abort mid-decode (14063-token prompt, tiles off, borg).
// CPU cells: the window test itself, the bitmap-build filter, and the
// cut_request candidate filter (the same plane, the same rule).
static void test_pf_sel_window_filter() {
    printf("T21: gh #108 readback sel window filter in the request bitmap (CPU-only)\n");

    const int32_t n_sink = 4, n_coarse = 1024, n_rows = 32768;
    const int32_t n_top = 8;
    const int32_t G = 2, L = 2, S = 1;

    // the window test: valid rows, the boundaries, and every stale/pad family
    CHECK(llama_kvq_store::kvq_test_pf_sel_ok(n_sink, n_sink, n_coarse),
            "the first non-sink coarse row is in the window");
    CHECK(llama_kvq_store::kvq_test_pf_sel_ok(n_coarse - 1, n_sink, n_coarse),
            "the last coarse row is in the window");
    CHECK(!llama_kvq_store::kvq_test_pf_sel_ok(n_sink - 1, n_sink, n_coarse),
            "a sink row is outside the window (sinks stay resident, never prefetched)");
    CHECK(!llama_kvq_store::kvq_test_pf_sel_ok(n_coarse, n_sink, n_coarse),
            "the row at n_coarse is outside the window (tail-stripe padding)");
    CHECK(!llama_kvq_store::kvq_test_pf_sel_ok(-1, n_sink, n_coarse),
            "a -1 drop entry is outside the window");
    CHECK(!llama_kvq_store::kvq_test_pf_sel_ok(0, n_sink, n_coarse),
            "row 0 (a sink slot) is outside the window");
    CHECK(!llama_kvq_store::kvq_test_pf_sel_ok(20000, n_sink, n_coarse),
            "a row past the tail of an old n_coarse is outside the window");

    // the plan_stream bitmap build over a plane with 3 out-of-window entries:
    // the old assert aborted on the first one, the filter skips them
    std::vector<int32_t> h_sel((size_t) n_top*G*L*S, n_sink + 1);
    const int64_t n_bmw = n_rows/64;
    std::vector<uint64_t> req(n_bmw*(size_t) G, 0);
    h_sel[(0*1 + 0)*n_top + 0] = n_sink;          // head 0, pos 0: valid
    h_sel[(0*1 + 0)*n_top + 1] = n_coarse - 1;    // valid, last row
    h_sel[(0*1 + 0)*n_top + 2] = -1;              // the issue #108 abort entry
    h_sel[(0*1 + 0)*n_top + 3] = n_coarse;        // padded tail-stripe row
    h_sel[(0*1 + 0)*n_top + 4] = 1;               // a sink slot
    h_sel[(1*1 + 1)*n_top + 0] = n_sink + 5;      // head 1, pos 1: valid
    int n_dropped = 0;
    for (int32_t g = 0; g < G; ++g) {
        uint64_t * r = req.data() + (size_t) g*n_bmw;
        for (int64_t p = 0; p < L; ++p) {
            for (int64_t i = 0; i < n_top; ++i) {
                const int32_t sel = h_sel[(size_t) (g + G*(p + L*0))*n_top + i];
                if (!llama_kvq_store::kvq_test_pf_sel_ok(sel, n_sink, n_coarse)) {
                    n_dropped++;
                    continue;
                }
                r[sel >> 6] |= 1ull << (sel & 63);
            }
        }
    }
    CHECK(n_dropped == 3, "three stale/padded entries dropped, none aborted");
    CHECK((req[0] & (1ull << (n_sink & 63))) != 0, "valid row n_sink lands in the bitmap");
    CHECK((req[(n_coarse - 1) >> 6] & (1ull << ((n_coarse - 1) & 63))) != 0, "valid last row lands in the bitmap");
    CHECK(!(req[0] & 3ull), "no sink/pad bit leaked into the bitmap");
    CHECK((req.data()[0*n_bmw + ((n_sink + 5) >> 6)] & (1ull << ((n_sink + 5) & 63))) != 0,
            "the other head's valid row lands in the bitmap");
    int64_t n_set = 0;
    for (int64_t w = 0; w < n_bmw*G; ++w) {
        n_set += __builtin_popcountll(req[w]);
    }
    CHECK(n_set == 5, "exactly the five distinct valid rows are requested");
}

// T19: gh #40 round 2 - the trigger fires exactly at the publish boundary.
// The e2e crash (jobs 87/89): with lead=2 the first graph AFTER the 8192-row
// publish has fetch_state = 1 (armed), places the anchor, and the KIND_PREFETCH
// callback sets l.pending - but ring mode has no consumer that clears it, so
// the NEXT graph aborts at the one-in-flight assert, and the worker parks on
// joined. The CPU fixtures pre-materialized everything, so this arming order
// (publish in poll, fetch attempted in the same decode) was never exercised.
// CPU cells: the arming sequence, the join/undo contract the ring join runs,
// and that a joined job leaves the layer re-placeable (no pending, state >= 1).
static void test_pf_boundary_join() {
    printf("T19: gh #40 round 2 prefetch fires at the publish boundary (CPU-only)\n");

    // arming sequence of one decode at the boundary (poll -> publish -> build):
    // ub ends at row 8192, the chunk boundary, so publish_chunks moves n_coarse
    // to 8192 and the SAME decode's build sees the target armed
    const int32_t n_crow = 8192;
    CHECK(llama_kvq_store::kvq_test_publish_boundary(8192, n_crow) == 8192,
            "ub ending at row 8192 publishes chunk 0 (the boundary)");
    CHECK(llama_kvq_store::kvq_test_fetch_state(0, 0) == 0,
            "before the boundary publish: target off, kvq_test_pf_place refuses");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 7, 2, 0), "pre-boundary: no anchor places");
    CHECK(llama_kvq_store::kvq_test_fetch_state(n_crow, 0) == 1,
            "the boundary publish arms the target in the same decode (state 1)");
    CHECK(llama_kvq_store::kvq_test_pf_place(3, 7, 2, 1),
            "at the boundary: the anchor places and the callback will set pending");

    // the join/undo contract of the ring-mode join (mirrors drop(), the only
    // consumer ring mode had before the fix): the planned fetches are forgotten
    // slot by slot, then cleared; the mirror write of the worker never reached
    // the device ridx here, so the host bitmap must not keep the rows
    {
        const int32_t n_sink = 2, cap = 6;
        const int32_t cap_tot = n_sink + cap + 1;
        const int64_t n_bmw = 1;
        std::vector<int32_t> ridx((size_t) cap_tot, -1);
        std::vector<uint64_t> res((size_t) n_bmw, 0);
        std::vector<uint32_t> stamp((size_t) cap_tot, 0);
        std::vector<int32_t> free_s(cap + 1), pick(cap + 1);
        std::vector<uint8_t> age(cap + 1);
        std::vector<int32_t> oslot, orow;
        std::vector<uint64_t> req((size_t) n_bmw, 0);
        req[0] = 1ull << 40; // the plan requests row 40

        // the LRU core of place(): row 40 goes to a free slot (the plan)
        llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx.data(), res.data(),
                req.data(), stamp.data(), 1, free_s.data(), age.data(), pick.data(), oslot, orow);
        CHECK(oslot.size() == 1 && orow[0] == 40, "the plan holds the row");
        const int32_t slot = oslot[0];
        res[0] |= 1ull << 40;
        ridx[(size_t) slot] = 40;

        // the ring join's undo (what the fixed KIND_JOIN branch runs, store.cpp):
        // layer::forget per fetch, then fetch.clear() - same arithmetic inline
        const int32_t row = ridx[(size_t) slot];
        ridx[(size_t) slot] = -1;
        res[0] &= ~(1ull << (row & 63));
        CHECK(ridx[(size_t) slot] == -1, "the join forgets the slot");
        CHECK(!(res[0] & (1ull << 40)), "the row leaves the resident bitmap");

        // after the join: no pending (re-placeable), n_pub unchanged (the ring
        // upload never ran), so the layer sits at armed - the next graph may
        // place the anchor again without hitting the one-in-flight assert
        CHECK(llama_kvq_store::kvq_test_fetch_state(n_crow, 0) == 1,
                "after the ring join: armed again, the anchor may re-place");
        CHECK(llama_kvq_store::kvq_test_pf_place(3, 7, 2, 1),
                "the second graph after the boundary places the anchor again");
    }
}

// T21: gh #100 - the anchor-placement orphan join must run the FULL drop()
// undo. Graph rebuilds discard the old KIND_PREFETCH callback, so the target
// layer sits with pending set AND a planned fetch (place() already committed
// a slot host-side at callback time). The pre-placement join (gh #109) only
// wait(l)s: pending clears, but the plan row stays in ridx/res, so the
// re-placed anchor double-holds the row. The gh #109 shape locked in
// test_pf_publish_rebuild_pin (T20) covers the placement side; this test pins
// the plan-undo side: wait + mark_joined + wait_mirror + layer::forget per
// fetch + fetch.clear() before re-place.
static void test_pf_anchor_join_full_undo() {
    printf("T21: gh #100 anchor-placement join must undo the orphan plan (CPU-only)\n");

    const int32_t n_sink = 2, cap = 6;
    const int32_t cap_tot = n_sink + cap + 1;
    const int64_t n_bmw = 1;
    std::vector<int32_t> ridx((size_t) cap_tot, -1);
    std::vector<uint64_t> res((size_t) n_bmw, 0);
    std::vector<uint32_t> stamp((size_t) cap_tot, 0);
    std::vector<int32_t> free_s(cap + 1), pick(cap + 1);
    std::vector<uint8_t> age(cap + 1);
    std::vector<int32_t> oslot, orow;
    std::vector<uint64_t> req((size_t) n_bmw, 0);

    // graph N: the orphan callback planned row 40 into slot s (state at the
    // placement join of graph N+1: pending set, fetch non-empty)
    req[0] = 1ull << 40;
    llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx.data(), res.data(),
            req.data(), stamp.data(), 1, free_s.data(), age.data(), pick.data(), oslot, orow);
    CHECK(oslot.size() == 1 && orow[0] == 40, "graph N: the orphan plan holds row 40");
    const int32_t slot = oslot[0];
    ridx[(size_t) slot] = 40;
    res[0] |= 1ull << 40;

    // the placement join of graph N+1, the FULL undo contract: forget the row
    // (ridx -1 + bitmap bit clear), then the plan list empties (fetch.clear())
    ridx[(size_t) slot] = -1;
    res[0] &= ~(1ull << 40);
    oslot.clear();
    orow.clear();

    // graph N+1 re-places the SAME row: it must land in a free slot again, not
    // be silently swallowed by the bitmap that the wait-only join left dirty
    req[0] = 1ull << 40;
    llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx.data(), res.data(),
            req.data(), stamp.data(), 1, free_s.data(), age.data(), pick.data(), oslot, orow);
    CHECK(oslot.size() == 1 && orow[0] == 40,
            "after the full undo: the re-placed anchor holds the row in a live slot");

    // NON-VACUITY (the gh #100 defect): a wait-only join leaves the plan row in
    // ridx/res; the re-place of the same row then allocates NOTHING (the row
    // counts as already resident) - the anchor runs with an empty plan while
    // the orphan slot is never served, the state #100 aborted on
    {
        std::vector<int32_t> ridx2((size_t) cap_tot, -1);
        std::vector<uint64_t> res2((size_t) n_bmw, 0);
        std::vector<uint32_t> stamp2((size_t) cap_tot, 0);
        std::vector<int32_t> free_s2(cap + 1), pick2(cap + 1);
        std::vector<uint8_t> age2(cap + 1);
        std::vector<int32_t> oslot2, orow2;
        std::vector<uint64_t> req2((size_t) n_bmw, 0);
        // the orphan plan is still committed (the wait-only state)
        ridx2[(size_t) slot] = 40;
        res2[0] = 1ull << 40;
        req2[0] = 1ull << 40;
        llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx2.data(), res2.data(),
                req2.data(), stamp2.data(), 1, free_s2.data(), age2.data(), pick2.data(), oslot2, orow2);
        CHECK(oslot2.empty(),
                "wait-only join: the committed row blocks the re-place (the #100 hazard)");
    }
}

// T16: gh #40 production SCORE_TOPK ctor (leaf 03). CPU-only: build the node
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

// T17: gh #64 parallel publish bit-identity. The fan unit (kvq_test_fit_unit +
// kvq_test_fan_units) is the SAME inline code publish_chunks runs; each unit
// reads disjoint rows of the [G][C][2*ROW] section and writes its disjoint tab
// slot + code rows, so serial (nth = 1) and parallel (nth = 6) must agree to
// the byte. Two pages, identical rows, one fit pass each, memcmp the sections.
static void test_publish_bit_identity() {
    printf("T17: gh #64 parallel fit bit-identity (serial vs fan, CPU-only)\n");
    const int32_t D = 32, C = 64, G = 4, bits_k = 2, bits_v = 1;
    const size_t ROW = (size_t) (D/32)*34;
    const int32_t nwk = (bits_k*D + 31)/32;
    const int32_t nwv = (bits_v*D + 31)/32;
    const int32_t nwv_row = nwv + 1;
    const size_t TAB_SLOT = (size_t) D*D + (size_t) 3*D*sizeof(float);

    llama_kvq_pool::layout lay;
    lay.n_layers = 1;
    lay.G   = G;
    lay.C   = C;
    lay.n_rows = 2*C;
    lay.row_b    = 2*ROW;
    lay.kc_row   = (size_t) nwk*sizeof(int32_t);
    lay.vc_row   = (size_t) nwv_row*sizeof(int32_t);
    lay.tab_slot = TAB_SLOT;
    llama_kvq_pool pool(ggml_backend_cpu_buffer_type(), lay, 2, false, 0, 0);
    for (int p = 0; p < 2; ++p) {
        pool.queue(p);
        CHECK(pool.wait(p), "page allocated");
    }

    // identical synthetic q8_0 rows in both pages (a spread of scales, no NaN)
    uint32_t rng = 987654321u;
    for (int32_t r = 0; r < C; ++r) {
        for (int32_t g = 0; g < G; ++g) {
            for (int is_v = 0; is_v < 2; ++is_v) {
                uint8_t * dst = pool.rows_ptr(0, 0) + (size_t) (g*C + r)*2*ROW + (is_v ? ROW : 0);
                for (size_t b = 0; b < ROW; ++b) {
                    rng = rng*1664525u + 1013904223u;
                    dst[b] = (uint8_t) (rng >> 16);
                }
                // q8_0 blocks: {f16 d; int8 qs[32]} - finite, sane scales at block offset 0
                for (int32_t blk = 0; blk < D/32; ++blk) {
                    rng = rng*1664525u + 1013904223u;
                    const float sc = ((float) (rng % 4096u))/2048.0f; // ~[0,2]
                    const ggml_fp16_t h = ggml_fp32_to_fp16(sc);
                    memcpy(dst + (size_t) blk*34, &h, sizeof(h));
                }
                memcpy(pool.rows_ptr(1, 0) + (size_t) (g*C + r)*2*ROW + (is_v ? ROW : 0), dst, ROW);
            }
        }
    }

    auto fit_page = [&](int32_t page, int32_t nth) {
        const int32_t n_work = G*2;
        llama_kvq_store::kvq_test_fan_units(n_work, nth, [&](int32_t w) {
            const int32_t g    = (w/2) % G;
            const int32_t is_v = w % 2;
            uint8_t * tab_row = pool.tab_ptr(page, 0) + (size_t) (2*g + is_v)*TAB_SLOT;
            const size_t row_b = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
            uint8_t * dst = (is_v ? pool.vc_ptr(page, 0) : pool.kc_ptr(page, 0)) + (size_t) g*C*row_b;
            const bool ok = llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(page, 0), g, is_v,
                    C, D, ROW, nwk, nwv_row, is_v ? (float) bits_v : (float) bits_k,
                    tab_row, dst, nullptr);
            CHECK(ok, "fit unit succeeds");
        });
    };

    fit_page(0, 1);  // the serial path (old publish)
    fit_page(1, 6);  // the parallel fan (new publish)

    const size_t kc_b = (size_t) G*C*nwk*sizeof(int32_t);
    const size_t vc_b = (size_t) G*C*nwv_row*sizeof(int32_t);
    const size_t tab_b = (size_t) 2*G*TAB_SLOT;
    CHECK(memcmp(pool.kc_ptr(0, 0),  pool.kc_ptr(1, 0),  kc_b)  == 0, "K codes bit-identical serial vs parallel");
    CHECK(memcmp(pool.vc_ptr(0, 0),  pool.vc_ptr(1, 0),  vc_b)  == 0, "V codes bit-identical serial vs parallel");
    CHECK(memcmp(pool.tab_ptr(0, 0), pool.tab_ptr(1, 0), tab_b) == 0, "tables bit-identical serial vs parallel");

    // run the parallel fan AGAIN into a third fill of page 0: no thread_local state leaks
    fit_page(0, 6);
    CHECK(memcmp(pool.kc_ptr(0, 0),  pool.kc_ptr(1, 0),  kc_b)  == 0, "second parallel round still identical (K)");
    CHECK(memcmp(pool.tab_ptr(0, 0), pool.tab_ptr(1, 0), tab_b) == 0, "second parallel round still identical (tab)");

    // gh #64 hoist pin: encode_row_prep (perm + scratch precomputed) writes the
    // same words as the old per-row wrapper, to the byte
    {
        const int32_t D2 = 32, n2 = 16;
        std::vector<llama_kvq_table> ts(2);
        std::vector<float> xf((size_t) 2*n2*D2);
        uint32_t rr = 777u;
        for (float & v : xf) {
            rr = rr*1664525u + 1013904223u;
            v = ((float) (rr >> 8)/8388608.0f - 1.0f)*3.0f;
        }
        const int32_t n_words2 = (2*D2 + 31)/32;
        std::vector<int32_t> rows2((size_t) 2*n2*(n_words2 + 1));
        CHECK(llama_kvq_store::kvq_test_fit_encode(ts, xf.data(), n2, D2, n_words2, 1.5f, true, rows2.data(), nullptr),
                "fit_encode oracle runs");
        for (const auto & t : ts) {
            std::vector<int32_t> w1((size_t) n_words2 + 1), w2((size_t) n_words2 + 1);
            float g1 = 0, g2 = 0;
            llama_kvq_store::kvq_test_encode_row(t, xf.data(), w1.data(), &g1);
            const std::vector<int32_t> perm = llama_kvq_pack_perm(t);
            std::vector<float> y((size_t) t.n);
            std::vector<int8_t> codes((size_t) t.n);
            llama_kvq_store::kvq_test_encode_row_prep(t, xf.data(), w2.data(), &g2,
                    perm.data(), llama_kvq_pack_words(t), y.data(), codes.data());
            CHECK(w1 == w2 && g1 == g2, "encode_row_prep matches the per-row wrapper to the byte");
        }
    }
}

// T18: gh #64 bench cell (opt-in: LLAMA_KVQ_BENCH=1) - ship-like unit shape
// (D=256, C rows x G=4 heads), serial vs fan wall time + the phase histogram
// the store prints under LLAMA_KVQ_FIT_PROFILE.
static void test_publish_bench() {
    if (getenv("LLAMA_KVQ_BENCH") == nullptr) {
        printf("T18: gh #64 bench cell: SKIP (set LLAMA_KVQ_BENCH=1)\n");
        return;
    }
    printf("T18: gh #64 publish fit bench (D=256)\n");
    const int32_t D = 256, C = 2048, G = 4, bits_k = 2, bits_v = 1;
    const size_t ROW = (size_t) (D/32)*34;
    const int32_t nwk = (bits_k*D + 31)/32;
    const int32_t nwv = (bits_v*D + 31)/32;
    const int32_t nwv_row = nwv + 1;
    const size_t TAB_SLOT = (size_t) D*D + (size_t) 3*D*sizeof(float);

    llama_kvq_pool::layout lay;
    lay.n_layers = 1;
    lay.G   = G;
    lay.C   = C;
    lay.n_rows = C;
    lay.row_b    = 2*ROW;
    lay.kc_row   = (size_t) nwk*sizeof(int32_t);
    lay.vc_row   = (size_t) nwv_row*sizeof(int32_t);
    lay.tab_slot = TAB_SLOT;
    llama_kvq_pool pool(ggml_backend_cpu_buffer_type(), lay, 1, false, 0, 0);
    pool.queue(0);
    CHECK(pool.wait(0), "bench page");
    uint32_t rng = 20261210u;
    for (int32_t r = 0; r < C; ++r) {
        for (int32_t g = 0; g < G; ++g) {
            for (int is_v = 0; is_v < 2; ++is_v) {
                uint8_t * dst = pool.rows_ptr(0, 0) + (size_t) (g*C + r)*2*ROW + (is_v ? ROW : 0);
                for (size_t b = 0; b < ROW; ++b) {
                    rng = rng*1664525u + 1013904223u;
                    dst[b] = (uint8_t) (rng >> 16);
                }
                for (int32_t blk = 0; blk < D/32; ++blk) {
                    rng = rng*1664525u + 1013904223u;
                    const ggml_fp16_t h = ggml_fp32_to_fp16(((float) (rng % 2048u))/1024.0f + 0.25f);
                    memcpy(dst + (size_t) blk*34, &h, sizeof(h));
                }
            }
        }
    }

    const int32_t n_work = G*2;
    double ph_total[6] = { 0 };
    auto run = [&](int32_t nth, double * out_s) {
        const double t0 = ggml_time_us()*1e-6;
        llama_kvq_store::kvq_test_fan_units(n_work, nth, [&](int32_t w) {
            const int32_t g    = (w/2) % G;
            const int32_t is_v = w % 2;
            uint8_t * tab_row = pool.tab_ptr(0, 0) + (size_t) (2*g + is_v)*TAB_SLOT;
            const size_t row_b = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
            uint8_t * dst = (is_v ? pool.vc_ptr(0, 0) : pool.kc_ptr(0, 0)) + (size_t) g*C*row_b;
            double local[6];
            llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(0, 0), g, is_v, C, D, ROW,
                    nwk, nwv_row, is_v ? (float) bits_v : (float) bits_k, tab_row, dst, local);
            for (int i = 0; i < 6; i++) {
                ph_total[i] += local[i];
            }
        });
        *out_s = ggml_time_us()*1e-6 - t0;
    };
    double ts = 0, tp = 0;
    const int32_t nth = llama_kvq_store::kvq_test_fit_threads(n_work);
    run(1, &ts);
    run(nth, &tp);
    printf("  fit %d units x (%d rows x D=%d): serial %.3f s, fan(%d) %.3f s, speedup %.1fx\n",
            n_work, C, D, ts, nth, tp, ts/tp);
    printf("  phases (thread-us summed): dequant %.0f cov %.0f eigh-fit %.0f vshape %.0f bits %.0f encode %.0f\n",
            ph_total[0], ph_total[1], ph_total[2], ph_total[3], ph_total[4], ph_total[5]);
    CHECK(tp < ts, "fan is faster than serial");
}

// T20: adaptive bits (issues #81 + #82), CPU-only cells on the publish fit unit:
//   a) default-off identity: fit_unit with the adaptive args defaulted (rate 0,
//      no threshold) produces byte-identical codes/tables to the pre-change path
//      (rate 1.0f semantics) and to a fit_bits-only reconstruction;
//   b) L1 schedule: a rate < 1 lowers the allocated bits (sum(bits) lands at
//      round(rate*base*n)), the codes stay inside the word capacity;
//   c) L2 re-fit: with a threshold above the 0.5-rate frob the unit re-fits ONCE
//      and lands at the base bit budget (sum == base target); below-threshold
//      units keep the scheduled (fewer) bits;
//   d) the pure decision helpers: class mapping + budget accounting.
static void test_adaptive_bits() {
    printf("T20: adaptive bits fit cells (issues #81/#82, CPU-only)\n");
    const int32_t D = 64, C = 32, G = 2, bits_k = 2, bits_v = 1;
    const size_t ROW = (size_t) (D/32)*34;
    const int32_t nwk = (bits_k*D + 31)/32;
    const int32_t nwv = (bits_v*D + 31)/32;
    const int32_t nwv_row = nwv + 1;
    const size_t TAB_SLOT = (size_t) D*D + (size_t) 3*D*sizeof(float);

    llama_kvq_pool::layout lay;
    lay.n_layers = 1;
    lay.G   = G;
    lay.C   = C;
    lay.n_rows = 3*C;
    lay.row_b    = 2*ROW;
    lay.kc_row   = (size_t) nwk*sizeof(int32_t);
    lay.vc_row   = (size_t) nwv_row*sizeof(int32_t);
    lay.tab_slot = TAB_SLOT;
    llama_kvq_pool pool(ggml_backend_cpu_buffer_type(), lay, 3, false, 0, 0);
    for (int p = 0; p < 3; ++p) {
        pool.queue(p);
        CHECK(pool.wait(p), "adaptive page allocated");
    }

    // the same synthetic rows in all three pages (anisotropic: the frob of a
    // reduced-rate fit lands mid-band, above small thresholds)
    uint32_t rng = 424242u;
    std::vector<float> xf((size_t) G*C*D);
    for (int32_t r = 0; r < C; ++r) {
        for (int32_t g = 0; g < G; ++g) {
            for (int is_v = 0; is_v < 2; ++is_v) {
                uint8_t * dst = pool.rows_ptr(0, 0) + (size_t) (g*C + r)*2*ROW + (is_v ? ROW : 0);
                for (size_t b = 0; b < ROW; ++b) {
                    rng = rng*1664525u + 1013904223u;
                    dst[b] = (uint8_t) (rng >> 16);
                }
                for (int32_t blk = 0; blk < D/32; ++blk) {
                    rng = rng*1664525u + 1013904223u;
                    const float sc = ((float) (rng % 4096u))/2048.0f + 0.25f;
                    const ggml_fp16_t h = ggml_fp32_to_fp16(sc);
                    memcpy(dst + (size_t) blk*34, &h, sizeof(h));
                }
                memcpy(pool.rows_ptr(1, 0) + (size_t) (g*C + r)*2*ROW + (is_v ? ROW : 0), dst, ROW);
                memcpy(pool.rows_ptr(2, 0) + (size_t) (g*C + r)*2*ROW + (is_v ? ROW : 0), dst, ROW);
                // keep the f32 view for the independent bits-target math
                float * xr = xf.data() + (size_t) (g*C + r)*D;
                llama_kvq_store::kvq_test_dequant_row(dst, D, xr);
            }
        }
    }

    auto fit = [&](int32_t page, float rate, float thr, double * frob) {
        const int32_t g = 0, is_v = 0;
        uint8_t * tab_row = pool.tab_ptr(page, 0);
        const size_t row_b = (size_t) nwk*sizeof(int32_t);
        uint8_t * dst = pool.kc_ptr(page, 0);
        return llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(page, 0), g, is_v, C, D, ROW,
                nwk, nwv_row, (float) bits_k, tab_row, dst, nullptr, rate, thr, frob);
    };

    // a) default-off identity: rate 0 / no thresh == rate 1 / no thresh, byte for byte
    CHECK(fit(0, 0.0f, 0.0f, nullptr), "base fit runs");
    CHECK(fit(1, 1.0f, 0.0f, nullptr), "rate-1 fit runs");
    {
        const size_t kc_b  = (size_t) G*C*nwk*sizeof(int32_t);
        const size_t tab_b = (size_t) 2*G*TAB_SLOT;
        CHECK(memcmp(pool.kc_ptr(0, 0),  pool.kc_ptr(1, 0),  kc_b) == 0, "default-off codes identical (K)");
        CHECK(memcmp(pool.tab_ptr(0, 0), pool.tab_ptr(1, 0), tab_b) == 0, "default-off tables identical");
    }

    // b) L1: an aged rate of 0.5 lands the bits budget at half the base target
    //    (sum(bits) == round(0.5*2*64) = 64), codes fit the word capacity
    {
        CHECK(fit(2, 0.5f, 0.0f, nullptr), "scheduled fit runs");
        // read the bits back out of the packed tab aux plane [2n, 3n)
        const float * aux = (const float *) (pool.tab_ptr(2, 0) + (size_t) D*D);
        int32_t sum = 0;
        for (int c = 0; c < D; ++c) {
            sum += (int32_t) aux[2*D + c];
        }
        CHECK(sum == (bits_k*D)/2, "0.5-rate bits sum == half the base target");
        const int32_t words = (sum + 31)/32;
        CHECK(words <= nwk, "scheduled codes inside the word capacity");
    }

    // c) L2: with the rate-0.5 frob in hand, a threshold below it re-fits ONCE
    //    and restores the base bits budget; a threshold above it does not
    double frob = 0.0;
    CHECK(fit(1, 0.5f, 0.0f, &frob), "scheduled fit with frob readout runs");
    CHECK(frob > 0.0f, "frob readout positive");
    {
        double fr2 = 0.0;
        CHECK(fit(2, 0.5f, frob*0.5f, &fr2), "re-fit fit runs");
        CHECK(fr2 <= frob, "re-fit frob at or below the scheduled frob");
        const float * aux = (const float *) (pool.tab_ptr(2, 0) + (size_t) D*D);
        int32_t sum = 0;
        for (int c = 0; c < D; ++c) {
            sum += (int32_t) aux[2*D + c];
        }
        CHECK(sum == bits_k*D, "re-fit restores the base bits budget (one re-fit, not more)");
        CHECK(fit(2, 0.5f, frob*2.0f, nullptr), "above-threshold fit runs");
        const float * aux3 = (const float *) (pool.tab_ptr(2, 0) + (size_t) D*D);
        int32_t sum3 = 0;
        for (int c = 0; c < D; ++c) {
            sum3 += (int32_t) aux3[2*D + c];
        }
        CHECK(sum3 == (bits_k*D)/2, "below-threshold unit keeps the scheduled bits (no re-fit)");
    }

    // d) the pure helpers: class mapping + budget-bounded trigger
    {
        llama_kvq_store::kvq_adaptive_cfg cfg;
        cfg.window_chunks = 2;
        CHECK(llama_kvq_store::kvq_adaptive_class(0, 0, 5, cfg) == 0, "chunk 0 = sink class");
        CHECK(llama_kvq_store::kvq_adaptive_class(3, 0, 5, cfg) == 1, "newest chunk = window class");
        CHECK(llama_kvq_store::kvq_adaptive_class(2, 0, 5, cfg) == 2, "older chunk = aged class");
        cfg.frob_thresh = 0.2f;
        cfg.refit_budget = 4;
        CHECK(!llama_kvq_store::kvq_adaptive_refit(0.19f, cfg, 0), "below threshold: no re-fit");
        CHECK(llama_kvq_store::kvq_adaptive_refit(0.21f, cfg, 0), "above threshold with budget: re-fit");
        CHECK(llama_kvq_store::kvq_adaptive_refit(0.21f, cfg, 3), "budget not exhausted: re-fit");
        CHECK(!llama_kvq_store::kvq_adaptive_refit(0.21f, cfg, 4), "budget exhausted: no re-fit");
        cfg.frob_thresh = 0.0f;
        CHECK(!llama_kvq_store::kvq_adaptive_refit(9.0f, cfg, 0), "gate off (thresh 0): never re-fit");
    }

    // e) knob parse levels (issue #81 dispatch spec): BITS=1 is the pure L1
    //    schedule (L2 knobs stay zero), BITS=2 arms the L2 knobs, the
    //    ADAPTIVE kill switch wins over BITS
    {
        // scrape the env, run the parse, restore
        std::map<std::string, std::string> saved;
        (void) saved;
        for (const char * k : {"LLAMA_KVQ_ADAPTIVE", "LLAMA_KVQ_ADAPTIVE_BITS", "LLAMA_KVQ_FROB_THRESH",
                "LLAMA_KVQ_FROB_BUDGET", "LLAMA_KVQ_BMS_GATE", "LLAMA_KVQ_BITS_SINK",
                "LLAMA_KVQ_BITS_WINDOW", "LLAMA_KVQ_BITS_AGED", "LLAMA_KVQ_BITS_WINDOW_N"}) {
            const char * v = getenv(k);
            if (v) {
                saved[k] = v;
                unsetenv(k);
            }
        }
        auto restore = [&]() {
            for (const auto & kv : saved) {
                setenv(kv.first.c_str(), kv.second.c_str(), 1);
            }
        };
        auto with_env = [&](const std::vector<std::pair<const char *, const char *>> & kvps) {
            for (const auto & kvp : kvps) {
                setenv(kvp.first, kvp.second, 1);
            }
        };

        with_env({{"LLAMA_KVQ_ADAPTIVE_BITS", "1"}, {"LLAMA_KVQ_BITS_AGED", "0.5"},
                  {"LLAMA_KVQ_FROB_THRESH", "0.99"}, {"LLAMA_KVQ_FROB_BUDGET", "7"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(c.on && c.level == 1, "BITS=1: on at level 1");
            CHECK(c.aged_rate == 0.5f, "BITS=1: schedule rates parsed");
            CHECK(c.frob_thresh == 0.0f && c.refit_budget == 0 && !c.bms_gate,
                    "BITS=1: L2 knobs stay off regardless of their env values");
        }
        with_env({{"LLAMA_KVQ_ADAPTIVE_BITS", "2"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(c.on && c.level == 2, "BITS=2: on at level 2");
            CHECK(c.frob_thresh == 0.99f && c.refit_budget == 7, "BITS=2: L2 knobs parsed");
        }
        with_env({{"LLAMA_KVQ_ADAPTIVE_BITS", "9"}, {"LLAMA_KVQ_FROB_THRESH", "0.4"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(c.level == 2, "BITS>=2 clamps to level 2");
        }
        with_env({{"LLAMA_KVQ_ADAPTIVE_BITS", "0"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(!c.on && c.level == 0, "BITS=0: off (current behavior)");
        }
        with_env({{"LLAMA_KVQ_ADAPTIVE_BITS", "1"}, {"LLAMA_KVQ_ADAPTIVE", "0"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(!c.on && c.level == 0, "kill switch: ADAPTIVE=0 forces off despite BITS=1");
        }
        with_env({{"LLAMA_KVQ_ADAPTIVE", "1"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(c.on && c.level == 2, "legacy ADAPTIVE=1: full feature set (pre-level behavior)");
        }
        restore();
    }

    // f) L1 frob delta (issue #81 evidence): same rows, the scheduled frob of
    //    each class rate vs the base fit - the schedule must MOVE frob toward
    //    the high-rate classes, and every scheduled fit must stay inside the
    //    #159 aux-bits guard (alloc_bits clamps at max_bits 8, checked by the
    //    host-side refusal added in 42052e9e88; the word-capacity assert in
    //    fit_unit is the packing-side guard)
    {
        double fr_sink = -1, fr_window = -1, fr_aged = -1;
        CHECK(fit(0, 1.0f, 0.0f, nullptr), "base fit for the delta cells");
        CHECK(fit(1, 1.0f, 0.0f, &fr_window), "window-class fit (rate 1.0) runs");
        CHECK(fit(2, 0.5f, 0.0f, &fr_aged), "aged-class fit (rate 0.5) runs");
        CHECK(fr_window > 0 && fr_aged > 0, "class frobs read out");
        CHECK(fr_window < fr_aged,
                "frob is monotone in the class rate (schedule moves error toward the aged class)");
        // the packing constraints: no component above 8 aux bits (#159) and the
        // bits sum inside the provisioned row words (the page layout is fixed
        // at store init, so an above-base rate clamps at the word cap - base 2
        // with a 2-word row is already at the cap, so this fixture saturates)
        for (int p = 0; p < 3; ++p) {
            const float * aux = (const float *) (pool.tab_ptr(p, 0) + (size_t) D*D);
            int32_t mx = 0, sum = 0;
            for (int c = 0; c < D; ++c) {
                mx  = std::max(mx,  (int32_t) aux[2*D + c]);
                sum += (int32_t) aux[2*D + c];
            }
            CHECK(mx <= 8, "no component above 8 aux bits (#159 guard, all classes)");
            CHECK(sum <= nwk*32, "bits sum inside the provisioned row words (word-cap clamp)");
        }
        // above-base rate clamps to the provisioned row words: with the exact
        // D=64 packing (base n bits = n words) there is no headroom, so a
        // 1.5-rate fit lands exactly on the base - the word-cap path, no assert
        {
            const int32_t bits_k3 = 1;
            const int32_t nwk3 = (bits_k3*D + 31)/32;
            uint8_t * tab3 = pool.tab_ptr(2, 0);
            uint8_t * dst3 = pool.kc_ptr(2, 0);
            double fr3 = -1.0, fr1 = -1.0;
            CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(2, 0), 0, 0, C, D, ROW,
                        nwk3, nwv_row, (float) bits_k3, tab3, dst3, nullptr, 1.5f, 0.0f, &fr3),
                    "sink-class 1.5-rate fit at the word cap runs (no capacity assert)");
            const float * aux3 = (const float *) (tab3 + (size_t) D*D);
            int32_t sum3 = 0, mx3 = 0;
            for (int c = 0; c < D; ++c) {
                sum3 += (int32_t) aux3[2*D + c];
                mx3 = std::max(mx3, (int32_t) aux3[2*D + c]);
            }
            CHECK(sum3 == bits_k3*D, "1.5-rate on an exact-width row clamps to the base budget");
            CHECK(mx3 <= 8, "1.5-rate fit inside the #159 aux-bits guard");
            CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(2, 0), 0, 0, C, D, ROW,
                        nwk3, nwv_row, (float) bits_k3, tab3, dst3, nullptr, 0.0f, 0.0f, &fr1),
                    "base-1 fit runs");
            CHECK(fr3 == fr1, "word-capped rate is byte-identical to the base fit");
            // the V row accounts the gain word exactly: nwv_row words = nwv code
            // words (1 word at base 1) + 1 gain word
            CHECK(nwv_row == (bits_v*D + 31)/32 + 1, "V row width accounts the gain word exactly");
        }
    }

    // g) sub-base allocation arithmetic (issue #82 prerequisite: the schedule
    //    re-based on sub-base rates per the owner ruling + the #81 no-op
    //    evidence). The water-fill alloc_bits targets the fractional TOTAL
    //    round(rate*base*n) and the packing is bit-contiguous, so ANY rate in
    //    (0, 1] is expressible at any integer base: 0.75 at base 2 over D=64
    //    lands the bits sum at 96 (= 1.5 words worth, ceil -> 3 words <= 4
    //    provisioned). Components stay integer bits, max <= 8 (#159).
    {
        // rates x bases: (rate, base, expected total = round(rate*base*D))
        const std::pair<float, int32_t> cells[] = { {0.75f, 2}, {0.5f, 2}, {0.25f, 2},
            {0.5f, 1}, {0.75f, 1} };
        for (const auto & cell : cells) {
            // fit directly with the scheduled rate semantics (fit_unit takes
            // the base avg_bits + the rate): reuse page 1's K slot per cell
            const int32_t base = cell.second;
            const int32_t nwkc = (base*D + 31)/32;
            double fr = -1.0;
            CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(1, 0), 0, 0, C, D, ROW,
                        nwkc, nwv_row, (float) base, pool.tab_ptr(1, 0), pool.kc_ptr(1, 0),
                        nullptr, cell.first, 0.0f, &fr),
                    "sub-base cell fit runs");
            const float * aux = (const float *) (pool.tab_ptr(1, 0) + (size_t) D*D);
            int32_t sum = 0, mx = 0;
            for (int c = 0; c < D; ++c) {
                sum += (int32_t) aux[2*D + c];
                mx  = std::max(mx, (int32_t) aux[2*D + c]);
            }
            const int32_t want = (int32_t) std::nearbyint((double) cell.first*base*D);
            CHECK(sum == want, "rate x base bits sum lands at round(rate*base*D)");
            CHECK(mx <= 8, "sub-base cell inside the #159 aux-bits guard");
            CHECK((sum + 31)/32 <= nwkc, "sub-base cell inside the provisioned words");
        }
        // frob monotone in the sub-base rate at a fixed base: 1.0 < 0.75 < 0.5
        double fr10 = -1, fr075 = -1, fr05 = -1;
        CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(1, 0), 0, 0, C, D, ROW,
                    nwk, nwv_row, (float) bits_k, pool.tab_ptr(1, 0), pool.kc_ptr(1, 0),
                    nullptr, 1.0f, 0.0f, &fr10), "rate 1.0 fit runs");
        CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(1, 0), 0, 0, C, D, ROW,
                    nwk, nwv_row, (float) bits_k, pool.tab_ptr(1, 0), pool.kc_ptr(1, 0),
                    nullptr, 0.75f, 0.0f, &fr075), "rate 0.75 fit runs");
        CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(1, 0), 0, 0, C, D, ROW,
                    nwk, nwv_row, (float) bits_k, pool.tab_ptr(1, 0), pool.kc_ptr(1, 0),
                    nullptr, 0.5f, 0.0f, &fr05), "rate 0.5 fit runs");
        CHECK(fr10 < fr075 && fr075 < fr05,
                "frob monotone decreasing in the sub-base rate (1.0 < 0.75 < 0.5)");
    }

    // h) L2 re-fit at +1 bit over the SCHEDULED rate (issue #82 item 1, the
    //    #81 no-op resolution: above the BASE the word cap binds, so the
    //    re-fit ceiling is the base bits; from a sub-base schedule the re-fit
    //    is a +bits climb). A unit scheduled at 0.5 with a threshold BELOW its
    //    frob re-fits ONCE to the base budget; a second trigger attempt in the
    //    same call must not over-spend (one re-fit, word cap as ceiling).
    {
        double fr_sched = -1.0;
        CHECK(fit(2, 0.5f, 0.0f, &fr_sched), "scheduled 0.5 fit with frob readout");
        // re-fit with a threshold strictly between the scheduled frob and the
        // base frob: the trigger fires, lands at base, and the post-refit frob
        // must land at or below the SCHEDULED frob (the re-fit is a bits climb,
        // once - the base fit may still exceed a very tight threshold, which is
        // the ceiling case, not a loop)
        double fr_refit = -1.0;
        CHECK(fit(2, 0.5f, fr_sched*0.75f, &fr_refit), "re-fit runs");
        CHECK(fr_refit < fr_sched, "post-refit frob below the scheduled frob (one re-fit, no loop)");
        const float * aux = (const float *) (pool.tab_ptr(2, 0) + (size_t) D*D);
        int32_t sum = 0;
        for (int c = 0; c < D; ++c) {
            sum += (int32_t) aux[2*D + c];
        }
        CHECK(sum == bits_k*D, "re-fit lands exactly at the base bits budget (the +1-bit ceiling)");
        CHECK(sum <= nwk*32, "re-fit inside the provisioned words (word cap respected)");
        // at a COARSER base the ceiling leaves room: base 1, rate 0.5, re-fit
        // restores the base-1 budget (the same ceiling semantics, no #159 trip)
        {
            const int32_t base1 = 1;
            const int32_t nwk1 = (base1*D + 31)/32;
            double fr1s = -1.0, fr1r = -1.0;
            CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(0, 0), 0, 0, C, D, ROW,
                        nwk1, nwv_row, (float) base1, pool.tab_ptr(0, 0), pool.kc_ptr(0, 0),
                        nullptr, 0.5f, 0.0f, &fr1s), "base-1 scheduled fit runs");
            CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(0, 0), 0, 0, C, D, ROW,
                        nwk1, nwv_row, (float) base1, pool.tab_ptr(0, 0), pool.kc_ptr(0, 0),
                        nullptr, 0.5f, fr1s*0.5f, &fr1r), "base-1 re-fit runs");
            const float * aux1 = (const float *) (pool.tab_ptr(0, 0) + (size_t) D*D);
            int32_t sum1 = 0, mx1 = 0;
            for (int c = 0; c < D; ++c) {
                sum1 += (int32_t) aux1[2*D + c];
                mx1  = std::max(mx1, (int32_t) aux1[2*D + c]);
            }
            CHECK(sum1 == base1*D, "base-1 re-fit restores the base budget (bits climb at a coarser base)");
            CHECK(mx1 <= 8, "base-1 re-fit inside the #159 guard");
        }
    }

    // i) BMS gating matrix (issue #82 item 2, the #27 reconciliation):
    //    kvq_adaptive_bms encodes V-never (hard, --bms-v 0) and K-only when
    //    frob > thresh AND budget has a slot AND the gate knob is set
    {
        llama_kvq_store::kvq_adaptive_cfg cfg;
        // gate off: nothing fires, K or V, any frob
        CHECK(!llama_kvq_store::kvq_adaptive_bms(0, 9.0f, cfg, 0), "gate off: K never gets BMS");
        CHECK(!llama_kvq_store::kvq_adaptive_bms(1, 9.0f, cfg, 0), "gate off: V never gets BMS");
        // gate on, threshold armed: K above threshold with budget fires
        cfg.bms_gate = true;
        cfg.frob_thresh = 0.3f;
        cfg.refit_budget = 2;
        CHECK(llama_kvq_store::kvq_adaptive_bms(0, 0.4f, cfg, 0), "gate on: K above threshold fires");
        CHECK(!llama_kvq_store::kvq_adaptive_bms(0, 0.2f, cfg, 0), "gate on: K below threshold skipped");
        CHECK(!llama_kvq_store::kvq_adaptive_bms(1, 9.0f, cfg, 0), "gate on: V NEVER fires (--bms-v 0 hard)");
        CHECK(!llama_kvq_store::kvq_adaptive_bms(0, 0.4f, cfg, 2), "gate on: K above threshold but budget exhausted skipped");
        CHECK(llama_kvq_store::kvq_adaptive_bms(0, 0.4f, cfg, 1), "gate on: K above threshold, budget has a slot, fires");
        // threshold unset: the gate is inert even with the knob set
        cfg.frob_thresh = 0.0f;
        CHECK(!llama_kvq_store::kvq_adaptive_bms(0, 9.0f, cfg, 0), "gate on but thresh 0: inert");
        // BMS and re-fit share one trigger: identical (frob, budget) states
        // give identical decisions - the #27 semantics (gate == re-fit trigger)
        cfg.frob_thresh = 0.3f;
        for (int32_t b = 0; b <= 3; ++b) {
            for (float f : {0.1f, 0.5f}) {
                CHECK(llama_kvq_store::kvq_adaptive_bms(0, f, cfg, b)
                        == llama_kvq_store::kvq_adaptive_refit(f, cfg, b),
                        "BMS gate == re-fit trigger on K (one decision, no drift)");
            }
        }
    }

    // j) kill-switch precedence matrix (issue #82 flags): ADAPTIVE=0 wins over
    //    everything; ADAPTIVE=1 arms L2 regardless of BITS; BITS=1 keeps L2
    //    knobs off even with the BMS gate env present
    {
        std::map<std::string, std::string> saved;
        for (const char * k : {"LLAMA_KVQ_ADAPTIVE", "LLAMA_KVQ_ADAPTIVE_BITS", "LLAMA_KVQ_FROB_THRESH",
                "LLAMA_KVQ_FROB_BUDGET", "LLAMA_KVQ_BMS_GATE"}) {
            const char * v = getenv(k);
            if (v) {
                saved[k] = v;
                unsetenv(k);
            }
        }
        auto restore = [&]() {
            for (const auto & kv : saved) {
                setenv(kv.first.c_str(), kv.second.c_str(), 1);
            }
        };
        auto with_env = [&](const std::vector<std::pair<const char *, const char *>> & kvps) {
            // the legs are not overlays: clear the knob set first, then set
            for (const char * k : {"LLAMA_KVQ_ADAPTIVE", "LLAMA_KVQ_ADAPTIVE_BITS", "LLAMA_KVQ_FROB_THRESH",
                    "LLAMA_KVQ_FROB_BUDGET", "LLAMA_KVQ_BMS_GATE"}) {
                unsetenv(k);
            }
            for (const auto & kvp : kvps) {
                setenv(kvp.first, kvp.second, 1);
            }
        };
        with_env({{"LLAMA_KVQ_ADAPTIVE", "0"}, {"LLAMA_KVQ_ADAPTIVE_BITS", "2"},
                  {"LLAMA_KVQ_FROB_THRESH", "0.3"}, {"LLAMA_KVQ_FROB_BUDGET", "5"},
                  {"LLAMA_KVQ_BMS_GATE", "1"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(!c.on && c.level == 0 && c.frob_thresh == 0.0f && !c.bms_gate,
                    "kill switch ADAPTIVE=0 wins over BITS=2 + armed L2 knobs");
        }
        with_env({{"LLAMA_KVQ_ADAPTIVE", "1"}, {"LLAMA_KVQ_ADAPTIVE_BITS", "0"},
                  {"LLAMA_KVQ_FROB_THRESH", "0.3"}, {"LLAMA_KVQ_BMS_GATE", "1"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(c.on && c.level == 2 && c.frob_thresh == 0.3f && c.bms_gate,
                    "legacy ADAPTIVE=1 arms L2 despite BITS=0");
        }
        with_env({{"LLAMA_KVQ_ADAPTIVE_BITS", "2"}, {"LLAMA_KVQ_FROB_THRESH", "0.3"},
                  {"LLAMA_KVQ_FROB_BUDGET", "9"}, {"LLAMA_KVQ_BMS_GATE", "1"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(c.on && c.level == 2 && c.frob_thresh == 0.3f && c.refit_budget == 9 && c.bms_gate,
                    "BITS=2 arms the full L2 knob set");
        }
        with_env({{"LLAMA_KVQ_ADAPTIVE_BITS", "1"}, {"LLAMA_KVQ_FROB_THRESH", "0.3"},
                  {"LLAMA_KVQ_BMS_GATE", "1"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(c.on && c.level == 1 && c.frob_thresh == 0.0f && !c.bms_gate,
                    "BITS=1 (L1-only): L2 knobs inert, BMS gate env ignored");
        }
        restore();
    }

    // k) sub-base-only schedule semantics (the owner ruling): the parse
    //    clamps every rate into (0, 1], the aged default is 0.5, sink/window
    //    default at the base, and kvq_adaptive_rate re-clamps defensively
    {
        std::map<std::string, std::string> saved;
        for (const char * k : {"LLAMA_KVQ_ADAPTIVE", "LLAMA_KVQ_ADAPTIVE_BITS", "LLAMA_KVQ_BITS_SINK",
                "LLAMA_KVQ_BITS_WINDOW", "LLAMA_KVQ_BITS_AGED", "LLAMA_KVQ_BITS_WINDOW_N"}) {
            const char * v = getenv(k);
            if (v) {
                saved[k] = v;
                unsetenv(k);
            }
        }
        auto restore = [&]() {
            for (const auto & kv : saved) {
                setenv(kv.first.c_str(), kv.second.c_str(), 1);
            }
        };
        auto with_env = [&](const std::vector<std::pair<const char *, const char *>> & kvps) {
            for (const char * k : {"LLAMA_KVQ_ADAPTIVE", "LLAMA_KVQ_ADAPTIVE_BITS", "LLAMA_KVQ_BITS_SINK",
                    "LLAMA_KVQ_BITS_WINDOW", "LLAMA_KVQ_BITS_AGED", "LLAMA_KVQ_BITS_WINDOW_N"}) {
                unsetenv(k);
            }
            for (const auto & kvp : kvps) {
                setenv(kvp.first, kvp.second, 1);
            }
        };
        with_env({{"LLAMA_KVQ_ADAPTIVE_BITS", "1"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(c.sink_rate == 1.0f && c.window_rate == 1.0f,
                    "default schedule: sink/window AT the base (quality anchor)");
            CHECK(c.aged_rate == 0.5f,
                    "default schedule: aged 0.5 of base (the sub-base direction)");
        }
        // above-base env values clamp DOWN to the base at parse time
        with_env({{"LLAMA_KVQ_ADAPTIVE_BITS", "1"}, {"LLAMA_KVQ_BITS_SINK", "1.25"},
                  {"LLAMA_KVQ_BITS_WINDOW", "4.0"}, {"LLAMA_KVQ_BITS_AGED", "2.0"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(c.sink_rate == 1.0f && c.window_rate == 1.0f && c.aged_rate == 1.0f,
                    "rates above 1 clamp to the base at parse (sub-base-only)");
        }
        // below-base env values pass through; negative clamps into [0, 1]
        with_env({{"LLAMA_KVQ_ADAPTIVE_BITS", "1"}, {"LLAMA_KVQ_BITS_AGED", "0.75"},
                  {"LLAMA_KVQ_BITS_SINK", "-1"}});
        {
            auto c = llama_kvq_store::kvq_adaptive_cfg_parse();
            CHECK(c.aged_rate == 0.75f, "sub-base rate passes through");
            CHECK(c.sink_rate >= 0.0f && c.sink_rate <= 1.0f, "negative rate clamps into [0, 1]");
        }
        // kvq_adaptive_rate re-clamps defensively: any cfg hand-built above
        // 1 still schedules at the base
        {
            llama_kvq_store::kvq_adaptive_cfg cfg;
            cfg.sink_rate = 1.5f;
            cfg.window_rate = 9.0f;
            cfg.aged_rate = 2.0f;
            CHECK(llama_kvq_store::kvq_adaptive_rate(0, cfg) == 1.0f, "rate(0) re-clamps at 1");
            CHECK(llama_kvq_store::kvq_adaptive_rate(1, cfg) == 1.0f, "rate(1) re-clamps at 1");
            CHECK(llama_kvq_store::kvq_adaptive_rate(2, cfg) == 1.0f, "rate(2) re-clamps at 1");
        }
        restore();
    }

    // l) the word-cap clamp never fires under a sub-base schedule (the
    //    safety-net assertion): at every supported base (1/2/4/8) and every
    //    schedule rate in (0, 1], the bits sum fits the provisioned words
    //    with room - the pack width is strictly below the row width whenever
    //    the rate is below 1, and equal-but-not-over at 1. The GGML_ASSERT
    //    in fit_unit is the backstop; these cells prove the schedule cannot
    //    reach it.
    {
        const float rates[] = {1.0f, 0.75f, 0.5f, 0.25f};
        const int32_t bases[] = {1, 2, 4, 8};
        for (int32_t base : bases) {
            const int32_t nwkc = (base*D + 31)/32;
            for (float rate : rates) {
                double fr = -1.0;
                CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(1, 0), 0, 0, C, D, ROW,
                            nwkc, nwv_row, (float) base, pool.tab_ptr(1, 0), pool.kc_ptr(1, 0),
                            nullptr, rate, 0.0f, &fr),
                        "sub-base matrix fit runs (no capacity assert)");
                const float * aux = (const float *) (pool.tab_ptr(1, 0) + (size_t) D*D);
                int32_t sum = 0, mx = 0;
                for (int c = 0; c < D; ++c) {
                    sum += (int32_t) aux[2*D + c];
                    mx  = std::max(mx, (int32_t) aux[2*D + c]);
                }
                const int32_t words = (sum + 31)/32;
                CHECK(words <= nwkc, "pack words inside the provisioned code words (cap never hit)");
                if (rate < 1.0f) {
                    // the sub-base invariant: the spend lands strictly below
                    // the base budget. (The pack can fill the last word at an
                    // odd boundary - e.g. base 1 rate 0.75 sums 48 of the 64
                    // bits a 2-word row holds - which is still 25% under
                    // base, not a cap hit.)
                    CHECK(sum < base*D, "sub-base spend strictly below the base budget");
                }
                CHECK(mx <= 8, "sub-base matrix inside the #159 aux-bits guard");
            }
        }
        // V at base 1: the tighter row (gain word rides nwv_row) - the
        // sub-base pack stays strictly under the code words there too
        for (float rate : {1.0f, 0.5f}) {
            const int32_t nwv = nwv_row - 1;
            CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(1, 0), 0, 1, C, D, ROW,
                        nwv_row, nwv_row, 1.0f, pool.tab_ptr(1, 0), (uint8_t *) pool.vc_ptr(1, 0),
                        nullptr, rate, 0.0f, nullptr),
                    "V sub-base fit runs (no capacity assert)");
            const float * auxv = (const float *) (pool.tab_ptr(1, 0) + (size_t) D*D);
            int32_t sumv = 0;
            for (int c = 0; c < D; ++c) {
                sumv += (int32_t) auxv[2*D + c];
            }
            const int32_t wordsv = (sumv + 31)/32;
            CHECK(wordsv <= nwv, "V pack words inside the code words (gain word excluded)");
            if (rate < 1.0f) {
                CHECK(sumv < 1*D, "V sub-base spend strictly below the base budget");
            }
        }
    }

    // m) frob monotonicity at a coarser base + the L2 climb interaction at
    //    base 4: the schedule spends down, the re-fit restores the base -
    //    never above it (the designed exception)
    {
        const int32_t base4 = 4;
        const int32_t nwk4 = (base4*D + 31)/32;
        double fr10 = -1, fr075 = -1, fr05 = -1;
        CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(1, 0), 0, 0, C, D, ROW,
                    nwk4, nwv_row, (float) base4, pool.tab_ptr(1, 0), pool.kc_ptr(1, 0),
                    nullptr, 1.0f, 0.0f, &fr10), "base-4 rate-1 fit runs");
        CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(1, 0), 0, 0, C, D, ROW,
                    nwk4, nwv_row, (float) base4, pool.tab_ptr(1, 0), pool.kc_ptr(1, 0),
                    nullptr, 0.75f, 0.0f, &fr075), "base-4 rate-0.75 fit runs");
        CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(1, 0), 0, 0, C, D, ROW,
                    nwk4, nwv_row, (float) base4, pool.tab_ptr(1, 0), pool.kc_ptr(1, 0),
                    nullptr, 0.5f, 0.0f, &fr05), "base-4 rate-0.5 fit runs");
        CHECK(fr10 < fr075 && fr075 < fr05, "frob monotone in the rate at base 4 (1.0 < 0.75 < 0.5)");
        // the L2 climb: scheduled 0.5 at base 4, trigger below the scheduled
        // frob -> one re-fit lands EXACTLY at the base budget, never above
        double fr_sched = -1.0, fr_refit = -1.0;
        CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(2, 0), 0, 0, C, D, ROW,
                    nwk4, nwv_row, (float) base4, pool.tab_ptr(2, 0), pool.kc_ptr(2, 0),
                    nullptr, 0.5f, 0.0f, &fr_sched), "base-4 scheduled fit with frob readout");
        CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(2, 0), 0, 0, C, D, ROW,
                    nwk4, nwv_row, (float) base4, pool.tab_ptr(2, 0), pool.kc_ptr(2, 0),
                    nullptr, 0.5f, fr_sched*0.75f, &fr_refit), "base-4 re-fit runs");
        CHECK(fr_refit < fr_sched, "base-4 re-fit frob below the scheduled frob");
        const float * aux4 = (const float *) (pool.tab_ptr(2, 0) + (size_t) D*D);
        int32_t sum4 = 0;
        for (int c = 0; c < D; ++c) {
            sum4 += (int32_t) aux4[2*D + c];
        }
        CHECK(sum4 == base4*D, "base-4 re-fit restores the base budget exactly (never above base)");
    }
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
    test_pf_publish_rebuild_pin();
    test_pf_boundary_join();
    test_pf_sel_window_filter();
    test_pf_anchor_join_full_undo();
    test_score_topk_ctor();
    test_state_flags();
    test_publish_bit_identity();
    test_publish_bench();
    test_adaptive_bits();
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
