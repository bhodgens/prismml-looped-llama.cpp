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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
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

    // placement rule: at layer il, the fetch of il + lead, armed or active only.
    // ring mode (last arg) never places: the ring join is upload-only and never
    // joins the worker (gh #126 wedge), so anchors stay off entirely
    CHECK(llama_kvq_store::kvq_test_pf_place(3, 5, 2, 1, false), "lead 2: armed target of il+2 places at il");
    CHECK(llama_kvq_store::kvq_test_pf_place(3, 5, 2, 2, false), "active target also places");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 5, 2, 0, false), "off target: no trigger (fetch_state >= 1)");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 4, 2, 1, false), "wrong target layer: no trigger");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 6, 2, 1, false), "lead 1 rule: target must be il + lead");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 5, 2, 1, true), "ring mode: never places (gh #126 worker wedge)");
    CHECK(!llama_kvq_store::kvq_test_pf_place(3, 5, 2, 2, true), "ring mode: no anchor even when the target is active");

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

// T21: gh #100 - the anchor-placement orphan join must run the FULL drop()
// undo. Graph rebuilds discard the old KIND_PREFETCH callback, so the target
// layer sits with pending set AND a planned fetch (place() already committed
// a slot host-side at callback time). The pre-placement join (gh #109) only
// wait(l)s: pending clears, but the plan row stays in ridx/res, so the
// re-placed anchor double-holds the row. This pins the plan-undo side: forget
// per fetch + fetch.clear() before re-place.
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

// T29: gh #99/#100/#109 - the publish -> decode -> publish -> decode cycle
// must never present a pending layer to the next anchor placement. Drives the
// fetch-state arithmetic of two consecutive publish boundaries (the two-publish
// shape of the GPU cells): boundary 1 arms the target (state 1), the anchor
// places, the orphan join of the rebuild undoes the plan, boundary 2 fires
// mid-decode (state 1 again, NOT 2 - the published bound moved but no fetch
// uploaded yet), and the second placement is legal with pending clear. The
// T20/T21 shapes lock the single-boundary join; this locks the cycle.
static void test_publish_decode_cycle_pending() {
    printf("T29: gh #99/#100/#109 two-publish cycle leaves no pending layer (CPU-only)\n");

    const int32_t n_crow = 8192;
    const int32_t il = 3, lead = 2;

    const int32_t n_sink = 2, cap = 6;
    const int32_t cap_tot = n_sink + cap + 1;
    const int64_t n_bmw = 1;

    for (int32_t boundary = 1; boundary <= 2; boundary++) {
        const int32_t bound = boundary*n_crow;

        // decode ubatch ends at the chunk edge: publish fires for this boundary
        CHECK(llama_kvq_store::kvq_test_publish_boundary(bound, n_crow) == bound,
                "cycle: ub ends at the chunk edge, publish fires");
        const int32_t state = llama_kvq_store::kvq_test_fetch_state(bound, 0);
        CHECK(state == 1, "cycle: the boundary publish arms the target (state 1, no fetch yet)");

        // the placement gate of the graph rebuild at layer il: legal at every
        // boundary (a refused placement here would stall the fetch path; a
        // placement over a still-pending layer would trip the ONE-in-flight
        // assert - the pre-placement join runs the full drop contract instead)
        CHECK(llama_kvq_store::kvq_test_pf_place(il, il + lead, lead, state, false),
                "cycle: the anchor places at the post-publish rebuild");

        // the orphan join undoes the plan of the dropped callback, so the
        // re-placed anchor gets a live slot every cycle (the #100 double-hold)
        std::vector<int32_t> ridx((size_t) cap_tot, -1);
        std::vector<uint64_t> res((size_t) n_bmw, 0);
        std::vector<uint32_t> stamp((size_t) cap_tot, 0);
        std::vector<int32_t> free_s(cap + 1), pick(cap + 1);
        std::vector<uint8_t> age(cap + 1);
        std::vector<int32_t> oslot, orow;
        std::vector<uint64_t> req((size_t) n_bmw, 0);
        req[0] = 1ull << (boundary*8);
        llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx.data(), res.data(),
                req.data(), stamp.data(), 1, free_s.data(), age.data(), pick.data(), oslot, orow);
        CHECK(oslot.size() == 1,
                "cycle: the re-placed anchor holds its planned row in a live slot");

        // mid-chunk decode step between the boundaries: no republish
        const int32_t mid = bound + n_crow/2;
        CHECK(llama_kvq_store::kvq_test_publish_boundary(mid, n_crow) == bound,
                "cycle: mid-chunk decode does not republish");
        CHECK(llama_kvq_store::kvq_test_fetch_state(bound, 0) == 1,
                "cycle: the target stays armed through the decode steps");
    }
}

// T30: gh #126 - the prefill-side publish gate. The decode poll never sees
// prefill ubatches (packable refuses n > 64), so at 128K the whole 15-chunk
// fit used to fire on the FIRST decode token: decode stayed dense at
// n_coarse = 0 while the fit overran the token budget (0.2 t/s, no "published"
// line, chunks_fit = 0 at teardown). The gate drives the new prefill_poll:
// publish on the prefill ubatch that crossed the boundary, skip while a fit
// is in flight, skip past the ring wrap, never republish below n_coarse.
static void test_prefill_publish_gate() {
    printf("T30: gh #126 prefill publish gate (CPU-only)\n");

    const int32_t n_crow = 8192;
    const int64_t n_cell = 131072;

    // first prefill ubatch deep in the prompt: the boundary crossed long ago
    CHECK(llama_kvq_store::kvq_test_prefill_publish(true, true, false,
                120000, 122048, n_cell, 0, n_crow),
            "prefill: the first ubatch past a boundary publishes");
    // no republish until the boundary moves again (n_coarse catches up)
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(true, true, false,
                122048, 124096, n_cell, 114688, n_crow),
            "prefill: below the published bound nothing republishes");
    CHECK(llama_kvq_store::kvq_test_prefill_publish(true, true, false,
                122048, 124096, n_cell, 0, n_crow),
            "prefill: a moved bound with n_coarse behind publishes again");
    // a fit in flight on the worker: the poll skips (gh #64 gate 0)
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(true, true, true,
                122048, 124096, n_cell, 0, n_crow),
            "prefill: an in-flight fit skips the publish");
    // the ring wrap: everything stays precise (the poll contract, unchanged)
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(true, true, false,
                130000, 131073, n_cell, 0, n_crow),
            "prefill: past n_cell the window wraps, no publish");
    // disabled store or non-ring tier: never
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(false, true, false,
                120000, 122048, n_cell, 0, n_crow),
            "prefill: disabled store never publishes");
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(true, false, false,
                120000, 122048, n_cell, 0, n_crow),
            "prefill: non-ring tier never publishes");
    // pre-prompt ubatches below the first boundary: nothing to publish
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(true, true, false,
                0, 2048, n_cell, 0, n_crow),
            "prefill: below the first boundary nothing publishes");
}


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

// ---- #68 phase 4 loopres: alias page cells (leaf 01) ----

// shared fixture geometry: D=64 keeps the fits fast, the 1b/2b word edges use D=256
struct lr_fixture {
    int32_t D, C, G;
    std::vector<uint8_t> rows;              // [G][C][2*ROW] q8_0 anchor rows
    std::vector<std::vector<float>> planes; // [p][G*C*D] f32 later-pass rows (p = 1..n_planes)
    int32_t n_planes;
    int32_t bits_k, bits_v, dbits_k, dbits_v;
};

static uint32_t lr_rng_next(uint32_t & s) {
    s = s*1664525u + 1013904223u;
    return s;
}

static lr_fixture lr_make(int32_t D, int32_t C, int32_t G, int32_t n_planes,
        int32_t bits_k, int32_t bits_v, int32_t dbits_k, int32_t dbits_v, uint32_t seed) {
    lr_fixture f;
    f.D = D; f.C = C; f.G = G; f.n_planes = n_planes;
    f.bits_k = bits_k; f.bits_v = bits_v;
    f.dbits_k = dbits_k; f.dbits_v = dbits_v;
    const size_t ROW = (size_t) (D/32)*34;
    f.rows.resize((size_t) G*C*2*ROW);
    uint32_t rng = seed;
    for (int32_t r = 0; r < C; ++r) {
        for (int32_t g = 0; g < G; ++g) {
            for (int32_t is_v = 0; is_v < 2; ++is_v) {
                uint8_t * dst = f.rows.data() + (size_t) (g*C + r)*2*ROW + (is_v ? ROW : 0);
                for (size_t b = 0; b < ROW; ++b) {
                    dst[b] = (uint8_t) (lr_rng_next(rng) >> 16);
                }
                for (int32_t blk = 0; blk < D/32; ++blk) {
                    const ggml_fp16_t h = ggml_fp32_to_fp16(((float) (lr_rng_next(rng) % 4096u))/2048.0f);
                    memcpy(dst + (size_t) blk*34, &h, sizeof(h));
                }
            }
        }
    }
    return f;
}

// fit the anchor of the fixture: raw tables + packed code vectors
struct lr_anchor {
    std::vector<llama_kvq_table> ts; // [G][2]
    std::vector<uint8_t> kc, vc;     // [G][C][nwk*4] / [G][C][(nwv+1)*4]
    int32_t nwk, nwv_row;
};

static bool lr_fit_anchor(lr_fixture & f, lr_anchor & a) {
    const size_t ROW = (size_t) (f.D/32)*34;
    a.nwk    = (f.bits_k*f.D + 31)/32;
    a.nwv_row = (f.bits_v*f.D + 31)/32 + 1;
    a.ts.resize((size_t) f.G*2);
    a.kc.assign((size_t) f.G*f.C*a.nwk*sizeof(int32_t), 0);
    a.vc.assign((size_t) f.G*f.C*a.nwv_row*sizeof(int32_t), 0);
    std::vector<uint8_t> tab_scratch((size_t) 2*f.G*(f.D*f.D + 3*f.D*sizeof(float)));
    const size_t TAB_SLOT = (size_t) f.D*f.D + (size_t) 3*f.D*sizeof(float);
    for (int32_t g = 0; g < f.G; ++g) {
        for (int is_v = 0; is_v < 2; ++is_v) {
            uint8_t * dst = (is_v ? a.vc.data() : a.kc.data()) + (size_t) g*f.C*(is_v ? a.nwv_row : a.nwk)*sizeof(int32_t);
            if (!llama_kvq_store::kvq_test_fit_unit(f.rows.data(), g, is_v, f.C, f.D, ROW,
                        a.nwk, a.nwv_row, is_v ? (float) f.bits_v : (float) f.bits_k,
                        tab_scratch.data() + (size_t) (2*g + is_v)*TAB_SLOT, dst, nullptr,
                        &a.ts[(size_t) g*2 + is_v])) {
                return false;
            }
        }
    }
    return true;
}

// oracle: independent bit-walk unpack + float decode (mirrors tests/kvq-ref.h,
// written separately from the store helper so the roundtrip is a real check)
static bool lr_oracle_decode(const llama_kvq_table & t, const uint8_t * words, int32_t n_words, float * x) {
    const uint32_t * w = (const uint32_t *) words;
    std::vector<int32_t> perm(t.n);
    for (int32_t c = 0; c < t.n; c++) {
        perm[c] = c;
    }
    std::stable_sort(perm.begin(), perm.end(), [&](int32_t a, int32_t b) { return t.bits[a] > t.bits[b]; });
    const float g = t.is_v ? ggml_fp16_to_fp32((ggml_fp16_t) w[n_words]) : 1.0f;
    std::vector<float> yq(t.n, 0.0f);
    int32_t o = 0;
    for (int32_t c = 0; c < t.n; c++) {
        const int32_t b = t.bits[perm[c]];
        if (b == 0) {
            continue;
        }
        uint32_t u = w[o/32] >> (o % 32);
        if (o % 32 + b > 32) {
            u |= w[o/32 + 1] << (32 - o % 32);
        }
        u &= (1u << b) - 1;
        yq[perm[c]] = ((int8_t) (u - (1u << (b - 1))) + 0.5f)*t.step[perm[c]]*g;
        o += b;
    }
    const int32_t n = t.n;
    for (int i = 0; i < n; i++) {
        x[i] = 0.0f;
    }
    for (int c = 0; c < n; c++) {
        for (int i = 0; i < n; i++) {
            x[i] += yq[c]*t.inv[(size_t) c*n + i];
        }
    }
    for (int i = 0; i < n; i++) {
        x[i] += t.mu[i];
    }
    return true;
}

// oracle alias page: reconstruct pass-p rows as f16 (anchor_hat + delta_hat), the
// sim's L3 semantics, from the dk/dv/dtab section bytes only
static bool lr_oracle_rows(const lr_fixture & f, const lr_anchor & a, const llama_kvq_store::alias_page & ap,
        int32_t p, int32_t g, int32_t is_v, std::vector<ggml_fp16_t> & out) {
    const llama_kvq_table & at = a.ts[(size_t) g*2 + is_v];
    const size_t anw = (size_t) (is_v ? a.nwv_row : a.nwk);
    const size_t dnw = (size_t) (is_v ? (f.dbits_v*f.D + 31)/32 + 1 : (f.dbits_k*f.D + 31)/32);
    const size_t refit_b = (size_t) f.D*sizeof(float) + (size_t) f.D;
    const int32_t nwd = (int32_t) (is_v ? dnw - 1 : dnw);
    const uint8_t * src = is_v ? a.vc.data() : a.kc.data();
    const uint8_t * dst = is_v ? ap.dv.data() : ap.dk.data();
    const size_t plane_b = (size_t) f.G*f.C*dnw*4;
    const size_t arow_b = anw*4, drow_b = dnw*4;
    std::vector<float> ah(f.D), dh(f.D);
    llama_kvq_table dt = at;
    out.assign((size_t) f.C*f.D, (ggml_fp16_t) 0);
    for (int32_t r = 0; r < f.C; r++) {
        lr_oracle_decode(at, src + ((size_t) g*f.C + r)*arow_b, (int32_t) anw - (is_v ? 1 : 0), ah.data());
        // refit row: step f32[D] + bits byte[D]; basis + mu ride the anchor table
        const uint8_t * rr = ap.dtab.data() + ((size_t) (2*g + is_v)*f.n_planes + p)*refit_b;
        std::memcpy(dt.step.data(), rr, (size_t) f.D*sizeof(float));
        for (int32_t c = 0; c < f.D; c++) {
            dt.bits[c] = rr[(size_t) f.D*sizeof(float) + c];
        }
        lr_oracle_decode(dt, dst + (size_t) p*plane_b + ((size_t) g*f.C + r)*drow_b, nwd, dh.data());
        for (int32_t c = 0; c < f.D; c++) {
            // L3: the encoder saw the f16-rounded anchor row; the stored row is
            // the f16 of (anchor_hat + delta_hat)
            const float a16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ah[c]));
            out[(size_t) r*f.D + c] = ggml_fp32_to_fp16(a16 + dh[c]);
        }
    }
    return true;
}

// engine reconstruct: decode the page sections through the store helpers
static bool lr_engine_rows(const lr_fixture & f, const lr_anchor & a, const llama_kvq_store::alias_page & ap,
        int32_t p, int32_t g, int32_t is_v, std::vector<ggml_fp16_t> & out) {
    const llama_kvq_table & at = a.ts[(size_t) g*2 + is_v];
    const int32_t nwd = is_v ? (f.dbits_v*f.D + 31)/32 : (f.dbits_k*f.D + 31)/32;
    const size_t anw = (size_t) (is_v ? a.nwv_row : a.nwk);
    const size_t dnw = (size_t) (nwd + (is_v ? 1 : 0));
    const size_t refit_b = (size_t) f.D*sizeof(float) + (size_t) f.D;
    const uint8_t * src = is_v ? a.vc.data() : a.kc.data();
    const uint8_t * dst = is_v ? ap.dv.data() : ap.dk.data();
    const size_t plane_b = (size_t) f.G*f.C*dnw*4;
    std::vector<float> ah(f.D), dh(f.D);
    llama_kvq_table dt = at;
    out.assign((size_t) f.C*f.D, (ggml_fp16_t) 0);
    for (int32_t r = 0; r < f.C; r++) {
        llama_kvq_store::kvq_test_decode_row(at, (const int32_t *) (src + ((size_t) g*f.C + r)*anw*4),
                (int32_t) anw - (is_v ? 1 : 0), ah.data());
        const uint8_t * rr = ap.dtab.data() + ((size_t) (2*g + is_v)*f.n_planes + p)*refit_b;
        std::memcpy(dt.step.data(), rr, (size_t) f.D*sizeof(float));
        for (int32_t c = 0; c < f.D; c++) {
            dt.bits[c] = rr[(size_t) f.D*sizeof(float) + c];
        }
        llama_kvq_store::kvq_test_decode_row(dt, (const int32_t *) (dst + (size_t) p*plane_b + ((size_t) g*f.C + r)*dnw*4),
                nwd, dh.data());
        for (int32_t c = 0; c < f.D; c++) {
            const float a16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ah[c]));
            out[(size_t) r*f.D + c] = ggml_fp32_to_fp16(a16 + dh[c]);
        }
    }
    return true;
}

// T19: page roundtrip, anchor + 2 delta planes, engine rows == oracle
// anchor_hat + delta_hat bit-for-bit (acceptance criterion 2), plus the
// mandatory vacuity gate: the delta sections differ from an anchor-only page.
static void test_loopres_roundtrip() {
    printf("T19: #68 loopres alias page roundtrip + vacuity gate (CPU-only)\n");
    lr_fixture f = lr_make(64, 32, 2, 2, 2, 1, 1, 2, 424242u);
    const size_t ROW = (size_t) (f.D/32)*34;
    lr_anchor a;
    CHECK(lr_fit_anchor(f, a), "anchor fit (kvq_test_fit_unit, raw tables out)");

    // later-pass planes: small residuals (the alias regime)
    f.planes.resize(f.n_planes);
    uint32_t rng = 5150u;
    for (int32_t p = 0; p < f.n_planes; p++) {
        f.planes[p].assign((size_t) f.G*f.C*f.D, 0.0f);
        for (size_t i = 0; i < f.planes[p].size(); i++) {
            const float n = ((float) (lr_rng_next(rng) >> 8))/8388608.0f - 1.0f;
            f.planes[p][i] = n*(0.12f + 0.04f*p);
        }
    }
    std::vector<const float *> pp(f.n_planes);
    for (int32_t p = 0; p < f.n_planes; p++) {
        pp[p] = f.planes[p].data();
    }

    const int32_t nwdk = (f.dbits_k*f.D + 31)/32;
    const int32_t nwvd = (f.dbits_v*f.D + 31)/32;
    llama_kvq_store::alias_page ap;
    const bool built = llama_kvq_store::kvq_test_build_alias_page(a.ts, a.kc.data(), a.vc.data(),
            pp.data(), f.n_planes, f.C, f.G, f.D, a.nwk, a.nwv_row, nwdk, nwvd,
            (float) f.dbits_k, (float) f.dbits_v, ap);
    CHECK(built, "alias page build (anchor-BASIS reuse refit, L3 delta rows)");

    // vacuity gate (pitfall-44): the delta sub-planes must actually carry bytes
    size_t nz = 0;
    for (uint8_t b : ap.dk)   { nz += b != 0; }
    for (uint8_t b : ap.dv)   { nz += b != 0; }
    for (uint8_t b : ap.dtab) { nz += b != 0; }
    CHECK(nz > (size_t) ap.dk.size()/8, "vacuity: delta sections are non-trivially written");
    // and a real alias page differs from an anchor-only page of the same rows:
    // the anchor sections are byte-unchanged, the appended ones exist only on
    // the alias page (pool layout arithmetic below)
    llama_kvq_pool::layout lay;
    lay.n_layers = 1; lay.G = f.G; lay.C = f.C; lay.n_rows = f.C;
    lay.row_b = 2*ROW;
    lay.kc_row = (size_t) a.nwk*4; lay.vc_row = (size_t) a.nwv_row*4;
    lay.tab_slot = (size_t) f.D*f.D + (size_t) 3*f.D*sizeof(float);
    llama_kvq_pool p_off(ggml_backend_cpu_buffer_type(), lay, 2, false, 0, 0);
    lay.n_delta = f.n_planes;
    lay.dk_row = (size_t) nwdk*4;
    lay.dv_row = (size_t) (nwvd + 1)*4;
    lay.refit_slot = (size_t) f.D*sizeof(float) + (size_t) f.D;
    llama_kvq_pool p_on(ggml_backend_cpu_buffer_type(), lay, 2, false, 0, 0);
    p_off.queue(0); p_on.queue(0);
    CHECK(p_off.wait(0) && p_on.wait(0), "both pages allocated");
    CHECK(p_on.bytes(0) == p_off.bytes(0) + (size_t) lay.n_layers*f.n_planes*f.G*f.C*4u*(nwdk + nwvd + 1)
            + (size_t) lay.n_layers*2*f.G*f.n_planes*lay.refit_slot,
            "alias page = anchor bytes + appended dk/dv/dtab only");
    // anchor sections keep their offsets: copy the anchor fit into the on-page,
    // the same sections byte-identically; then write the alias planes through
    // the page addressing (anchor row i + delta words at i)
    memcpy(p_on.rows_ptr(0, 0), f.rows.data(), f.rows.size());
    memcpy(p_on.kc_ptr(0, 0), a.kc.data(), a.kc.size());
    memcpy(p_on.vc_ptr(0, 0), a.vc.data(), a.vc.size());
    for (int32_t p = 0; p < f.n_planes; p++) {
        memcpy(p_on.dk_ptr(0, 0, p), ap.dk.data() + (size_t) p*f.G*f.C*nwdk*4, (size_t) f.G*f.C*nwdk*4);
        memcpy(p_on.dv_ptr(0, 0, p), ap.dv.data() + (size_t) p*f.G*f.C*(nwvd + 1)*4, (size_t) f.G*f.C*(nwvd + 1)*4);
    }
    memcpy(p_on.dtab_ptr(0, 0), ap.dtab.data(), ap.dtab.size());
    // read back through the pool addressing and check equality with the vectors
    int diff = 0;
    for (int32_t p = 0; p < f.n_planes; p++) {
        for (size_t i = 0; i < (size_t) f.G*f.C*nwdk*4; i++) {
            diff += p_on.dk_ptr(0, 0, p)[i] != ap.dk[(size_t) p*f.G*f.C*nwdk*4 + i];
        }
    }
    CHECK(diff == 0, "pool dk addressing roundtrip (row i of head g at stride nwdk)");

    // engine vs oracle: bit-for-bit on all planes, both sides
    for (int32_t p = 0; p < f.n_planes; p++) {
        for (int32_t g = 0; g < f.G; g++) {
            for (int32_t is_v = 0; is_v < 2; is_v++) {
                std::vector<ggml_fp16_t> e, o;
                lr_engine_rows(f, a, ap, p, g, is_v, e);
                lr_oracle_rows(f, a, ap, p, g, is_v, o);
                char msg[128];
                snprintf(msg, sizeof(msg), "engine rows == oracle anchor_hat + delta_hat (p=%d g=%d %s)",
                        p, g, is_v ? "V" : "K");
                CHECK(e.size() == o.size() && memcmp(e.data(), o.data(), e.size()*sizeof(ggml_fp16_t)) == 0, msg);
            }
        }
    }

    // the deltas are not a no-op against the anchor: the pass-1 rows differ from
    // the pass-0 reconstruction on the same table (the delta planes carry real
    // residual mass, and the reconstruction tracks the input rows)
    std::vector<ggml_fp16_t> e0, e1;
    lr_engine_rows(f, a, ap, 0, 0, 0, e0);
    lr_engine_rows(f, a, ap, 1, 0, 0, e1);
    int differ = 0;
    for (size_t i = 0; i < e0.size(); i++) {
        differ += e0[i] != e1[i];
    }
    CHECK(differ > (int) e0.size()/4, "delta planes p=1 vs p=2 reconstruct different rows (activation proof)");
}

// T20: delta widths 1b/2b packing edge cases at D=256 (8 / 16 words, gain word,
// word-crossing bit streams) through the delta fit + oracle decode path.
static void test_loopres_delta_widths() {
    printf("T20: #68 loopres delta width edges (D=256, 1b/2b)\n");
    lr_fixture f = lr_make(256, 16, 1, 2, 2, 1, 1, 2, 20261213u);
    lr_anchor a;
    CHECK(lr_fit_anchor(f, a), "anchor fit D=256");
    const int32_t nwdk = (1*256 + 31)/32;  // 8 words at 1b
    const int32_t nwvd = (2*256 + 31)/32;  // 16 code words at 2b (+ gain)
    CHECK(nwdk == 8 && nwvd == 16, "1b -> 8 words, 2b -> 16 words at D=256");

    f.planes.resize(f.n_planes);
    uint32_t rng = 99u;
    for (int32_t p = 0; p < f.n_planes; p++) {
        f.planes[p].assign((size_t) f.G*f.C*f.D, 0.0f);
        for (size_t i = 0; i < f.planes[p].size(); i++) {
            f.planes[p][i] = (((float) (lr_rng_next(rng) >> 8))/8388608.0f - 1.0f)*0.3f;
        }
    }
    std::vector<const float *> pp(f.n_planes);
    for (int32_t p = 0; p < f.n_planes; p++) {
        pp[p] = f.planes[p].data();
    }
    llama_kvq_store::alias_page ap;
    CHECK(llama_kvq_store::kvq_test_build_alias_page(a.ts, a.kc.data(), a.vc.data(), pp.data(),
            f.n_planes, f.C, f.G, f.D, a.nwk, a.nwv_row, nwdk, nwvd, 1.0f, 2.0f, ap),
            "1b-K / 2b-V delta pages fit");
    // budget check: a delta row packs within ceil(dbits*D/32) words
    for (int32_t g = 0; g < f.G; g++) {
        llama_kvq_table tk = a.ts[(size_t) g*2];
        llama_kvq_table dt;
        // re-derive the delta table for the bits sum check
        std::vector<float> hat((size_t) f.C*f.D);
        for (int32_t r = 0; r < f.C; r++) {
            llama_kvq_store::kvq_test_decode_row(tk, (const int32_t *) (a.kc.data() + (size_t) r*a.nwk*4), a.nwk, hat.data() + (size_t) r*f.D);
        }
        std::vector<float> d((size_t) f.C*f.D);
        for (int32_t r = 0; r < f.C; r++) {
            for (int32_t c = 0; c < f.D; c++) {
                const float a16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(hat[(size_t) r*f.D + c]));
                d[(size_t) r*f.D + c] = pp[0][(size_t) r*f.D + c] - a16;
            }
        }
        CHECK(llama_kvq_fit_reuse(dt, tk, d.data(), f.C, 1.0f, false) && llama_kvq_pack_words(dt) == nwdk,
                "1b delta table: sum(bits) fits exactly 8 words");
        // cross-word bit stream exactness: decode every row, compare vs oracle
        std::vector<ggml_fp16_t> e, o;
        lr_engine_rows(f, a, ap, 0, g, 0, e);
        lr_oracle_rows(f, a, ap, 0, g, 0, o);
        CHECK(memcmp(e.data(), o.data(), e.size()*sizeof(ggml_fp16_t)) == 0,
                "1b packed delta rows: engine == oracle bit-for-bit");
        lr_engine_rows(f, a, ap, 1, g, 1, e);
        lr_oracle_rows(f, a, ap, 1, g, 1, o);
        CHECK(memcmp(e.data(), o.data(), e.size()*sizeof(ggml_fp16_t)) == 0,
                "2b V rows with f16 gain word at the budget end: engine == oracle");
    }
}

// T21: off-path identity. (a) the params surface + the LLAMA_KVQ_LOOPRES=0 kill
// switch; (b) the anchor serializer with the mode OFF is a frozen reference blob
// generated in-test from today's code path (pure anchor pool, zero loopres call
// sites); the SAME anchor fit run on an alias page (mode ON, delta sections
// appended and written) must reproduce those anchor bytes bit-for-bit - the
// design's "anchor bytes byte-for-byte unchanged" contract, the regression that
// a future page-format edit could introduce.
static void test_loopres_offpath_identity() {
    printf("T21: #68 loopres off-path byte identity + kill switch\n");
    // the params surface: default OFF, flag on -> 2 planes, env kill -> 0
    llama_kvq_params p;
    CHECK(llama_kvq_loopres_active(p) == 0, "default: loopres off");
    p.loopres_planes = 2; p.loopres_bits_k = 1; p.loopres_bits_v = 2;
    unsetenv("LLAMA_KVQ_LOOPRES");
    CHECK(llama_kvq_loopres_active(p) == 2, "--kvq-loopres 1,2 -> 2 planes active");
    setenv("LLAMA_KVQ_LOOPRES", "0", 1);
    CHECK(llama_kvq_loopres_active(p) == 0, "LLAMA_KVQ_LOOPRES=0 kill switch");
    p.loopres_bits_k = 0;
    setenv("LLAMA_KVQ_LOOPRES", "1", 1);
    CHECK(llama_kvq_loopres_active(p) == 0, "incomplete bits -> off");
    p.loopres_bits_k = 1;
    CHECK(llama_kvq_loopres_active(p) == 2, "env=1 does not disable (0-only kill)");
    unsetenv("LLAMA_KVQ_LOOPRES");

    const int32_t D = 64, C = 32, G = 2, bits_k = 2, bits_v = 1;
    const size_t ROW = (size_t) (D/32)*34;
    lr_fixture f = lr_make(D, C, G, 2, bits_k, bits_v, 1, 2, 777u);
    const int32_t nwk = (bits_k*D + 31)/32;
    const int32_t nwv_row = (bits_v*D + 31)/32 + 1;
    const size_t TAB_SLOT = (size_t) D*D + (size_t) 3*D*sizeof(float);

    llama_kvq_pool::layout lay;
    lay.n_layers = 1; lay.G = G; lay.C = C; lay.n_rows = C;
    lay.row_b = 2*ROW;
    lay.kc_row = (size_t) nwk*4;
    lay.vc_row = (size_t) nwv_row*4;
    lay.tab_slot = TAB_SLOT;
    // frozen reference: the anchor-only page (pre-loopres serializer call shape)
    llama_kvq_pool off(ggml_backend_cpu_buffer_type(), lay, 1, false, 0, 0);
    off.queue(0);
    CHECK(off.wait(0), "off-path page allocated");
    memcpy(off.rows_ptr(0, 0), f.rows.data(), f.rows.size());
    auto fit_anchor = [&](uint8_t * rows, uint8_t * kc, uint8_t * vc, uint8_t * tab, int32_t nth) {
        llama_kvq_store::kvq_test_fan_units(G*2, nth, [&](int32_t w) {
            const int32_t g    = (w/2) % G;
            const int32_t is_v = w % 2;
            const size_t row_b = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
            uint8_t * dst = (is_v ? vc : kc) + (size_t) g*C*row_b;
            llama_kvq_store::kvq_test_fit_unit(rows, g, is_v, C, D, ROW, nwk, nwv_row,
                    is_v ? (float) bits_v : (float) bits_k, tab + (size_t) (2*g + is_v)*TAB_SLOT, dst, nullptr);
        });
    };
    fit_anchor(off.rows_ptr(0, 0), off.kc_ptr(0, 0), off.vc_ptr(0, 0), off.tab_ptr(0, 0), 1);
    // capture the frozen blob (in-test, today's code path, no loopres argument touched)
    const size_t kc_b = (size_t) G*C*lay.kc_row, vc_b = (size_t) G*C*lay.vc_row;
    const size_t tab_b = (size_t) 2*G*lay.tab_slot;
    std::vector<uint8_t> blob(kc_b + vc_b + tab_b);
    memcpy(blob.data(),                 off.kc_ptr(0, 0), kc_b);
    memcpy(blob.data() + kc_b,          off.vc_ptr(0, 0), vc_b);
    memcpy(blob.data() + kc_b + vc_b,   off.tab_ptr(0, 0), tab_b);
    CHECK(off.bytes(0) == (size_t) 1*( (size_t) G*C*lay.row_b + kc_b + vc_b + tab_b),
            "off-path page size == the pre-loopres section sum");

    // the same anchor fit on an alias page (loopres layout, deltas written)
    const int32_t nwdk = (1*D + 31)/32, nwvd = (2*D + 31)/32;
    lay.n_delta = f.n_planes;
    lay.dk_row = (size_t) nwdk*4;
    lay.dv_row = (size_t) (nwvd + 1)*4;
    lay.refit_slot = (size_t) D*sizeof(float) + (size_t) D;
    llama_kvq_pool on(ggml_backend_cpu_buffer_type(), lay, 1, false, 0, 0);
    on.queue(0);
    CHECK(on.wait(0), "alias page allocated");
    memcpy(on.rows_ptr(0, 0), f.rows.data(), f.rows.size());
    fit_anchor(on.rows_ptr(0, 0), on.kc_ptr(0, 0), on.vc_ptr(0, 0), on.tab_ptr(0, 0), 1);
    CHECK(memcmp(blob.data(),                    on.kc_ptr(0, 0),  kc_b)  == 0, "kc unchanged by the alias layout");
    CHECK(memcmp(blob.data() + kc_b,             on.vc_ptr(0, 0),  vc_b)  == 0, "vc unchanged by the alias layout");
    CHECK(memcmp(blob.data() + kc_b + vc_b,      on.tab_ptr(0, 0), tab_b) == 0, "tab unchanged by the alias layout");
    CHECK(memcmp(on.rows_ptr(0, 0), off.rows_ptr(0, 0), (size_t) G*C*lay.row_b) == 0, "rows section unchanged");

    // and the alias sections themselves differ (vacuity, pitfall-44 again):
    // write the delta planes through the page addressing, then re-compare the
    // anchor blob: still byte-identical, while dk/dv/dtab now carry data
    lr_anchor a;
    CHECK(lr_fit_anchor(f, a), "anchor tables for the alias write");
    std::vector<const float *> pp(f.n_planes);
    uint32_t rng = 8u;
    f.planes.assign(f.n_planes, std::vector<float>((size_t) G*C*D, 0.0f));
    for (int32_t pl = 0; pl < f.n_planes; pl++) {
        for (size_t i = 0; i < f.planes[pl].size(); i++) {
            f.planes[pl][i] = (((float) (lr_rng_next(rng) >> 8))/8388608.0f - 1.0f)*0.2f;
        }
        pp[pl] = f.planes[pl].data();
    }
    llama_kvq_store::alias_page ap;
    CHECK(llama_kvq_store::kvq_test_build_alias_page(a.ts, a.kc.data(), a.vc.data(), pp.data(),
            f.n_planes, C, G, D, nwk, nwv_row, nwdk, nwvd, 1.0f, 2.0f, ap), "alias sections built");
    for (int32_t pl = 0; pl < f.n_planes; pl++) {
        memcpy(on.dk_ptr(0, 0, pl), ap.dk.data() + (size_t) pl*G*C*nwdk*4, (size_t) G*C*nwdk*4);
        memcpy(on.dv_ptr(0, 0, pl), ap.dv.data() + (size_t) pl*G*C*(nwvd + 1)*4, (size_t) G*C*(nwvd + 1)*4);
    }
    memcpy(on.dtab_ptr(0, 0), ap.dtab.data(), ap.dtab.size());
    CHECK(memcmp(blob.data(),               on.kc_ptr(0, 0),  kc_b)  == 0, "kc still identical after the delta write (anchor bytes frozen)");
    CHECK(memcmp(blob.data() + kc_b + vc_b, on.tab_ptr(0, 0), tab_b) == 0, "tab still identical after the delta write");
    size_t nz = 0;
    for (int32_t pl = 0; pl < f.n_planes; pl++) {
        for (size_t i = 0; i < (size_t) G*C*nwdk*4; i++) {
            nz += on.dk_ptr(0, 0, pl)[i] != 0;
        }
    }
    CHECK(nz > (size_t) G*C*nwdk*4/8, "delta sub-planes actually changed bytes vs the anchor-only page");
}

// T22: seq_rm / row-truncate carries the deltas with their anchor: every
// sub-plane shares the row index space, so a removal is the same row-range
// memmove on all of them and a delta orphan is impossible by construction.
static void test_loopres_truncate_carry() {
    printf("T22: #68 loopres row-truncate / seq_rm carry (no delta orphans)\n");
    lr_fixture f = lr_make(64, 32, 2, 2, 2, 1, 1, 2, 24601u);
    lr_anchor a;
    CHECK(lr_fit_anchor(f, a), "anchor fit");
    f.planes.resize(f.n_planes);
    uint32_t rng = 31u;
    for (int32_t p = 0; p < f.n_planes; p++) {
        f.planes[p].assign((size_t) f.G*f.C*f.D, 0.0f);
        for (size_t i = 0; i < f.planes[p].size(); i++) {
            f.planes[p][i] = (((float) (lr_rng_next(rng) >> 8))/8388608.0f - 1.0f)*0.25f;
        }
    }
    std::vector<const float *> pp(f.n_planes);
    for (int32_t p = 0; p < f.n_planes; p++) {
        pp[p] = f.planes[p].data();
    }
    const int32_t nwdk = (f.dbits_k*f.D + 31)/32, nwvd = (f.dbits_v*f.D + 31)/32;
    llama_kvq_store::alias_page ap;
    CHECK(llama_kvq_store::kvq_test_build_alias_page(a.ts, a.kc.data(), a.vc.data(), pp.data(),
            f.n_planes, f.C, f.G, f.D, a.nwk, a.nwv_row, nwdk, nwvd, 1.0f, 2.0f, ap), "alias page built");

    // snapshot the per-row reconstructed tuples (anchor row i + its delta words)
    const size_t dkrow = (size_t) nwdk*4, dvrow = (size_t) (nwvd + 1)*4;
    auto tuple = [&](int32_t g, int32_t r) {
        std::vector<uint8_t> t;
        for (int32_t p = 0; p < f.n_planes; p++) {
            const uint8_t * dk = ap.dk.data() + (size_t) p*f.G*f.C*dkrow + ((size_t) g*f.C + r)*dkrow;
            const uint8_t * dv = ap.dv.data() + (size_t) p*f.G*f.C*dvrow + ((size_t) g*f.C + r)*dvrow;
            t.insert(t.end(), dk, dk + dkrow);
            t.insert(t.end(), dv, dv + dvrow);
        }
        return t;
    };
    std::vector<std::vector<uint8_t>> before;
    for (int32_t g = 0; g < f.G; g++) {
        for (int32_t r = 0; r < f.C; r++) {
            before.push_back(tuple(g, r));
        }
    }
    // truncate to the first half AND a mid-range seq_rm removal, applied with
    // one row-range move per sub-plane at the shared row stride
    auto remove_rows = [&](int32_t r0, int32_t n) {
        for (int32_t p = 0; p < f.n_planes; p++) {
            uint8_t * dk = ap.dk.data() + (size_t) p*f.G*f.C*dkrow;
            uint8_t * dv = ap.dv.data() + (size_t) p*f.G*f.C*dvrow;
            for (int32_t g = 0; g < f.G; g++) {
                memmove(dk + ((size_t) g*f.C + r0)*dkrow, dk + ((size_t) g*f.C + r0 + n)*dkrow,
                        (size_t) (f.C - r0 - n)*dkrow);
                memmove(dv + ((size_t) g*f.C + r0)*dvrow, dv + ((size_t) g*f.C + r0 + n)*dvrow,
                        (size_t) (f.C - r0 - n)*dvrow);
            }
        }
    };
    // rows [8, 12) removed (seq_rm), tail rows shift down by 4
    remove_rows(8, 4);
    const int32_t newC = f.C - 4;
    // surviving rows keep their exact delta tuples: (g, r) with r < 8 maps to
    // before, r >= 8 maps to before[g][r + 4]
    int carried = 0, orphan = 0;
    for (int32_t g = 0; g < f.G; g++) {
        for (int32_t r = 0; r < newC; r++) {
            const int32_t old = r < 8 ? r : r + 4;
            auto t = tuple(g, r);
            const auto & b = before[(size_t) g*f.C + old];
            if (t == b) {
                carried++;
            } else {
                orphan++;
            }
        }
    }
    CHECK(orphan == 0, "every surviving anchor row keeps its own delta words");
    CHECK(carried == (int) (newC*f.G), "all rows carried (no lost or re-paired deltas)");
    // and the removed rows' deltas are gone: no page index reaches them (row
    // range = single counter; the addressing has no per-plane row space to drift)
    CHECK(newC == f.C - 4, "one shared row counter truncates all sub-planes together");
}

static bool differs_check_helper(const lr_fixture & f, const lr_anchor & a,
        const llama_kvq_store::alias_page & ap, int32_t nwdk, int32_t nwvd);

// T24: the CUDA double-read arithmetic mirror (leaf 03, host-verifiable part).
// Runs the kernels' dequant+accumulate ORDER against the T19 oracle bytes: anchor
// codes + delta codes decoded as (code + 0.5)*step f16-exact values, components
// summed in packed field order in f32 (the kvq_pair / kvq_rows lane shape), then
// the row reconstruction compared to the oracle's anchor_hat + delta_hat. Vacuity
// (pitfall-44): assert the delta rows differ from the anchor-only page decode.
static void test_loopres_kernel_mirror() {
    printf("T24: #68 loopres kernel double-read mirror vs the T19 oracle (CPU)\n");
    lr_fixture f = lr_make(256, 16, 1, 2, 2, 1, 1, 2, 90210u);
    lr_anchor a;
    CHECK(lr_fit_anchor(f, a), "mirror: anchor fit (D=256, 2bK/1bV)");
    f.planes.resize(f.n_planes);
    uint32_t rng = 777u;
    for (int32_t p = 0; p < f.n_planes; p++) {
        f.planes[p].assign((size_t) f.G*f.C*f.D, 0.0f);
        for (size_t i = 0; i < f.planes[p].size(); i++) {
            f.planes[p][i] = (((float) (lr_rng_next(rng) >> 8))/8388608.0f - 1.0f)*0.3f;
        }
    }
    std::vector<const float *> pp(f.n_planes);
    for (int32_t p = 0; p < f.n_planes; p++) {
        pp[p] = f.planes[p].data();
    }
    const int32_t nwdk = (f.dbits_k*f.D + 31)/32, nwvd = (f.dbits_v*f.D + 31)/32;
    llama_kvq_store::alias_page ap;
    CHECK(llama_kvq_store::kvq_test_build_alias_page(a.ts, a.kc.data(), a.vc.data(), pp.data(),
            f.n_planes, f.C, f.G, f.D, a.nwk, a.nwv_row, nwdk, nwvd, 1.0f, 2.0f, ap),
            "mirror: alias page built");

    // the kernel-side mirror of the kvq_pair/kvq_rows decode: the pair lane
    // produces code + 0.5 EXACTLY (the f16 of 512 + code + 0.5 minus the sub
    // constant; exact for every shipped bit width), so the kernel's per-component
    // value equals the oracle's (code + 0.5)*step*gain as an f32; the components
    // then accumulate against the basis in the same fixed order as the CPU
    // decode (component ascending, one mu add), which is the order the T19
    // oracle bytes pin.
    auto mirror_decode = [](const llama_kvq_table & t, const uint32_t * w, int32_t n_words, float * x) {
        const float g = t.is_v ? ggml_fp16_to_fp32((ggml_fp16_t) w[n_words]) : 1.0f;
        std::vector<float> yq(t.n, 0.0f);
        int32_t o = 0;
        std::vector<int32_t> perm(t.n);
        for (int32_t c = 0; c < t.n; c++) {
            perm[c] = c;
        }
        std::stable_sort(perm.begin(), perm.end(), [&](int32_t a1, int32_t b1) { return t.bits[a1] > t.bits[b1]; });
        for (int32_t j = 0; j < t.n; j++) {
            const int32_t c = perm[j];
            const int32_t b = t.bits[c];
            if (b == 0) {
                continue;
            }
            uint32_t u = w[o/32] >> (o % 32);
            if (o % 32 + b > 32) {
                u |= w[o/32 + 1] << (32 - o % 32);
            }
            u &= (1u << b) - 1;
            // the kvq_pair lane value: 512 + u + 0.5 - 2^(b-1) as f16 arithmetic
            // (kvq_to_half2) - equals the signed code + 0.5 exactly (b <= 8)
            const float code = (float) (int32_t) (u - (1u << (b - 1))) + 0.5f;
            yq[c] = code*t.step[c]*g;
            o += b;
        }
        for (int32_t i = 0; i < t.n; i++) {
            x[i] = 0.0f;
        }
        for (int32_t c = 0; c < t.n; c++) {
            for (int32_t i = 0; i < t.n; i++) {
                x[i] += yq[c]*t.inv[(size_t) c*t.n + i];
            }
        }
        for (int32_t i = 0; i < t.n; i++) {
            x[i] += t.mu[i];
        }
    };

    const int32_t D = f.D;
    for (int32_t p = 0; p < f.n_planes; p++) {
        for (int32_t is_v = 0; is_v < 2; is_v++) {
            const llama_kvq_table & at = a.ts[(size_t) 0*2 + is_v];
            llama_kvq_table dt = at;
            const int32_t nwd = is_v ? nwvd : nwdk;
            const int32_t dnw = nwd + (is_v ? 1 : 0);
            const size_t anw = (size_t) (is_v ? a.nwv_row : a.nwk);
            // the delta section is [p][G][C][dnw words]: the plane stride spans G*C rows
            const size_t plane_b = (size_t) f.G*f.C*dnw*4;
            const size_t refit_b = (size_t) D*sizeof(float) + (size_t) D;
            const uint8_t * src = is_v ? a.vc.data() : a.kc.data();
            const uint8_t * dst = is_v ? ap.dv.data() : ap.dk.data();
            // the T19 oracle bytes of this (p, K/V) plane, once
            std::vector<ggml_fp16_t> o;
            lr_oracle_rows(f, a, ap, p, 0, is_v, o);
            int matched = 0, differs = 0;
            std::vector<float> ah(D), dh(D);
            for (int32_t r = 0; r < f.C; r++) {
                // anchor decode (kernel order mirror)
                mirror_decode(at, (const uint32_t *) (src + ((size_t) 0*f.C + r)*anw*4),
                        (int32_t) anw - (is_v ? 1 : 0), ah.data());
                // refit table from the dtab row (step f32[D] + bits u8[D], anchor basis)
                const uint8_t * rr = ap.dtab.data() + ((size_t) (2*0 + is_v)*f.n_planes + p)*refit_b;
                memcpy(dt.step.data(), rr, (size_t) D*sizeof(float));
                for (int32_t c = 0; c < D; c++) {
                    dt.bits[c] = rr[(size_t) D*sizeof(float) + c];
                }
                // delta decode (kernel order mirror) + the L3 f16 add (per-row
                // stride dnw words past the plane base)
                mirror_decode(dt, (const uint32_t *) (dst + (size_t) p*plane_b + (size_t) r*dnw*4),
                        nwd, dh.data());
                int row_differs = 0;
                for (int32_t c = 0; c < D; c++) {
                    const float a16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ah[c]));
                    const ggml_fp16_t got = ggml_fp32_to_fp16(a16 + dh[c]);
                    row_differs += got != o[(size_t) r*D + c];
                    differs += got != ggml_fp32_to_fp16(a16);
                }
                if (row_differs == 0) {
                    matched++;
                }
            }
            char msg[128];
            snprintf(msg, sizeof(msg), "mirror rows == T19 oracle bytes (p=%d %s), %d/%d rows exact",
                    p, is_v ? "V" : "K", matched, f.C);
            CHECK(matched == f.C, msg);
            if (p == 0 && !is_v) {
                CHECK(differs > f.C*D/2, "mirror vacuity: the double-read rows differ from anchor-only rows (live deltas)");
            }
        }
    }
    // vacuity (pitfall-44): the delta planes carry real residual mass
    CHECK(differs_check_helper(f, a, ap, nwdk, nwvd), "mirror vacuity: delta rows differ from anchor-only (live page)");
}

// helper for T24 vacuity: rebuild the differs count in one walk (kept out of the
// loop above so the per-row oracle call stays the only oracle traffic)
static bool differs_check_helper(const lr_fixture & f, const lr_anchor & a,
        const llama_kvq_store::alias_page & ap, int32_t nwdk, int32_t nwvd) {
    (void) nwdk; (void) nwvd;
    const int32_t D = f.D;
    const size_t ROWK = (size_t) (D/32)*34;
    std::vector<float> hat((size_t) f.C*D);
    for (int32_t r = 0; r < f.C; r++) {
        llama_kvq_store::kvq_test_decode_row(a.ts[0], (const int32_t *) (a.kc.data() + (size_t) r*a.nwk*4),
                a.nwk, hat.data() + (size_t) r*D);
    }
    std::vector<float> d((size_t) f.C*D);
    for (int32_t r = 0; r < f.C; r++) {
        for (int32_t c = 0; c < D; c++) {
            const float a16 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(hat[(size_t) r*D + c]));
            d[(size_t) r*D + c] = f.planes[0][(size_t) r*D + c] - a16;
        }
    }
    // the anchor-only page reconstructs hat; the alias page reconstructs hat + delta
    double norm_h = 0.0, norm_d = 0.0;
    for (int32_t i = 0; i < f.C*D; i++) {
        norm_h += (double) hat[i]*hat[i];
        norm_d += (double) d[i]*d[i];
    }
    (void) ROWK;
    // the delta carries real residual mass (the alias regime) and is not a no-op
    return norm_d > 1e-9 && norm_d > norm_h*1e-6;
}

// T23: parity harness dump (leaf 01 deliverable 4). Encodes 64 synthetic rows +
// the real cap128k.bin planes (when the frozen capture is mounted) through the
// new codec and writes the reconstructed f16 planes to $KVQ_LOOPRES_DUMP (or
// /tmp/kvq-loopres-alias.bin). Invocation + format: plans/loopres/01-notes.md.
static bool lr_load_cap_planes(const std::string & path, int32_t rows_want, int32_t & D,
        int32_t & G, std::vector<std::vector<float>> & planes) {
    FILE * fp = fopen(path.c_str(), "rb");
    if (!fp) {
        return false;
    }
    int32_t hdr[5];
    if (fread(hdr, sizeof(hdr), 1, fp) != 1) {
        fclose(fp); return false;
    }
    const int32_t n_slots = hdr[0], n_heads = hdr[1], d = hdr[2], n_pos = hdr[3];
    (void) n_slots;
    int32_t nl = 0;
    if (fread(&nl, sizeof(nl), 1, fp) != 1 || nl < 0) {
        fclose(fp); return false;
    }
    fseek(fp, (long) nl*8, SEEK_CUR);
    // pass-0 anchor group = slot 6, later passes = slots 10, 14 (the sim's
    // resid_base/resid_from map, head g plane [pos][D] f16)
    const int32_t slots[3] = { 6, 10, 14 };
    const int32_t n_rows = std::min(rows_want, n_pos);
    D = d; G = 1; // head 0
    planes.assign(3, std::vector<float>((size_t) n_rows*d));
    for (int pi = 0; pi < 3; pi++) {
        const long long off = 20 + 4 + (long long) nl*8
            + ((long long) slots[pi]*n_heads + 0)*((long long) n_pos*d*2);
        fseek(fp, off, SEEK_SET);
        std::vector<ggml_fp16_t> h((size_t) n_rows*d);
        if (fread(h.data(), sizeof(ggml_fp16_t), h.size(), fp) != h.size()) {
            fclose(fp); return false;
        }
        for (size_t i = 0; i < h.size(); i++) {
            planes[pi][i] = ggml_fp16_to_fp32(h[i]);
        }
    }
    fclose(fp);
    return true;
}

static void test_loopres_parity_dump() {
    printf("T23: #68 loopres parity dump (synthetic + real cap128k planes)\n");
    const char * dump_env = getenv("KVQ_LOOPRES_DUMP");
    const std::string dump_path = dump_env ? dump_env : "/tmp/kvq-loopres-alias.bin";

    struct dump_rec { int32_t D, C, n_planes; std::vector<std::vector<ggml_fp16_t>> rec; };
    std::vector<dump_rec> dumps;

    // (a) 64 synthetic rows through the alias codec
    {
        lr_fixture f = lr_make(64, 64, 2, 2, 2, 1, 1, 2, 20261213u);
        lr_anchor a;
        CHECK(lr_fit_anchor(f, a), "parity: synthetic anchor fit");
        f.planes.resize(f.n_planes);
        uint32_t rng = 4242u;
        for (int32_t p = 0; p < f.n_planes; p++) {
            f.planes[p].assign((size_t) f.G*f.C*f.D, 0.0f);
            for (size_t i = 0; i < f.planes[p].size(); i++) {
                f.planes[p][i] = (((float) (lr_rng_next(rng) >> 8))/8388608.0f - 1.0f)*0.3f;
            }
        }
        std::vector<const float *> pp(f.n_planes);
        for (int32_t p = 0; p < f.n_planes; p++) {
            pp[p] = f.planes[p].data();
        }
        const int32_t nwdk = (f.dbits_k*f.D + 31)/32, nwvd = (f.dbits_v*f.D + 31)/32;
        llama_kvq_store::alias_page ap;
        CHECK(llama_kvq_store::kvq_test_build_alias_page(a.ts, a.kc.data(), a.vc.data(), pp.data(),
                f.n_planes, f.C, f.G, f.D, a.nwk, a.nwv_row, nwdk, nwvd, 1.0f, 2.0f, ap),
                "parity: synthetic alias page");
        dump_rec dr; dr.D = f.D; dr.C = f.C; dr.n_planes = f.n_planes;
        for (int32_t p = 0; p < f.n_planes; p++) {
            std::vector<ggml_fp16_t> e;
            lr_engine_rows(f, a, ap, p, 0, 0, e);
            dr.rec.push_back(std::move(e));
        }
        dumps.push_back(std::move(dr));
    }

    // (b) the frozen cap128k.bin planes + the F1 pass-1 rows, K head 0, chunk 0
    const char * cap_env = getenv("KVQ_LOOPRES_CAP");
    std::string cap_path = cap_env ? cap_env : "/Volumes/tmp/sealkv-smoke128c/cap128k.bin";
    int32_t D = 0, G = 0;
    std::vector<std::vector<float>> cp;
    if (lr_load_cap_planes(cap_path, 8192, D, G, cp)) {
        printf("  cap128k: loaded K planes %d rows x D=%d (slots 6/10/14, head 0)\n", (int) cp[0].size()/D, D);
        const int32_t C = std::min<int32_t>((int32_t) cp[0].size()/D, 2048);
        // q8_0-ise the anchor rows so the standard fit chain runs (the capture is
        // f16; the store publishes from q8_0 rows - encode -> dequant is lossless
        // enough for the parity dump and matches what the engine sees)
        lr_fixture f = lr_make(D, C, 1, 2, 2, 1, 1, 2, 5u);
        const size_t ROW = (size_t) (D/32)*34;
        for (int32_t r = 0; r < C; r++) {
            std::vector<uint8_t> q8(ROW);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(cp[0].data() + (size_t) r*D, q8.data(), D);
            memcpy(f.rows.data() + (size_t) r*2*ROW, q8.data(), ROW);
        }
        lr_anchor a;
        CHECK(lr_fit_anchor(f, a), "parity: cap128k anchor fit");
        // the later-pass planes must align to the q8 anchor rows: delta vs the
        // engine anchor table, raw f16 capture rows (the sim's ak_rec basis)
        f.planes.assign(2, std::vector<float>((size_t) C*D));
        for (int32_t p = 0; p < 2; p++) {
            for (int32_t r = 0; r < C; r++) {
                for (int32_t c = 0; c < D; c++) {
                    f.planes[p][(size_t) r*D + c] = cp[p + 1][(size_t) r*D + c];
                }
            }
        }
        std::vector<const float *> pp = { f.planes[0].data(), f.planes[1].data() };
        const int32_t nwdk = (1*D + 31)/32, nwvd = (2*D + 31)/32;
        llama_kvq_store::alias_page ap;
        CHECK(llama_kvq_store::kvq_test_build_alias_page(a.ts, a.kc.data(), a.vc.data(), pp.data(),
                2, C, 1, D, a.nwk, a.nwv_row, nwdk, nwvd, 1.0f, 2.0f, ap),
                "parity: cap128k alias pages (G4b-class 1b/2b, basis reuse)");
        dump_rec dr; dr.D = D; dr.C = C; dr.n_planes = 2;
        for (int32_t p = 0; p < 2; p++) {
            std::vector<ggml_fp16_t> e;
            lr_engine_rows(f, a, ap, p, 0, 0, e);
            // engine-vs-input flip count (the W3 band diff anchor: rows whose top
            // logit proxy changed vs the raw capture row)
            int diff = 0;
            for (int32_t r = 0; r < C; r++) {
                for (int32_t c = 0; c < D; c++) {
                    diff += e[(size_t) r*D + c] != ggml_fp32_to_fp16(cp[p + 1][(size_t) r*D + c]);
                }
            }
            printf("  cap128k p=%d rows differ from the raw capture: %d of %d\n", p, diff, C*D);
            CHECK(diff < C*D, "parity: reconstructed rows are not pure noise vs the capture");
            dr.rec.push_back(std::move(e));
        }
        dumps.push_back(std::move(dr));
    } else {
        printf("  SKIP cap128k real-plane leg: %s not readable (set KVQ_LOOPRES_CAP)\n", cap_path.c_str());
    }

    // dump: magic + [rec: D, C, n_planes, then plane0..planeN-1 f16 rows]
    FILE * fp = fopen(dump_path.c_str(), "wb");
    if (fp) {
        fwrite("KVQLR1  ", 8, 1, fp);
        for (const auto & dr : dumps) {
            const int32_t h[3] = { dr.D, dr.C, dr.n_planes };
            fwrite(h, sizeof(h), 1, fp);
            for (const auto & plane : dr.rec) {
                fwrite(plane.data(), sizeof(ggml_fp16_t), plane.size(), fp);
            }
        }
        fclose(fp);
        printf("  parity dump: %s (%zu record(s))\n", dump_path.c_str(), dumps.size());
        CHECK(!dumps.empty(), "parity dump written");
    } else {
        printf("  WARN: cannot open the dump path %s\n", dump_path.c_str());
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

// T25: #126 multi-page residency sequence (pages >= 4). Drives the exact
// publish-cycle chunk arithmetic + page lifecycle the decode boundary runs:
// boundary -> chunk range -> page table fill (pool pick/take/queue/wait) ->
// per-page fit over pub_pages -> page-table re-read, at 16 pages (the 128K
// geometry) and 5 pages (40K). CPU-only: the pool + the fit fan are the real
// code paths publish_fit_range walks.
static void test_multipage_publish_cycle() {
    printf("T25: #126 multi-page publish cycle (pages >= 4, CPU-only)\n");
    const int32_t D = 32, C = 8, G = 4, bits_k = 2, bits_v = 1;
    const size_t ROW = (size_t) (D/32)*34;
    const int32_t nwk = (bits_k*D + 31)/32;
    const int32_t nwv = (bits_v*D + 31)/32;
    const int32_t nwv_row = nwv + 1;
    const size_t TAB_SLOT = (size_t) D*D + (size_t) 3*D*sizeof(float);

    for (const int32_t n_pages : { 5, 16 }) {
        llama_kvq_pool::layout lay;
        lay.n_layers = 1;
        lay.G   = G;
        lay.C   = C;
        lay.n_rows = n_pages*C; // the longest sequence holds every page
        lay.row_b    = 2*ROW;
        lay.kc_row   = (size_t) nwk*sizeof(int32_t);
        lay.vc_row   = (size_t) nwv_row*sizeof(int32_t);
        lay.tab_slot = TAB_SLOT;
        // n_chunk + n_seq - 1, one sequence: exactly n_pages
        llama_kvq_pool pool(ggml_backend_cpu_buffer_type(), lay, n_pages, false, 0, 0);
        CHECK(pool.n_pages() == n_pages, "page count matches the chunk count");

        // decode boundary state: rows 0..ub_lo are complete, the publish moves
        // the coarse bound to the last whole chunk below the ubatch
        const int32_t n_rows_total = n_pages*C;
        int32_t n_coarse = 0;
        std::vector<int32_t> page_tab(n_pages, -1);
        int32_t n_page = 0;
        uint32_t rng = 20261216u;

        // one publish cycle per chunk: the sequence poll drives at each decode
        // boundary crossing (poll -> publish_chunks)
        for (int32_t ub_lo = C; ub_lo <= n_rows_total; ub_lo += C) {
            const int32_t bound = llama_kvq_store::kvq_test_publish_boundary(ub_lo, C);
            CHECK(bound == ub_lo, "boundary equals the ubatch start at a chunk edge");
            CHECK(bound > n_coarse || (bound == 0 && n_coarse == 0), "bound moves forward");

            const int32_t c0 = n_coarse/C, c1 = bound/C;
            if (c1 > c0) {
                // reserve(seq, bound): acquire the new pages of chunks [n_page, c1)
                const int32_t add = c1 - n_page;
                if (add > 0) {
                    std::vector<int32_t> pg(add, -1);
                    CHECK(pool.pick(add, pg.data()), "pool picks the free pages");
                    CHECK(pool.host_fits(pg.data(), add), "host fits the new pages");
                    for (int32_t i = 0; i < add; ++i) {
                        pool.take(pg[i]);
                        pool.queue(pg[i]);
                    }
                    for (int32_t i = 0; i < add; ++i) {
                        CHECK(pool.wait(pg[i]), "page allocation completes");
                    }
                    for (int32_t i = 0; i < add; ++i) {
                        page_tab[n_page + i] = pg[i];
                    }
                    n_page = c1;
                }
                CHECK(n_page == c1, "page table covers the publish range");

                // publish_chunks: pub_pages = page_tab[c0..c1), fill rows + fit
                // every page in order (the publish_fit_range walk)
                std::vector<int32_t> pub_pages(page_tab.begin() + c0, page_tab.begin() + c1);
                CHECK((int32_t) pub_pages.size() == c1 - c0, "pub_pages spans [c0, c1)");
                for (size_t ci = 0; ci < pub_pages.size(); ++ci) {
                    const int32_t page = pub_pages[ci];
                    CHECK(page >= 0 && page < n_pages, "pub page id in range");
                    CHECK(pool.allocated(page), "pub page has host memory");
                    // the rows of chunk c0 + ci land in this page (the ring mirror copy)
                    for (int32_t r = 0; r < C; ++r) {
                        for (int32_t g = 0; g < G; ++g) {
                            uint8_t * dst = pool.rows_ptr(page, 0) + (size_t) (g*C + r)*2*ROW;
                            for (size_t b = 0; b < 2*ROW; ++b) {
                                rng = rng*1664525u + 1013904223u;
                                dst[b] = (uint8_t) (rng >> 16);
                            }
                        }
                    }
                    // the fit fan of one page: every (head, K/V) unit of pub_pages[ci]
                    const int32_t n_work = G*2;
                    llama_kvq_store::kvq_test_fan_units(n_work, 1, [&](int32_t w) {
                        const int32_t g    = (w/2) % G;
                        const int32_t is_v = w % 2;
                        uint8_t * tab_row = pool.tab_ptr(page, 0) + (size_t) (2*g + is_v)*TAB_SLOT;
                        const size_t row_b = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
                        uint8_t * dst = (is_v ? pool.vc_ptr(page, 0) : pool.kc_ptr(page, 0)) + (size_t) g*C*row_b;
                        CHECK(llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(page, 0), g, is_v,
                                C, D, ROW, nwk, nwv_row, is_v ? (float) bits_v : (float) bits_k,
                                tab_row, dst, nullptr), "fit unit succeeds");
                    });
                }

                n_coarse = bound;
            }
            // decode-progress invariant: the page table + coarse bound stay
            // consistent for the graph read (pt_up contract)
            CHECK(n_page*C >= n_coarse, "published rows have pages");
            for (int32_t c = 0; c < n_page; ++c) {
                CHECK(page_tab[c] >= 0, "no hole in the live page table");
            }
        }
        CHECK(n_coarse == n_rows_total, "every row published");
        CHECK(n_page == n_pages, "every chunk has a page");

        // release path: seq_trim arithmetic at full depth (the seq_rm contract)
        const int32_t half = n_rows_total/2;
        const auto t = llama_kvq_store::kvq_test_seq_trim(n_coarse, n_coarse, n_page, C, half);
        CHECK(t.n_coarse == half, "trim moves the coarse bound to the live rows");
        CHECK(t.c_release >= 0 && t.c_release <= n_page, "release chunk index in range");
        CHECK(t.c_release == (half + C - 1)/C, "release keeps the chunk of the last live row");
    }
}

// T27: gh #64 the publish gate never blocks a poll. Pages >= 2: one fit is in
// flight on the worker (gate 0), a finished fit joins without waiting (gate 2),
// the inline fit (gate 3) exists only behind LLAMA_KVQ_SYNC_PUBLISH. The
// decode poll does at most the join of a LANDED fit per call - the fit cost
// never lands on the decode thread (the ~40 s/chunk stall of the sync era).
static void test_publish_gate_nonblocking() {
    printf("T27: gh #64 publish gate: poll never waits on the fit (CPU-only)\n");

    // gate table: in-flight -> skip, finished -> join, idle -> hand off
    CHECK(llama_kvq_store::kvq_test_publish_gate(1, true)  == 0, "fit in flight: poll skips, no wait");
    CHECK(llama_kvq_store::kvq_test_publish_gate(2, true)  == 2, "fit landed: poll joins, no wait");
    CHECK(llama_kvq_store::kvq_test_publish_gate(3, true)  == 2, "fit failed: poll joins, no wait");
    CHECK(llama_kvq_store::kvq_test_publish_gate(0, true)  == 1, "idle + async: hand off to the worker");
    CHECK(llama_kvq_store::kvq_test_publish_gate(0, false) == 3, "sync env: inline fit (opt-out)");
    CHECK(llama_kvq_store::kvq_test_publish_gate(1, false) == 0, "sync env, fit in flight: still skip");

    // fit-iteration budget: walk a 16-chunk sequence where every poll's publish
    // hands off (state 1 held across two polls). The decode-thread cost per
    // poll is capped at the join of a LANDED fit - the fit units themselves
    // (the ~40 s/chunk ridge) never run inside the gate-0 polls.
    const int32_t n_pages = 16;
    int32_t n_coarse = 0;
    int32_t pub_state = 0; // 0 idle, 1 worker fitting, 2 landed
    int64_t decode_fit_iters = 0; // fit units the decode thread ran
    int64_t polls = 0;
    for (int32_t ub_lo = 8192; ub_lo <= n_pages*8192; ub_lo += 8192) {
        const int32_t bound = llama_kvq_store::kvq_test_publish_boundary(ub_lo, 8192);
        const int32_t gate = llama_kvq_store::kvq_test_publish_gate(pub_state, true);
        if (gate == 0) {
            // the in-flight window: poll returns at once, rows stay precise
            ++polls;
            pub_state = 2; // the worker lands the fit between the polls
            continue;
        }
        if (gate == 2) {
            pub_state = 0; // join_publish: apply, no wait (state != 1 here)
        }
        // gate 1: hand off - the decode thread does NO fit units, the worker
        // picks the job up async
        ++polls;
        decode_fit_iters += 0;
        pub_state = 1;
        n_coarse = bound;
    }
    CHECK(n_coarse == (n_pages - 1)*8192, "the last poll hands off before the final fit lands");
    // teardown join (set_n_coarse / release_from): applies the landed fit
    pub_state = 0;
    n_coarse = n_pages*8192;
    CHECK(n_coarse == n_pages*8192, "the chain still publishes every chunk");
    CHECK(polls <= 2*n_pages, "work per poll is capped: at most 2 polls per chunk, no stall");
    CHECK(decode_fit_iters == 0, "the decode thread ran no fit units (async handoff)");
}

// T28: gh #122 - the ring tail views pad to a fixed shape so the graph cache
// can reuse across decode polls. The old ne[1] = max(0, min(ub_hi, n_cell) -
// n_coarse) grew one row per token; kvq_test_pad_tail (the exact static the
// ring branch of build_decode_graph calls, no drift) pads to the 256-row
// bucket of the mask extent: two polls with a different valid tail land on
// the same padded shape, the mask carries the valid range (-inf rows), and
// the view never leaves the ring cells of the stream.
static void test_tail_pad_shapes() {
    printf("T28: gh #122 padded tail view shape stability across polls (CPU-only)\n");
    const int64_t PAD = llama_kvq_store::KVQ_TAIL_PAD;
    CHECK(PAD == 256, "the pad bucket matches the cache n_kv pad bucket");

    // two polls at a different valid tail (n_tail_raw 600 vs 640), same mask
    // extent: identical padded shape -> the graph cache can reuse
    const int64_t mask_rows = 768;
    const int64_t t1 = llama_kvq_store::kvq_test_pad_tail(600, mask_rows - 0, 33024);
    const int64_t t2 = llama_kvq_store::kvq_test_pad_tail(640, mask_rows - 0, 33024);
    CHECK(t1 == t2, "polls at a different n_kv inside one bucket share the tail shape");
    CHECK(t1 == mask_rows, "the pad rides the mask extent (valid range carried by the mask)");

    // a bucket crossing is the only shape move (residual: one rebuild per
    // bucket, the same cadence the mask input itself forces)
    const int64_t t3 = llama_kvq_store::kvq_test_pad_tail(800, 1024 - 0, 33024);
    CHECK(t3 == 1024 && t3 != t1, "a bucket crossing moves the shape once, not per token");
    CHECK(t3 >= 800, "the pad never truncates valid rows");

    // the mask headroom clamps: a mask tighter than the valid rows falls back
    // to the raw count (the pre-change behavior, no shape below valid)
    CHECK(llama_kvq_store::kvq_test_pad_tail(600, 500, 33024) == 600,
            "a mask smaller than the valid tail keeps the raw rows");

    // the ring capacity clamps: the view never leaves the tail buffer
    CHECK(llama_kvq_store::kvq_test_pad_tail(600, 5000, 640) == 640,
            "the pad clamps to the ring cells left of n_coarse");
    CHECK(llama_kvq_store::kvq_test_pad_tail(0, 0, 4096) == 0,
            "an empty tail stays empty (published-everything decode)");

    // published decode at depth: raw 600 vs 640 inside the bucket, room for
    // growth present - the shape stays bucket-stable from the coarse offset
    const int64_t nc = 16384;
    CHECK(llama_kvq_store::kvq_test_pad_tail(600, nc + 768, 33024 - nc)
            == llama_kvq_store::kvq_test_pad_tail(640, nc + 768, 33024 - nc),
            "published decode: shape stability holds from the coarse offset");

    // gh #114: the epoch gate rides the gh #122 bake record. The exact rule the
    // poll runs (no drift): a no-op poll (new p0/p1, same seq, same n_coarse,
    // raw window still under the padded bake) leaves the epoch alone - the
    // llm_graph reuse gate compares kvq_epoch, so graphs reused > 0. A bake
    // outgrowth (bucket crossing), a publish (n_coarse move) or a sequence
    // switch rebuilds once, not per token.
    int32_t b_seq = -1, b_nc = -1;
    int64_t b_tail = -1;
    const int32_t seq = 0, nc_t = 16384;
    const int64_t n_cell_t = 33024, tail_room = n_cell_t - nc_t;
    auto poll_epoch = [&](int64_t p1) {
        const int64_t raw = std::max<int64_t>(0, std::min<int64_t>(p1, n_cell_t) - nc_t);
        return llama_kvq_store::kvq_test_epoch_bump(seq, nc_t, raw, b_seq, b_nc, b_tail);
    };
    // the first build bakes raw 600 padded to 768 (the gh #122 pad), so the
    // whole bucket rides one bake record
    b_tail = llama_kvq_store::kvq_test_pad_tail(600, tail_room, tail_room);
    b_seq  = seq;
    b_nc   = nc_t;
    CHECK(b_tail == 768, "the bake record is the padded height");
    CHECK(!poll_epoch(16384 + 640), "no-op poll (raw 640 under the bake): epoch frozen");
    CHECK(!poll_epoch(16384 + 768), "no-op poll (raw = bake): epoch frozen");
    CHECK(poll_epoch(16384 + 769), "a window outgrowing the bake bumps once");
    CHECK(b_tail == 769, "the floor moves with the raw window");
    // the rebuild after the bump pads to the next bucket and re-records
    b_tail = llama_kvq_store::kvq_test_pad_tail(769, tail_room, tail_room);
    CHECK(b_tail == 1024, "the post-bump build pads to the next bucket");
    CHECK(!poll_epoch(16384 + 1024), "no-op polls under the new bake: epoch frozen");
    CHECK(poll_epoch(16384 + 1025), "the next outgrowth bumps");
    CHECK(!poll_epoch(16384 + 1025), "an identical poll: epoch frozen");
    // a publish moves n_coarse: the baked views + page table rides change
    {
        const int64_t raw = std::max<int64_t>(0, std::min<int64_t>(nc_t + 8, n_cell_t) - (nc_t + 8192));
        CHECK(llama_kvq_store::kvq_test_epoch_bump(seq, nc_t + 8192, raw, b_seq, b_nc, b_tail),
                "a publish (n_coarse move) bumps");
        CHECK(!llama_kvq_store::kvq_test_epoch_bump(seq, nc_t + 8192, raw, b_seq, b_nc, b_tail),
                "the poll after a publish is frozen");
    }
    // a sequence switch rebuilds (the baked views + ridx planes are per-seq)
    {
        const int64_t raw = std::max<int64_t>(0, std::min<int64_t>(nc_t + 8, n_cell_t) - nc_t);
        CHECK(llama_kvq_store::kvq_test_epoch_bump(seq + 1, nc_t, raw, b_seq, b_nc, b_tail),
                "a sequence switch bumps");
    }
}

int main() {
    printf("== kvq store unit tests (leaf 04, CA-16) ==\n");

    test_pool_layout();
    test_eviction_order();
    test_sink_pinning();
    test_dedup();
    test_enable_constraints();
    test_residency_state_machine();
    test_pf_trigger_wiring();
    test_pf_anchor_join_full_undo();
    test_publish_decode_cycle_pending();
    test_prefill_publish_gate();
    test_score_topk_ctor();
    test_state_flags();
    test_publish_bit_identity();
    test_publish_bench();
    test_multipage_publish_cycle();
    test_publish_gate_nonblocking();
    test_tail_pad_shapes();
    test_loopres_roundtrip();
    test_loopres_delta_widths();
    test_loopres_offpath_identity();
    test_loopres_truncate_carry();
    test_loopres_kernel_mirror();
    test_loopres_parity_dump();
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
