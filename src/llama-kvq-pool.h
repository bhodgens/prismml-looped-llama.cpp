#pragma once

// kvq (plans/kvq C2, leaf 04): pool of chunk pages of the host side of the
// two-tier store.
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
// Ported from the vendor snapshot (llama-kvq-pool.h), trimmed to the surface
// the leaf-04 store consumes: pages, holders, want/drop flags, trim, keep
// bytes, background allocation thread. Pinned-memory frees synchronize the
// device, so every free runs on the pool thread and the caller synchronizes
// before trim() (CA-16 threading discipline).
//
// a page is the C rows of one chunk of every attention layer and kv head in one
// host buffer, per layer:
//   rows:  q8_0 rows [G][rows][K row, V row]
//   kc:    host codes of K [G][rows][kc_row bytes]
//   vc:    of V [G][rows][vc_row bytes]
//   tab:   the tables of the chunk [2*G][tab_slot bytes]
// loopres (#68 phase 4): n_delta > 0 appends the later-pass delta sub-planes to
// the SAME pinned block, after the anchor sections (L2 co-residency), per layer:
//   dk[p]: delta K codes [G][rows][dk_row] for plane p = 0..n_delta-1
//   dv[p]: delta V codes [G][rows][dv_row]
//   dtab:  refit rows [2*G][n_delta][refit_slot] (the basis + mu ride the anchor
//          tab; a refit row is the bits byte + f32 step per component - the
//          anchor-BASIS reuse charge, not a full table block)
// The anchor sections keep their exact offsets: n_delta = 0 is byte-identical to
// the pre-loopres layout, so every anchor-side reader is untouched.
// every page has C rows (the last page of n_rows is not shortened).

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

class llama_kvq_pool {
public:
    struct layout {
        int32_t n_layers = 0;
        int32_t G        = 0; // kv heads
        int32_t C        = 0; // rows of a chunk
        int32_t n_rows   = 0; // rows of the longest sequence, it needs ceil(n_rows/C) pages
        size_t  row_b    = 0; // bytes of the K and V row of a position
        size_t  kc_row   = 0;
        size_t  vc_row   = 0;
        size_t  tab_slot = 0;
        // loopres delta planes (0 = the pre-loopres anchor-only layout)
        int32_t n_delta    = 0; // later-pass delta planes per chunk page
        size_t  dk_row     = 0; // bytes of one delta K code row
        size_t  dv_row     = 0; // bytes of one delta V code row
        size_t  refit_slot = 0; // bytes of one delta refit row (bits byte + f32 step per component)
    };

    // prealloc: allocates every page here; false (one log line) if one fails
    llama_kvq_pool(ggml_backend_buffer_type_t buft_host, const layout & lay, int32_t n_pages,
            bool prealloc, size_t max_bytes, size_t keep_bytes = 0);
    ~llama_kvq_pool();

    int32_t n_pages() const { return (int32_t) bufs.size(); }

    // rows of a page (C)
    int32_t rows(int32_t page) const { return nrow[page]; }

    // holders
    int32_t holders(int32_t page) const { return hold[page]; }
    int32_t n_free() const;

    // the n free pages with the lowest ids into out, false if there are fewer
    bool    pick(int32_t n, int32_t * out) const;

    // the host memory the n pages need; false if it would pass max_bytes
    bool    host_fits(const int32_t * pg, int32_t n) const;

    // a holder takes the page / gives it back (at 0 the caller made sure no copy
    // is in flight; call trim() after the gives)
    void    take(int32_t page);
    void    give(int32_t page);
    // frees (on the pool thread) the host memory of the free pages beyond
    // keep_bytes, highest page ids first; returns how many pages go back
    int32_t trim();
    // waits until the pending frees are done
    void    wait_frees();

    // the host memory of the page: queues the allocation, if it has none
    void    queue(int32_t page);
    // waits for the allocation (counted when it blocks), false if it failed
    bool    wait(int32_t page);
    // queues the free page with the lowest id if it has no host memory
    void    queue_ahead();

    // bytes of a page, and of its rows and of its codes and tables
    size_t bytes(int32_t page) const;
    size_t bytes_rows(int32_t page) const;
    size_t bytes_codes(int32_t page) const;

    // pages whose host memory is allocated, its bytes
    int32_t n_alloc() const;
    size_t  host_bytes() const;
    size_t  max_host_bytes() const { return max_b; }
    size_t  keep_host_bytes() const { return keep_b; }

    // raw page state for tests/diagnostics (ST_*); acquire load
    int     page_state(int32_t page) const { return st[page].load(std::memory_order_acquire); }

    // allocations, and the waits that blocked
    struct stats {
        int32_t n_alloc = 0;  // allocations done
        double  t_alloc = 0.0;
        int32_t n_wait  = 0;  // wait() calls that blocked
        double  t_wait  = 0.0;
        int32_t n_free  = 0;  // host buffers freed
        double  t_free  = 0.0;
    };
    stats get_stats() const;

    // the buffer of an allocated page, for the memory report
    const ggml_backend_buffer_ptr & buffer(int32_t page) const { return bufs[page]; }
    bool allocated(int32_t page) const { return st[page].load(std::memory_order_acquire) == ST_READY; }

    // sections of layer li of an allocated page
    uint8_t * rows_ptr(int32_t page, int32_t li) const { return sec(page, li, 0); } // [G][rows(page)][2*ROW]
    uint8_t * kc_ptr  (int32_t page, int32_t li) const { return sec(page, li, 1); } // [G][rows(page)][kc_row]
    uint8_t * vc_ptr  (int32_t page, int32_t li) const { return sec(page, li, 2); } // [G][rows(page)][vc_row]
    uint8_t * tab_ptr (int32_t page, int32_t li) const { return sec(page, li, 3); } // [2*G][tab_slot]
    // loopres delta sections (undefined when the layout has n_delta = 0)
    uint8_t * dk_ptr  (int32_t page, int32_t li, int32_t p) const { return sec(page, li, 4) + (size_t) p*lay.G*lay.C*lay.dk_row; } // [G][rows][dk_row]
    uint8_t * dv_ptr  (int32_t page, int32_t li, int32_t p) const { return sec(page, li, 5) + (size_t) p*lay.G*lay.C*lay.dv_row; } // [G][rows][dv_row]
    uint8_t * dtab_ptr(int32_t page, int32_t li) const { return sec(page, li, 6); } // [2*G][n_delta][refit_slot]

    const layout & get_layout() const { return lay; }

    enum { ST_NONE = 0, ST_QUEUED = 1, ST_READY = 2, ST_FAILED = 3, ST_RELEASING = 4 };

private:
    layout lay;
    ggml_backend_buffer_type_t buft = nullptr;
    size_t max_b = 0;
    size_t keep_b = 0;
    std::vector<ggml_backend_buffer_ptr> bufs; // one per page, set when the page is ready
    std::vector<uint8_t *>               base; // their base addresses
    std::vector<std::array<size_t, 8>>   offs; // per page: the offsets of the sections in the block of a layer (rows, kc, vc, tab, dk, dv, dtab), then its size
    std::vector<int32_t>                 nrow; // per page: its rows
    std::vector<int32_t>                 hold; // per page: holders
    std::unique_ptr<std::atomic<int>[]>  st;   // per page: ST_*
    std::vector<char>                    want; // per page, under m: allocate again once the free is done (ST_RELEASING)
    std::vector<char>                    drop; // per page, under m: free it once allocated (ST_QUEUED, nobody took it)

    mutable std::mutex      m;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::deque<int32_t>     todo;              // pages to allocate (or to drop)
    std::deque<int32_t>     todo_free;         // pages to free, after the allocations
    int32_t                 n_freeing = 0;     // frees in flight on the thread
    // gh #76: allocs in flight on the thread; mutated by the pool thread
    // only, under m (bumped before the unlock, decremented after re-lock),
    // so the predicate below can never observe 0 mid-alloc
    int32_t                 n_inflight = 0;
    bool                    stop = false;
    int32_t                 n_commit = 0;      // pages that are queued, ready or being freed
    stats                   stat;
    std::thread             thr;

    bool alloc_now(int32_t page);
    void free_now(int32_t page);
    void run();

    uint8_t * sec(int32_t page, int32_t li, int k) const {
        GGML_ASSERT(page >= 0 && base[page] != nullptr && "kvq pool: the page has no host memory");
        return base[page] + (size_t) li*offs[page][7] + offs[page][k];
    }
};
