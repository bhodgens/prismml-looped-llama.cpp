#include "llama-kvq-pool.h"

#include "llama-impl.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

// kvq (plans/kvq C2, leaf 04). Pool of chunk pages of the host side of the
// two-tier store.
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
// Ported from the vendor snapshot (llama-kvq-pool.h); the sums plumbing (fit
// query statistics kept per page) is leaf 05 territory and is not ported here.

llama_kvq_pool::llama_kvq_pool(ggml_backend_buffer_type_t buft_host, const layout & lay,
        int32_t n_pages, bool prealloc, size_t max_bytes, size_t keep_bytes) :
    lay(lay), buft(buft_host), max_b(max_bytes), keep_b(std::max(keep_bytes, prealloc ? SIZE_MAX : (size_t) 0)) {
    GGML_ASSERT(lay.n_layers > 0 && lay.G > 0 && lay.C > 0 && lay.n_rows > 0);
    GGML_ASSERT(lay.row_b > 0 && lay.kc_row > 0 && lay.vc_row > 0 && lay.tab_slot > 0);
    // loopres: the delta planes either all have their sizes or there are none
    GGML_ASSERT(lay.n_delta == 0 || (lay.n_delta > 0 && lay.dk_row > 0 && lay.dv_row > 0 && lay.refit_slot > 0));

    nrow.resize(n_pages, lay.C); // the last page of n_rows is not shortened: every page carries C rows
    hold.assign(n_pages, 0);
    st.reset(new std::atomic<int>[n_pages]);
    want.assign(n_pages, 0);
    drop.assign(n_pages, 0);
    bufs.resize(n_pages);
    base.assign(n_pages, nullptr);
    offs.assign(n_pages, {});

    for (int32_t p = 0; p < n_pages; ++p) {
        st[p].store(ST_NONE, std::memory_order_relaxed);
        // the offsets of the sections in the block of one layer, then its size
        auto & o      = offs[p];
        o[0]          = 0;
        o[1]          = o[0] + (size_t) lay.G*lay.C*lay.row_b;
        o[2]          = o[1] + (size_t) lay.G*lay.C*lay.kc_row;
        o[3]          = o[2] + (size_t) lay.G*lay.C*lay.vc_row;
        o[4]          = o[3] + (size_t) 2*lay.G*lay.tab_slot;
        o[5]          = o[4] + (size_t) lay.n_delta*lay.G*lay.C*lay.dk_row;
        o[6]          = o[5] + (size_t) lay.n_delta*lay.G*lay.C*lay.dv_row;
        o[7]          = o[6] + (size_t) 2*lay.G*lay.n_delta*lay.refit_slot;
    }

    thr = std::thread([this]() { run(); });

    if (prealloc) {
        bool ok = true;
        for (int32_t p = 0; p < n_pages; ++p) {
            queue(p);
        }
        for (int32_t p = 0; p < n_pages; ++p) {
            ok = wait(p) && ok;
        }
        if (!ok) {
            throw std::runtime_error("kvq pool: the prealloc of the page host memory failed");
        }
    }
}

llama_kvq_pool::~llama_kvq_pool() {
    {
        std::lock_guard<std::mutex> lk(m);
        stop = true;
    }
    cv_work.notify_one();
    thr.join();
}

int32_t llama_kvq_pool::n_free() const {
    int32_t n = 0;
    for (int32_t p = 0; p < n_pages(); ++p) {
        n += hold[p] == 0;
    }
    return n;
}

bool llama_kvq_pool::pick(int32_t n, int32_t * out) const {
    int32_t c = 0;
    for (int32_t p = 0; p < n_pages() && c < n; ++p) {
        if (hold[p] == 0) {
            out[c++] = p;
        }
    }
    return c == n;
}

bool llama_kvq_pool::host_fits(const int32_t * pg, int32_t n) const {
    if (max_b == 0) {
        return true;
    }
    size_t used = host_bytes();
    for (int32_t i = 0; i < n; ++i) {
        if (st[pg[i]].load(std::memory_order_acquire) == ST_READY) {
            used -= bytes(pg[i]); // already counted
        }
    }
    for (int32_t i = 0; i < n; ++i) {
        used += bytes(pg[i]);
    }
    return used <= max_b;
}

void llama_kvq_pool::take(int32_t page) {
    hold[page]++;
}

void llama_kvq_pool::give(int32_t page) {
    GGML_ASSERT(hold[page] > 0);
    hold[page]--;
}

int32_t llama_kvq_pool::trim() {
    std::lock_guard<std::mutex> lk(m);
    int32_t n = 0;
    size_t  kept = 0;
    // highest page ids first, free pages only, up to keep_bytes stay
    for (int32_t p = n_pages() - 1; p >= 0; --p) {
        const int stp = st[p].load(std::memory_order_acquire);
        if (hold[p] != 0 || (stp != ST_READY && stp != ST_QUEUED)) {
            continue;
        }
        if (stp == ST_READY && kept + bytes(p) <= keep_b) {
            kept += bytes(p);
            continue;
        }
        if (stp == ST_READY) {
            drop[p] = 1;
            if (std::find(todo.begin(), todo.end(), p) == todo.end()) {
                todo.push_back(p);
                n_commit++;
            }
        } else { // queued, nobody took it: drop as soon as allocated
            drop[p] = 1; // the worker's post-alloc kill check does the free
        }
        n++;
    }
    if (n > 0) {
        cv_work.notify_all();
        cv_done.notify_all(); // the drain may already be finished between our scan and the notify
    }
    return n;
}

void llama_kvq_pool::wait_frees() {
    std::unique_lock<std::mutex> lk(m);
    cv_done.wait(lk, [&]() { return todo_free.empty() && n_freeing == 0 && todo.empty() && n_commit == 0 && n_inflight == 0; });
}

void llama_kvq_pool::queue(int32_t page) {
    {
        std::lock_guard<std::mutex> lk(m);
        const int stp = st[page].load(std::memory_order_acquire);
        if (stp == ST_READY || stp == ST_QUEUED) {
            return;
        }
        if (stp == ST_RELEASING) {
            want[page] = 1; // allocate again once the free is done
            return;
        }
        GGML_ASSERT(stp == ST_NONE || stp == ST_FAILED);
        if (std::find(todo.begin(), todo.end(), page) == todo.end()) {
            todo.push_back(page);
            n_commit++;
        }
    }
    cv_work.notify_one();
}

bool llama_kvq_pool::wait(int32_t page) {
    std::unique_lock<std::mutex> lk(m);
    const int stp = st[page].load(std::memory_order_acquire);
    if (stp == ST_READY || stp == ST_FAILED) {
        return stp == ST_READY;
    }
    lk.unlock();

    // the allocation runs on the pool thread; counted when it blocks
    const double t0 = ggml_time_us();
    lk.lock();
    cv_done.wait(lk, [&]() { return stop || st[page].load(std::memory_order_acquire) >= ST_READY; });
    stat.n_wait++;
    stat.t_wait += (ggml_time_us() - t0)*1e-6;
    return st[page].load(std::memory_order_acquire) == ST_READY;
}

void llama_kvq_pool::queue_ahead() {
    for (int32_t p = 0; p < n_pages(); ++p) {
        if (hold[p] == 0) {
            queue(p);
            return;
        }
    }
}

size_t llama_kvq_pool::bytes(int32_t page) const {
    return (size_t) lay.n_layers*offs[page][7];
}

size_t llama_kvq_pool::bytes_rows(int32_t page) const {
    return (size_t) lay.n_layers*(size_t) lay.G*nrow[page]*lay.row_b;
}

size_t llama_kvq_pool::bytes_codes(int32_t page) const {
    return (size_t) lay.n_layers*(size_t) lay.G*nrow[page]*(lay.kc_row + lay.vc_row) +
        (size_t) lay.n_layers*(size_t) 2*lay.G*lay.tab_slot;
}

int32_t llama_kvq_pool::n_alloc() const {
    int32_t n = 0;
    for (int32_t p = 0; p < n_pages(); ++p) {
        n += allocated(p);
    }
    return n;
}

size_t llama_kvq_pool::host_bytes() const {
    size_t n = 0;
    for (int32_t p = 0; p < n_pages(); ++p) {
        const int stp = st[p].load(std::memory_order_acquire);
        if (stp == ST_READY || stp == ST_QUEUED || stp == ST_RELEASING) {
            n += bytes(p);
        }
    }
    return n;
}

llama_kvq_pool::stats llama_kvq_pool::get_stats() const {
    std::lock_guard<std::mutex> lk(m);
    return stat;
}

bool llama_kvq_pool::alloc_now(int32_t page) {
    const double t0 = ggml_time_us();
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, bytes(page));
    const double dt = (ggml_time_us() - t0)*1e-6;
    if (!buf) {
        st[page].store(ST_FAILED, std::memory_order_release);
        return false;
    }
    ggml_backend_buffer_clear(buf, 0);
    bufs[page].reset(buf);
    base[page] = (uint8_t *) ggml_backend_buffer_get_base(buf);
    st[page].store(ST_READY, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(m);
        stat.n_alloc++;
        stat.t_alloc += dt;
    }
    return true;
}

void llama_kvq_pool::free_now(int32_t page) {
    const double t0 = ggml_time_us();
    // freeing pinned memory synchronizes the device: pool thread only (CA-16)
    bufs[page].reset();
    base[page] = nullptr;
    st[page].store(ST_NONE, std::memory_order_release);
    std::lock_guard<std::mutex> lk(m);
    stat.n_free++;
    stat.t_free += (ggml_time_us() - t0)*1e-6;
}

void llama_kvq_pool::run() {
    std::unique_lock<std::mutex> lk(m);
    while (true) {
        cv_work.wait(lk, [&]() { return stop || !todo.empty() || !todo_free.empty(); });
        if (todo.empty() && todo_free.empty()) {
            return;
        }
        if (todo.empty()) {
            // frees go after the allocations: drain them now
            const int32_t p = todo_free.front();
            todo_free.pop_front();
            n_freeing++;
            lk.unlock();
            free_now(p);
            lk.lock();
            n_freeing--;
            cv_done.notify_all();
            continue;
        }
        const int32_t p = todo.front();
        todo.pop_front();
        n_inflight++; // gh #76: bump under the lock so wait_frees cannot see 0 mid-alloc
        lk.unlock();

        const bool is_drop = drop[p];
        bool ok = true;
        if (!is_drop) {
            ok = alloc_now(p);
            cv_done.notify_all();
        }
        lk.lock();
        n_inflight--;
        // re-read drop: trim may have marked the page while alloc_now held the
        // lock released; keep the flag until the kill decision below so the
        // in-flight alloc is freed, not left READY
        const bool kill = is_drop || drop[p] || !ok;
        drop[p] = 0;
        if (kill) {
            // freeing goes after the allocations (the device syncs); keep the
            // page committed until the free lands so wait_frees cannot return
            // while a READY page still exists
            lk.unlock();
            free_now(p);
            lk.lock();
            cv_done.notify_all();
            n_commit--;
        } else {
            n_commit--;
            if (!ok) {
                todo_free.push_back(p);
            }
        }
        cv_done.notify_all();
        if (want[p]) {
            want[p] = 0;
            todo.push_back(p); // re-alloc after the free (ST_RELEASING handled by queue)
            n_commit++;
            st[p].store(ST_NONE, std::memory_order_release);
        }
    }
}
