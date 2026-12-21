#!/usr/bin/env bash
# kvq adaptive bits activation cell (issues #81 + #82), CPU-only.
#
# Drives the publish fit loop (the SAME static-inline kvq_test_fit_unit +
# schedule helpers publish_chunks runs) over a 3-chunk fixture with the
# adaptive knobs ON, printing the per-chunk class/rate/bits/frob/re-fit
# lines. A real llama-cli --kvq cannot run on CPU (the eligibility predicate
# refuses CPU devices by design), so this is the CPU-runnable e2e analog.
#
# usage: scripts/kvq-adaptive-cell.sh <build-dir-with-compilers-libs> [out-file]
# The probe source is inline below; it needs: ggml dylib/libs, llama-kvq-pool.cpp,
# llama-kvq-codec.cpp, and the worktree src/ include path.
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${1:?build dir (the worktree cmake build; supplies include/libs)}"
OUT="${2:-/tmp/kvq-adaptive-cell.txt}"

TD=$(mktemp -d)
trap 'rm -rf "$TD"' EXIT

cat > "$TD/cell.cpp" << 'EOF'
// e2e CPU cell: adaptive bits activation proof (issues #81 + #82). See
// scripts/kvq-adaptive-cell.sh header. One page per chunk (the real pool
// layout); the fit loop mirrors publish_fit_range.
#include "llama-kvq-store.h"
#include "llama-kvq-pool.h"
#include "ggml.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int32_t D = 128, C = 64, G = 4, bits_k = 2, bits_v = 1;
    const int32_t N_CHUNK = 3;
    const size_t ROW = (size_t) (D/32)*34;
    const int32_t nwk = (bits_k*D + 31)/32;
    const int32_t nwv_row = (bits_v*D + 31)/32 + 1;
    const size_t TAB_SLOT = (size_t) D*D + (size_t) 3*D*sizeof(float);

    llama_kvq_pool::layout lay;
    lay.n_layers = 1; lay.G = G; lay.C = C; lay.n_rows = C;
    lay.row_b = 2*ROW;
    lay.kc_row = (size_t) nwk*sizeof(int32_t);
    lay.vc_row = (size_t) nwv_row*sizeof(int32_t);
    lay.tab_slot = TAB_SLOT;
    llama_kvq_pool pool(ggml_backend_cpu_buffer_type(), lay, N_CHUNK, false, 0, 0);
    for (int p = 0; p < N_CHUNK; ++p) {
        pool.queue(p);
        if (!pool.wait(p)) { fprintf(stderr, "page alloc failed\n"); return 2; }
    }

    uint32_t rng = 1357u;
    for (int32_t ch = 0; ch < N_CHUNK; ++ch) {
        for (int32_t r = 0; r < C; ++r) {
            for (int32_t g = 0; g < G; ++g) {
                for (int is_v = 0; is_v < 2; ++is_v) {
                    uint8_t * dst = pool.rows_ptr(ch, 0) + (size_t) (g*C + r)*2*ROW + (is_v ? ROW : 0);
                    for (size_t b = 0; b < ROW; ++b) {
                        rng = rng*1664525u + 1013904223u;
                        dst[b] = (uint8_t) (rng >> 16);
                    }
                    for (int32_t blk = 0; blk < D/32; ++blk) {
                        rng = rng*1664525u + 1013904223u;
                        const float sc = ((float) (rng % 4096u))/2048.0f + (ch == 2 ? 1.5f : 0.25f);
                        const ggml_fp16_t h = ggml_fp32_to_fp16(sc);
                        memcpy(dst + (size_t) blk*34, &h, sizeof(h));
                    }
                }
            }
        }
    }

    const llama_kvq_store::kvq_adaptive_cfg ad = llama_kvq_store::kvq_adaptive_cfg_parse();
    printf("adaptive cfg: on=%d sink=%.2f window=%.2f aged=%.2f window_n=%d frob_thresh=%.4f budget=%d\n",
            (int) ad.on, ad.sink_rate, ad.window_rate, ad.aged_rate, ad.window_chunks,
            ad.frob_thresh, ad.refit_budget);
    const int32_t n_work = G*2;
    int32_t budget_left = ad.refit_budget;
    int32_t total_refit = 0;
    for (int32_t ch = 0; ch < N_CHUNK; ++ch) {
        const int32_t cls = ad.on ? llama_kvq_store::kvq_adaptive_class(ch, 0, N_CHUNK, ad) : 2;
        const float rate  = ad.on ? llama_kvq_store::kvq_adaptive_rate(cls, ad) : 1.0f;
        int32_t chunk_refit = 0;
        double frob_sum = 0.0;
        for (int32_t w = 0; w < n_work; ++w) {
            const int32_t g = (w/2) % G, is_v = w % 2;
            uint8_t * tab_row = pool.tab_ptr(ch, 0) + (size_t) (2*g + is_v)*TAB_SLOT;
            const size_t row_b = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
            uint8_t * dst = (is_v ? pool.vc_ptr(ch, 0) : pool.kc_ptr(ch, 0)) + (size_t) g*C*row_b;
            double frob = 0.0;
            const bool want_gate = ad.on && ad.frob_thresh > 0.0f && rate < 1.0f;
            const float thr = (want_gate && budget_left > 0) ? ad.frob_thresh : 0.0f;
            if (!llama_kvq_store::kvq_test_fit_unit(pool.rows_ptr(ch, 0),
                    g, is_v, C, D, ROW, nwk, nwv_row,
                    is_v ? (float) bits_v : (float) bits_k,
                    tab_row, dst, nullptr, rate, thr, &frob)) {
                fprintf(stderr, "fit failed chunk %d\n", ch);
                return 2;
            }
            frob_sum += frob;
            if (thr > 0.0f && frob > ad.frob_thresh) {
                budget_left--;
                chunk_refit++;
            }
        }
        total_refit += chunk_refit;
        const float * aux = (const float *) (pool.tab_ptr(ch, 0) + (size_t) D*D);
        int32_t kbits = 0;
        for (int c = 0; c < D; ++c) kbits += (int32_t) aux[2*D + c];
        const float * auxv = (const float *) (pool.tab_ptr(ch, 0) + (size_t) TAB_SLOT + (size_t) D*D);
        int32_t vbits = 0;
        for (int c = 0; c < D; ++c) vbits += (int32_t) auxv[2*D + c];
        printf("chunk %d: class=%s rate=%.2f avg_frob=%.4f K bits=%d V bits=%d refits=%d budget_left=%d\n",
                ch, cls == 0 ? "sink" : (cls == 1 ? "window" : "aged"), (double) rate,
                frob_sum/(double) n_work, kbits, vbits, chunk_refit, budget_left);
    }
    printf("e2e: total re-fits %d\n", total_refit);
    return 0;
}
EOF

# ggml libs: prefer the build dir, fall back to a sibling checkout build
GGML_DIR="$BUILD"
if [ ! -f "$GGML_DIR/bin/libggml-base.0.27.0.dylib" ] && [ ! -f "$GGML_DIR/bin/libggml-base.so" ] \
   && [ ! -f "$GGML_DIR/bin/libggml-base.dylib" ]; then
    GGML_DIR="$SRC/../build" # the main checkout's build
fi

# link only the ggml pieces the build actually produced (newer builds ship
# libggml-base/cpu/metal without the umbrella libggml)
GGML_LIBS="-lggml-base"
[ -f "$GGML_DIR/bin/libggml.dylib" ] || [ -f "$GGML_DIR/bin/libggml.so" ] && GGML_LIBS="-lggml $GGML_LIBS"
[ -f "$GGML_DIR/bin/libggml-cpu.dylib" ] || [ -f "$GGML_DIR/bin/libggml-cpu.so" ] && GGML_LIBS="$GGML_LIBS -lggml-cpu"
[ -f "$GGML_DIR/bin/libggml-metal.dylib" ] || [ -f "$GGML_DIR/bin/libggml-metal.so" ] && GGML_LIBS="$GGML_LIBS -lggml-metal"

# llama-common: some host toolchains mis-parse -llama-common (search
# 'lama-common'), link the dylib by path instead
COMMON_LIB=""
if [ -f "$GGML_DIR/bin/libllama-common.dylib" ]; then
    COMMON_LIB="$GGML_DIR/bin/libllama-common.dylib"
elif [ -f "$GGML_DIR/bin/libllama-common.so" ]; then
    COMMON_LIB="$GGML_DIR/bin/libllama-common.so"
fi
[ -n "$COMMON_LIB" ] || { echo "libllama-common not found in $GGML_DIR/bin" >&2; exit 2; }

c++ -std=c++17 -O2 -DNDEBUG -I "$SRC/include" -I "$SRC/ggml/include" -I "$SRC/src" -I "$SRC/tests" \
    "$TD/cell.cpp" "$SRC/src/llama-kvq-pool.cpp" "$SRC/src/llama-kvq-codec.cpp" \
    -o "$TD/cell" -L "$GGML_DIR/bin" $GGML_LIBS "$COMMON_LIB" \
    -Wl,-rpath,"$GGML_DIR/bin" 2> "$TD/cc.log" || { cat "$TD/cc.log" >&2; exit 2; }

{
    echo "== adaptive OFF (default; must show uniform base bits, 0 re-fits) =="
    "$TD/cell"
    echo "== adaptive ON: aged 0.5 / window 0.75 / frob thresh 0.30 / budget 8 =="
    LLAMA_KVQ_ADAPTIVE=1 LLAMA_KVQ_BITS_AGED=0.5 LLAMA_KVQ_BITS_WINDOW=0.75 \
        LLAMA_KVQ_FROB_THRESH=0.30 LLAMA_KVQ_FROB_BUDGET=8 "$TD/cell"
    echo "== adaptive ON, budget 2 (budget cap bites: chunk 2 keeps scheduled bits) =="
    LLAMA_KVQ_ADAPTIVE=1 LLAMA_KVQ_BITS_AGED=0.5 LLAMA_KVQ_BITS_WINDOW=0.75 \
        LLAMA_KVQ_FROB_THRESH=0.30 LLAMA_KVQ_FROB_BUDGET=2 "$TD/cell"
} | tee "$OUT"

echo "cell output: $OUT"
