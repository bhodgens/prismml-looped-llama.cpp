#!/bin/bash
# fix/3090-tile-segv: size the split tile buffers + staging for ALL layers
set -eu
D=/home/caimlas/git/kvq-3090-verify
cd $D
python3 - <<'PYEOF'
import re
p = 'src/llama-kvq-store.cpp'
s = open(p).read()

old = """        const size_t tk_b = (size_t) G*cap16*D*sizeof(ggml_fp16_t);
        // gh #116 mitigation: one SEPARATE device buffer per tile tensor instead
        // of one 487 MB buffer - the fault tracks the large mid-run allocation's
        // presence, so split it and see
        buf_tiles.reset(ggml_backend_buft_alloc_buffer(buft, tk_b));
        buf_tiles_v.reset(ggml_backend_buft_alloc_buffer(buft, tk_b));"""
new = """        const size_t tk_b = (size_t) G*cap16*D*sizeof(ggml_fp16_t);
        // gh #116 mitigation: one SEPARATE device buffer per tile tensor instead
        // of one 487 MB buffer - the fault tracks the large mid-run allocation's
        // presence, so split it and see. Each buffer holds the whole tensor:
        // the tile tensors span every layer, one tk_b slice per layer.
        const size_t tk_all = ggml_nbytes(tk16_all);
        buf_tiles.reset(ggml_backend_buft_alloc_buffer(buft, tk_all));
        buf_tiles_v.reset(ggml_backend_buft_alloc_buffer(buft, tk_all));"""
assert s.count(old) == 1
s = s.replace(old, new)

old2 = """            tiles_stage.reset((uint8_t *) malloc(2*tk_b));"""
new2 = """            tiles_stage.reset((uint8_t *) malloc(2*tk_all));"""
assert s.count(old2) == 1
s = s.replace(old2, new2)

old3 = """                memset(tiles_stage.get(), 0, 2*tk_b);"""
new3 = """                memset(tiles_stage.get(), 0, 2*tk_all);"""
assert s.count(old3) == 1
s = s.replace(old3, new3)

open(p, 'w').write(s)
print("edited ok")
PYEOF
git diff --stat
