#!/bin/bash
# add a diagnostic log after the tile assignments, rebuild, run the repro,
# and report the buffer pointers at enable time + at the crash
set -u
D=/home/caimlas/git/kvq-3090-verify
cd $D
python3 - <<'PYEOF'
p = 'src/llama-kvq-store.cpp'
s = open(p).read()
old = """            tk16_all->buffer = buf_tiles.get();
            tv16_all->data = ggml_backend_buffer_get_base(buf_tiles_v.get());
            tv16_all->buffer = buf_tiles_v.get();"""
new = """            tk16_all->buffer = buf_tiles.get();
            LLAMA_LOG_INFO("kvq-dbg: tk16 data=%p buffer=%p buft=%p size=%zu\\n",
                    tk16_all->data, (void*) tk16_all->buffer, (void*) buf_tiles.get(),
                    ggml_backend_buffer_get_size(buf_tiles.get()));
            tv16_all->data = ggml_backend_buffer_get_base(buf_tiles_v.get());
            tv16_all->buffer = buf_tiles_v.get();"""
assert s.count(old) == 1, "needle not found"
s = s.replace(old, new)
open(p, 'w').write(s)
print("edited")
PYEOF
cd build-cuda
cmake --build . -j $(nproc) --target llama-cli > /tmp/build-dbg.log 2>&1
echo "BUILD_RC=$?"
grep -m3 " error" /tmp/build-dbg.log || true
cd $D/cells-3090
CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=1 LLAMA_KVQ_F16_TILES=1 timeout 400 $D/build-cuda/bin/llama-cli -m /home/caimlas/models/looped-omega0-socrates.gguf -f /tmp/gh71-prompt.txt --temp 0 -n 64 -c 33024 -fa on --kvq -v > dbg1.log 2>&1
echo "RUN_RC=$?"
grep -E "kvq-dbg: tk16" dbg1.log | head -2
grep -E "tensor buffer not set" dbg1.log | head -1
