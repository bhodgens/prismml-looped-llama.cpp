#!/bin/bash
# log l.li for each layer in the publish tile loop
set -u
D=/home/caimlas/git/kvq-3090-verify
cd $D
python3 - <<'PYEOF'
p = 'src/llama-kvq-store.cpp'
s = open(p).read()
old = """                stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, p_page0,
                        n_sink, p_hi, n_sink, cap, ROW, (int32_t) D, cap16,
                        stage_tk() + (size_t) l.li*((size_t) G*cap16*D),
                        stage_tv() + (size_t) l.li*((size_t) G*cap16*D),
                        tk16_nb2, tv16_nb2);
                tile_upload(l);"""
new = """                LLAMA_LOG_INFO("kvq-dbg: pub layer li=%zu il=%d n_lay_layers=%zu\\n",
                        l.li, l.il, layers.size());
                stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, p_page0,
                        n_sink, p_hi, n_sink, cap, ROW, (int32_t) D, cap16,
                        stage_tk() + (size_t) l.li*((size_t) G*cap16*D),
                        stage_tv() + (size_t) l.li*((size_t) G*cap16*D),
                        tk16_nb2, tv16_nb2);
                tile_upload(l);"""
assert s.count(old) == 1
s = s.replace(old, new)
open(p, 'w').write(s)
print("edited")
PYEOF
cd build-cuda && cmake --build . -j $(nproc) --target llama-cli > /tmp/build-dbg3.log 2>&1
echo "BUILD_RC=$?"
cd $D/cells-3090
CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=1 LLAMA_KVQ_F16_TILES=1 timeout 400 $D/build-cuda/bin/llama-cli -m /home/caimlas/models/looped-omega0-socrates.gguf -f /tmp/gh71-prompt.txt --temp 0 -n 64 -c 33024 -fa on --kvq -v > dbg3.log 2>&1
echo "RUN_RC=$?"
grep -E "kvq-dbg: pub layer" dbg3.log | tail -8
grep -cE "kvq-dbg: pub layer" dbg3.log
