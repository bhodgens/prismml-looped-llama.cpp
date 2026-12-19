#!/bin/bash
# The dbg build's log proves: tk16->buffer was set correctly at enable
# (buffer=buft=0x7fff..., size=243625984 = the FULL n_lay tensor) - and the
# crash fault address 0x7ffefa000000 == tk16->data (the DEVICE buffer base)
# inside the STAGING write (kvq_test_write_tile_row). The staging base was
# read from the wrong tensor: stage_tk() = tiles_stage.get() (plain malloc),
# but the fault address is the DEVICE base. Check stage_tk/stage_tv args:
# print the actual tk16 pointer passed at publish: instrument
# kvq_test_publish_tile_rows caller with a log of stage_tk() value.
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
                        tk16_nb2, tv16_nb2);"""
new = """                LLAMA_LOG_INFO("kvq-dbg: pub tile stage_tk=%p stage_tv=%p tiles_stage=%p\\n",
                        (void*) stage_tk(), (void*) stage_tv(), (void*) tiles_stage.get());
                stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, p_page0,
                        n_sink, p_hi, n_sink, cap, ROW, (int32_t) D, cap16,
                        stage_tk() + (size_t) l.li*((size_t) G*cap16*D),
                        stage_tv() + (size_t) l.li*((size_t) G*cap16*D),
                        tk16_nb2, tv16_nb2);"""
assert s.count(old) == 1, "needle missing"
s = s.replace(old, new)
open(p, 'w').write(s)
print("edited")
PYEOF
cd build-cuda && cmake --build . -j $(nproc) --target llama-cli > /tmp/build-dbg2.log 2>&1
echo "BUILD_RC=$?"
cd $D/cells-3090
CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=1 LLAMA_KVQ_F16_TILES=1 timeout 400 $D/build-cuda/bin/llama-cli -m /home/caimlas/models/looped-omega0-socrates.gguf -f /tmp/gh71-prompt.txt --temp 0 -n 64 -c 33024 -fa on --kvq -v > dbg2.log 2>&1
echo "RUN_RC=$?"
grep -E "kvq-dbg" dbg2.log | head -4
