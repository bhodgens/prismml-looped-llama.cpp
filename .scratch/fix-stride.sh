#!/bin/bash
# FINAL fix: kvq_test_publish_tile_rows scales the byte strides (tk16_nb2 =
# nb[2], bytes) by the f16 pointer size again. Halve the step at the call
# sites (keep the helper signature so the test compiles the same arithmetic).
set -u
D=/home/caimlas/git/kvq-3090-verify
cd $D
python3 - <<'PYEOF'
p = 'src/llama-kvq-store.cpp'
s = open(p).read()

# remove the li debug log
old0 = """                LLAMA_LOG_INFO("kvq-dbg: pub layer li=%zu il=%d n_lay_layers=%zu\\n",
                        l.li, l.il, layers.size());
                stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, p_page0,"""
new0 = """                stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, p_page0,"""
assert s.count(old0) == 1
s = s.replace(old0, new0)

# the helper indexes ggml_fp16_t* with tk_step: pass the stride in ELEMENTS
# (nb[2] is bytes), else g>=1 lands one extra slice away and the last layer
# writes past the staging buffer (host SEGV at the first publish boundary)
old = """                        stage_tk() + (size_t) l.li*((size_t) G*cap16*D),
                        stage_tv() + (size_t) l.li*((size_t) G*cap16*D),
                        tk16_nb2, tv16_nb2);
                tile_upload(l);"""
new = """                        stage_tk() + (size_t) l.li*((size_t) G*cap16*D),
                        stage_tv() + (size_t) l.li*((size_t) G*cap16*D),
                        tk16_nb2/2, tv16_nb2/2);
                tile_upload(l);"""
assert s.count(old) == 1
s = s.replace(old, new)

old2 = """                            stage_tk() + (size_t) l.li*((size_t) G*cap16*D),
                            stage_tv() + (size_t) l.li*((size_t) G*cap16*D),
                            tk16_nb2, tv16_nb2);"""
new2 = """                            stage_tk() + (size_t) l.li*((size_t) G*cap16*D),
                            stage_tv() + (size_t) l.li*((size_t) G*cap16*D),
                            tk16_nb2/2, tv16_nb2/2);"""
assert s.count(old2) == 1
s = s.replace(old2, new2)

open(p, 'w').write(s)
print("edited ok")
PYEOF
cd build-cuda && cmake --build . -j $(nproc) --target llama-cli test-kvq-f16tiles > /tmp/build-final2.log 2>&1
echo "BUILD_RC=$?"
grep -m3 " error" /tmp/build-final2.log || true
