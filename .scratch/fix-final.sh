#!/bin/bash
# Apply the final fix: the p_page0==0 sink-decode branch passes the DEVICE
# tile buffers (tk16_all->data) as the CPU staging destination -> host SEGV.
# Route it through the staging mirror like the chunk-decode call above.
set -u
D=/home/caimlas/git/kvq-3090-verify
cd $D
python3 - <<'PYEOF'
p = 'src/llama-kvq-store.cpp'
s = open(p).read()

# 1. fix the sink branch to use staging
old = """                tile_upload(l);
                if (p_page0 == 0) {
                    // the sinks hold slots [0, n_sink), rows = slots: the first page
                    // of the chunk section carries them ahead of the rows section
                    stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, 0,
                            0, n_sink, n_sink, cap, ROW, (int32_t) D, cap16,
                            (ggml_fp16_t *) ((uint8_t *) tk16_all->data + (size_t) l.li*((size_t) G*cap16*D)*sizeof(ggml_fp16_t)),
                            (ggml_fp16_t *) ((uint8_t *) tv16_all->data + (size_t) l.li*((size_t) G*cap16*D)*sizeof(ggml_fp16_t)),
                            tk16_nb2, tv16_nb2);
                }"""
new = """                tile_upload(l);
                if (p_page0 == 0) {
                    // the sinks hold slots [0, n_sink), rows = slots: the first page
                    // of the chunk section carries them ahead of the rows section
                    stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, 0,
                            0, n_sink, n_sink, cap, ROW, (int32_t) D, cap16,
                            stage_tk() + (size_t) l.li*((size_t) G*cap16*D),
                            stage_tv() + (size_t) l.li*((size_t) G*cap16*D),
                            tk16_nb2, tv16_nb2);
                }"""
assert s.count(old) == 1, "sink branch needle not found"
s = s.replace(old, new)

# 2. remove the gh116 diagnostic log line
old2 = """                LLAMA_LOG_INFO("kvq-dbg: pub tile stage_tk=%p stage_tv=%p tiles_stage=%p\\n",
                        (void*) stage_tk(), (void*) stage_tv(), (void*) tiles_stage.get());
                stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, p_page0,"""
new2 = """                stat_tile_rows += kvq_test_publish_tile_rows(rws, n_crow, G, p_page0,"""
assert s.count(old2) == 1, "dbg log needle not found"
s = s.replace(old2, new2)

# 3. remove the tk16 assignment dbg log
old3 = """            tk16_all->buffer = buf_tiles.get();
            LLAMA_LOG_INFO("kvq-dbg: tk16 data=%p buffer=%p buft=%p size=%zu\\n",
                    tk16_all->data, (void*) tk16_all->buffer, (void*) buf_tiles.get(),
                    ggml_backend_buffer_get_size(buf_tiles.get()));"""
new3 = """            tk16_all->buffer = buf_tiles.get();"""
assert s.count(old3) == 1, "tk16 dbg log needle not found"
s = s.replace(old3, new3)

open(p, 'w').write(s)
print("edited ok")
PYEOF
cd build-cuda && cmake --build . -j $(nproc) --target llama-cli > /tmp/build-final.log 2>&1
echo "BUILD_RC=$?"
grep -m3 " error" /tmp/build-final.log || true
