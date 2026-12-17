#!/bin/bash
# commit the fix on fix/3090-tile-segv and push; revert the -g1 debug hack
set -eu
D=/home/caimlas/git/kvq-3090-verify
cd $D
# revert the debug-only CMakeLists edit
git checkout src/CMakeLists.txt
git checkout -b fix/3090-tile-segv origin/looped-qwen35 2>/dev/null || git checkout fix/3090-tile-segv
git add src/llama-kvq-store.cpp
git -c user.name="Benjamin Hodgens" -c user.email="ben@hodgens.net" commit -m "kvq: fix f16 tile publish OOB - byte strides used as element strides

The split tile buffers were sized one layer slice (tk_b) instead of the
full tensor (tk_all), so every layer upload past layer 0 targeted memory
past the device buffers (the gh #116 CUDA publish fault). The staging
malloc had the same undersized 2*tk_b. Size both from ggml_nbytes(tk16_all)
and bind tensor->buffer so ggml_backend_tensor_set resolves the target.

kvq_test_publish_tile_rows indexed ggml_fp16_t* with tk16_nb2/tv16_nb2,
which are BYTE strides (nb[2]): pointer arithmetic scaled them by 2 again,
so every head g>=1 landed one extra slice away and the last layer wrote
past the staging buffer at the first publish boundary (host SEGV in
cuMemcpyHtoDAsync after the upload, ~30 s into decode). Pass the stride in
elements (nb/2).

The p_page0==0 sink decode wrote the tile rows into tk16_all->data (device
memory) instead of the staging mirror; route it through stage_tk/stage_tv
like the chunk decode.

Assisted-by: Claude Sonnet"
git log --oneline -1
git push origin fix/3090-tile-segv 2>&1 | tail -2
