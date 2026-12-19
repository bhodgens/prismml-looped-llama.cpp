#!/bin/bash
# verify: kvq test binaries + the n=64 repro crossing the publish boundary
set -u
D=/home/caimlas/git/kvq-3090-verify
export CUDA_VISIBLE_DEVICES=0
export LLAMA_LOOPED_PASSES=1
export LLAMA_KVQ_F16_TILES=1
cd $D/build-cuda
echo "=== KVQ TESTS ==="
for t in test-kvq-store test-kvq-codec test-kvq-f16tiles; do
  [ -x bin/$t ] || continue
  timeout 300 ./bin/$t > /tmp/$t-v2.log 2>&1
  echo "$t RC=$? : $(tail -1 /tmp/$t-v2.log)"
done
echo "=== REPRO n=64 ==="
cd $D/cells-3090
timeout 500 $D/build-cuda/bin/llama-cli -m /home/caimlas/models/looped-omega0-socrates.gguf -f /tmp/gh71-prompt.txt --temp 0 -n 64 -c 33024 -fa on --kvq -v > final2.log 2>&1
echo "REPRO_RC=$?"
grep -cE "published [0-9]+ chunk" final2.log
grep -E "published" final2.log | head -2
tail -4 final2.log | grep -vE "SSE"
