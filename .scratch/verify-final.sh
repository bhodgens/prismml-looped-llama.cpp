#!/bin/bash
# final verification: the repro run + kvq test binaries on the fixed build
set -u
D=/home/caimlas/git/kvq-3090-verify
export CUDA_VISIBLE_DEVICES=0
export LLAMA_LOOPED_PASSES=1
export LLAMA_KVQ_F16_TILES=1
cd $D/build-cuda
echo "=== KVQ TESTS ==="
for t in test-kvq-store test-kvq-codec test-kvq-f16tiles; do
  [ -x bin/$t ] || continue
  timeout 300 ./bin/$t > /tmp/$t-final.log 2>&1
  echo "$t RC=$? : $(tail -1 /tmp/$t-final.log)"
done
echo "=== REPRO n=64 ==="
cd $D/cells-3090
timeout 500 $D/build-cuda/bin/llama-cli -m /home/caimlas/models/looped-omega0-socrates.gguf -f /tmp/gh71-prompt.txt --temp 0 -n 64 -c 33024 -fa on --kvq -v > final64.log 2>&1
echo "REPRO_RC=$?"
grep -cE "published [0-9]+ chunk" final64.log
grep -E "published" final64.log | head -2
tail -3 final64.log | grep -vE "chunk|SSE"
