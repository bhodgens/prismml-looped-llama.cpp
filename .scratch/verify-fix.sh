#!/bin/bash
# build + verify with the tile-size fix: kvq test binaries + the repro run
set -u
D=/home/caimlas/git/kvq-3090-verify
cd $D/build-cuda
echo "=== BUILD ==="
cmake --build . -j $(nproc) --target test-kvq-store test-kvq-codec test-kvq-f16tiles llama-cli > /tmp/build-fix.log 2>&1
echo "BUILD_RC=$?"
grep -m5 -E "error|Error" /tmp/build-fix.log || true
if [ ! -x bin/llama-cli ]; then echo "BUILD FAILED, abort"; exit 1; fi

echo "=== KVQ TESTS ==="
for t in test-kvq-store test-kvq-codec test-kvq-f16tiles; do
  f=$(find bin tests . -maxdepth 2 -name "$t" -type f -executable 2>/dev/null | head -1)
  if [ -n "$f" ]; then
    echo "--- $t ($f)"
    timeout 300 ./$f > /tmp/$t.log 2>&1
    echo "$t RC=$?"
    tail -3 /tmp/$t.log
  else
    echo "$t: binary not found"
  fi
done

echo "=== REPRO ==="
export CUDA_VISIBLE_DEVICES=0
export LLAMA_LOOPED_PASSES=1
export LLAMA_KVQ_F16_TILES=1
[ -f /tmp/gh71-prompt.txt ] || python3 -c "sent = 'The quick brown fox jumps over the lazy dog while the sun sets behind the hills. A careful engineer reads the log file and finds the failing kernel launch and reports the finding. '; open('/tmp/gh71-prompt.txt','w').write(sent * 580)"
cd $D/cells-3090
timeout 500 $D/build-cuda/bin/llama-cli -m /home/caimlas/models/looped-omega0-socrates.gguf -f /tmp/gh71-prompt.txt --temp 0 -n 64 -c 33024 -fa on --kvq -v > fixverify1.log 2>&1
echo "REPRO_RC=$?"
grep -E "f16 tiles|published|tile_rows|copy hit" fixverify1.log | tail -6
tail -4 fixverify1.log
