#!/bin/bash
# gh124 filler: measure /tmp/kvq99/filler.txt, trim to ~24K tokens in [23000,25000]
set -x
BIN=~/git/gh124-async/build-cuda/bin
MODEL=~/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
mkdir -p /tmp/gh124
ls -la /tmp/kvq99/filler.txt 2>/dev/null || echo NO-KVQ99-FILLER
# measure the existing filler
$BIN/llama-tokenize -m $MODEL -f /tmp/kvq99/filler.txt --show-count 2>/dev/null | tail -1
# build a 24K-token filler by trimming lines: take head of the file, check count, adjust
TOTAL=$($BIN/llama-tokenize -m $MODEL -f /tmp/kvq99/filler.txt --show-count 2>/dev/null | tail -1 | grep -oE '[0-9]+')
echo "SOURCE_TOKENS=$TOTAL"
# initial guess: proportional cut
FRAC=$(python3 -c "print(24000/$TOTAL)")
LINES=$(wc -l < /tmp/kvq99/filler.txt)
N=$(python3 -c "print(max(1,int($LINES*$FRAC)))")
head -n $N /tmp/kvq99/filler.txt > /tmp/gh124/filler.txt
for i in 1 2 3 4 5 6 7 8 9 10; do
  C=$($BIN/llama-tokenize -m $MODEL -f /tmp/gh124/filler.txt --show-count 2>/dev/null | tail -1 | grep -oE '[0-9]+$')
  if [ -z "$C" ]; then echo "EMPTY_COUNT_iter=$i"; exit 1; fi
  echo "iter=$i tokens=$C"
  if [ "$C" -ge 23000 ] && [ "$C" -le 25000 ]; then echo "FILLER_OK tokens=$C"; break; fi
  # proportional adjustment toward 24000
  L=$(wc -l < /tmp/gh124/filler.txt)
  N=$(python3 -c "print(max(1,int($L*24000/$C)))")
  head -n $N /tmp/kvq99/filler.txt > /tmp/gh124/filler.txt
done
C=$($BIN/llama-tokenize -m $MODEL -f /tmp/gh124/filler.txt --show-count 2>/dev/null | tail -1 | grep -oE '[0-9]+$')
echo "FINAL_TOKENS=$C"
wc -c /tmp/gh124/filler.txt
