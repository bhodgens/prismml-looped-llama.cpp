#!/bin/bash
# gh124 filler v2: the /tmp/kvq99 filler was wiped by the host reboots - regenerate a
# filler from an existing source text on the host, then trim to [23000,25000] tokens.
set -x
BIN=~/git/gh124-async/build-cuda/bin
MODEL=~/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
mkdir -p /tmp/gh124
# find a large source text on the host
SRC=""
for CAND in ~/git/gh124-async/README.md; do :; done
# prefer a big natural-text corpus: concatenate LICENSE + README + docs as base, then repeat
cat ~/git/gh124-async/README.md > /tmp/gh124/base.txt
for f in ~/git/gh124-async/docs/*.md ~/git/gh124-async/*.md; do
  [ -f "$f" ] && cat "$f" >> /tmp/gh124/base.txt
done
wc -c /tmp/gh124/base.txt
# repeat the base to reach ~40x (target ~200K chars; ~24K tok at ~4 chars/tok is ~96K chars but
# doc tokens are denser; loop measures)
cp /tmp/gh124/base.txt /tmp/gh124/filler_big.txt
i=0
while [ $i -lt 30 ]; do
  C=$($BIN/llama-tokenize -m $MODEL -f /tmp/gh124/filler_big.txt --show-count 2>/dev/null | tail -1 | grep -oE '[0-9]+$')
  if [ -n "$C" ] && [ "$C" -ge 26000 ]; then break; fi
  cat /tmp/gh124/base.txt >> /tmp/gh124/filler_big.txt
  i=$((i+1))
done
echo "BIG_TOKENS=$C iters=$i"
# now trim proportionally to land in [23000,25000]
L=$(wc -l < /tmp/gh124/filler_big.txt)
N=$(python3 -c "print(max(1,int($L*24000/$C)))")
head -n $N /tmp/gh124/filler_big.txt > /tmp/gh124/filler.txt
for k in 1 2 3 4 5 6 7 8; do
  CC=$($BIN/llama-tokenize -m $MODEL -f /tmp/gh124/filler.txt --show-count 2>/dev/null | tail -1 | grep -oE '[0-9]+$')
  echo "iter=$k tokens=$CC"
  if [ -n "$CC" ] && [ "$CC" -ge 23000 ] && [ "$CC" -le 25000 ]; then echo "FILLER_OK tokens=$CC"; break; fi
  L=$(wc -l < /tmp/gh124/filler.txt)
  N=$(python3 -c "print(max(1,int($L*24000/$CC)))")
  head -n $N /tmp/gh124/filler_big.txt > /tmp/gh124/filler.txt
done
CC=$($BIN/llama-tokenize -m $MODEL -f /tmp/gh124/filler.txt --show-count 2>/dev/null | tail -1 | grep -oE '[0-9]+$')
echo "FINAL_TOKENS=$CC"
wc -c /tmp/gh124/filler.txt
