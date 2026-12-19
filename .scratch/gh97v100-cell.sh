#!/bin/bash
# gh97 V100 verify cell: packed kvq tier-2 31K x3 + q8 control x1, build 78b8c0113
B=/home/caimlas/git/gh97v100-int/build-sm70/bin
M=/home/caimlas/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
P=/tmp/gh71-b.txt
R=/tmp/gh97v100
export CUDA_VISIBLE_DEVICES=0
mkdir -p $R
{
  echo "=== GH97 V100 verify build 78b8c0113 start $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
  arm() {
    local tag=$1
    local EXTRA="$2"
    echo "--- ARM $tag start $(date -u '+%H:%M:%SZ')"
    for r in 1 2 3; do
      timeout 2400 $B/llama-cli -m $M -f $P -ngl 99 -fa on --temp 0 -st -n 256 -c 33000 -lv 4 $EXTRA </dev/null >$R/$tag-$r.out 2>$R/$tag-$r.log
      echo "REP $tag $r rc=$? end $(date -u '+%H:%M:%SZ')"
      grep -aoE '\[ Prompt: [0-9.]+ t/s \| Generation: [0-9.]+ t/s \]' $R/$tag-$r.out | tail -1
    done
  }
  arm t2 "-ctk q8_0 -ctv q8_0 --kvq --kvq-tier 2"
  # q8 control: single rep (arm loop runs 3; we break after 1 via tag filter below)
  echo "--- ARM q8 start $(date -u '+%H:%M:%SZ')"
  timeout 2400 $B/llama-cli -m $M -f $P -ngl 99 -fa on --temp 0 -st -n 256 -c 33000 -ctk q8_0 -ctv q8_0 </dev/null >$R/q8-1.out 2>$R/q8-1.log
  echo "REP q8 1 rc=$? end $(date -u '+%H:%M:%SZ')"
  grep -aoE '\[ Prompt: [0-9.]+ t/s \| Generation: [0-9.]+ t/s \]' $R/q8-1.out | tail -1
  echo "=== end $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
} > $R/result.txt 2>&1
echo done > $R/status
