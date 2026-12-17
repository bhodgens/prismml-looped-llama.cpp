#!/usr/bin/env bash
# GH86 vanilla-anchor chain (socrates GPU0, serial, idempotent).
# Arms on tip build ~/git/gh86-eval @3e3141308, model Bonsai-PTQ1_0-stock.gguf,
# ws63/ws82/ws59 protocols, greedy seed 42, think on free. Graded with lcb_grade.py.
set -uo pipefail
S=~/llm-benchmarks/scripts
R=~/llm-benchmarks/results/gh86
G=~/bench-venv/bin/python
BIN=~/git/gh86-eval/build/bin/llama-server
mkdir -p "$R"

echo "$(date -u '+%F %T') CHAIN START (pid $$)" >> "$R/chain.out"

# 1) wait for the tip build to finish (build launched separately; cap 2h)
for i in $(seq 1 120); do
  [ -x "$BIN" ] && break
  sleep 60
done
[ -x "$BIN" ] || { echo "$(date -u '+%F %T') FATAL no binary after 2h" >> "$R/chain.out"; exit 1; }
echo "$(date -u '+%F %T') BINARY OK $($BIN --version 2>/dev/null | head -1)" >> "$R/chain.out"

grade () { # $1=tier
  local t="gh86-van-$1"
  [ -f "$R/$t-v2.json" ] && { echo "$(date -u '+%F %T') SKIP graded $1" >> "$R/chain.out"; return; }
  $G $S/lcb-harness/lcb_grade.py --raw "$R/$t-raw.jsonl" \
     --qids $S/lcb-harness/$1.json --tag "$t" \
     --out "$R/$t-v2.json" >> "$R/chain.out" 2>&1 \
     && echo "$(date -u '+%F %T') GRADED $1" >> "$R/chain.out"
}

arm () { # $1=tier $2=port
  local tier=$1
  local port=$2
  local t="gh86-van-$tier"
  [ -f "$R/$t-v2.json" ] && { echo "$(date -u '+%F %T') SKIP $tier" >> "$R/chain.out"; return; }
  # GPU gate: only start if GPU0 used < 9000MiB (never preempt foreign)
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
  if [ "$used" -ge 9000 ]; then
    echo "$(date -u '+%F %T') GATE $tier GPU0=${used}MiB >=9000 - sleeping 15min x8" >> "$R/chain.out"
    for i in $(seq 1 8); do sleep 900; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0); [ "$used" -lt 9000 ] && break; done
    if [ "$used" -ge 9000 ]; then echo "$(date -u '+%F %T') ARM DEFERRED $tier (GPU busy)" >> "$R/chain.out"; return 1; fi
  fi
  echo "$(date -u '+%F %T') ARM START $tier port=$port gpu=0" >> "$R/chain.out"
  python3 $S/gh86_van_cell.py "$port" "$tier" 0 >> "$R/chain.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "$(date -u '+%F %T') ARM FAILED $tier rc=$rc" >> "$R/chain.out"
    return 1
  fi
  echo "$(date -u '+%F %T') ARM END $tier" >> "$R/chain.out"
  grade "$tier"
}

arm medium40 46911
arm easy75   46913
arm hard40   46912
echo "$(date -u '+%F %T') CHAIN DONE" >> "$R/chain.out"
