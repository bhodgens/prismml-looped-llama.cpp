#!/usr/bin/env bash
# WSX vanilla+budget control: stock Bonsai-PTQ1_0 + --reasoning-budget, medium40.
# Closes the ws72/ws79 confound (all budget arms were looped+LoRA-live).
# Binary: /home/caimlas/lcb-gh/repo/build-cuda (12586, 3e08aa386 lineage).
set -uo pipefail
S=~/llm-benchmarks/scripts
R=~/llm-benchmarks/results/wsx-vanbudget
G=~/bench-venv/bin/python
BIN=/home/caimlas/lcb-gh/repo/build-cuda/bin/llama-server
QM=$S/lcb-harness/medium40.json
mkdir -p "$R"

co () { echo "$(date "+%F %T") $*" >> "$R/chain.out"; }

co "CHAIN START pid=$$ owner=looping-wsx-vanbudget binary=/home/caimlas/lcb-gh/repo/build-cuda/bin/llama-server"
co "BUILD: $($BIN --version 2>&1 | head -1)"

arm () { # $1=tag $2=budget $3=seed $4=port
  local t=$1
  [ -f "$R/wsx-$t-v2.json" ] && { co "SKIP $t (graded)"; return; }
  co "ARM START $t vanilla budget=$2 seed=$3 port=$4"
  python3 $S/wsx_cell.py "$4" "$t" 1 on "$2" "$3" medium40 0 >> "$R/chain.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    co "ARM VOID/FAILED $t rc=$rc - stopping THIS arm only, chain continues"
    return 1
  fi
  co "ARM DONE $t"
  [ -f "$R/wsx-$t-v2.json" ] && { co "SKIP graded $t"; return; }
  $G $S/lcb-harness/lcb_grade.py --raw "$R/wsx-$t-raw.jsonl" \
     --qids "$QM" --tag "wsx-$t" \
     --out "$R/wsx-$t-v2.json" >> "$R/chain.out" 2>&1 \
     && co "GRADED $t pass=$(grep -o '"pass": *[0-9]*' "$R/wsx-$t-v2.json" | head -1)"
}

arm V1-van-b4096 4096 42 46841
arm V2-van-free  -1   42 46842

co "CHAIN DONE"
echo "$(date +%s) CHAIN_EXIT_OK" >> "$R/chain.out"
