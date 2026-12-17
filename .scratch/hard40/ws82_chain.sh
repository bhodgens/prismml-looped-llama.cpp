#!/usr/bin/env bash
# WS82 HARD-tier ladder on cb8e20715 (looped-omega0, LoRA-live, T=1/T=3).
# Closes "is +5 the floor or the ceiling?" - unsaturated tier expected 25-60%.
# Clone of ws79_chain.sh. Arms (hard40, ports 4682x, seed 42):
#   F1  T=1 think-on  free (budget -1)   <- unsaturation probe, FIRST
#   F2  T=1 think-on  b4096
#   F3  T=1 think-off free
#   F4  T=3 think-on  free (LoRA-live)
#   F5  T=3 think-off free (LoRA-live)
# GATE at top: canonical GPU-own.log (Mac, /Users/caimlas/git/prismml-looped-llama.cpp/GPU-own.log)
# shows BOTH looping-ws79h OUT and looping-ws79 (lane) OUT, AND no live
# ws79/ws79h procs, AND GPU used<9000MiB AND load<12. Never kills anything.
# F1 unsaturation stop: pass >= 36/40 => tier too easy => abort chain, note,
# owner switches to hard+ contest subset. pass < 36 => ladder continues.
set -uo pipefail
S=~/llm-benchmarks/scripts
R=~/llm-benchmarks/results/ws82
G=~/bench-venv/bin/python
CLI=/home/caimlas/git/posmask-eval/build/bin/llama-cli
QM=$S/lcb-harness/hard40.json
MAC=caimlas@10.9.8.199
BOARD=/Users/caimlas/git/prismml-looped-llama.cpp/GPU-own.log
mkdir -p "$R"

co () { echo "$(date "+%F %T") $*" >> "$R/chain.out"; }

co "CHAIN START pid=$$ owner=looping-ws82 binary-commit-target=cb8e20715 tier=hard40"

for i in $(seq 1 60); do
  v=$($CLI --version 2>&1 | grep -o "commit [0-9a-f]*" | awk "{print \$2}")
  case "$v" in cb8e20715*) co "BUILD OK version line: $($CLI --version 2>&1 | head -1)"; break;; esac
  co "build wait $i: commit=$v"; sleep 10
done
v=$($CLI --version 2>&1 | grep -o "commit [0-9a-f]*" | awk "{print \$2}")
[ "${v:0:9}" = "cb8e20715" ] || { co "CHAIN ABORT: binary not cb8e20715 (got $v)"; exit 1; }

# ---- board + process gate (ws79h OUT AND ws79 OUT) ----
board_ok () {
  local blob
  # ws79-side completion evidence on-host first: DONE marker + no live cell procs
  # (pgrep on 'ws79_chain' alone is unsafe - stale launcher wrappers linger)
  grep -q "CHAIN DONE" ~/llm-benchmarks/results/ws79/chain.out 2>/dev/null || return 1
  [ -z "$(pgrep -f 'ws79_cell|ws79h_cell' | head -1)" ] || return 1
  blob=$(ssh -o ConnectTimeout=8 -o BatchMode=yes "$MAC" "cat $BOARD" 2>/dev/null)
  if [ -z "$blob" ]; then
    co "BOARD NOTE: Mac ssh failed; on-host ws79 DONE+procs-clear -> allow"
    return 0
  fi
  echo "$blob" | grep "looping-ws79h" | grep -q "| OUT" || return 1
  echo "$blob" | grep "looping-ws79 (lane)" | grep -q "| OUT" || return 1
  return 0
}

for i in $(seq 1 240); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
  load=$(cut -d" " -f1 /proc/loadavg)
  busy=$(pgrep -f 'ws79_cell|ws79h_cell' | head -1)
  foreign=$(pgrep -f "build/bin/llama-server" | head -1)
  bok=0; board_ok && bok=1
  ok=$(awk -v u="$used" -v l="$load" -v b="$busy" -v f="$foreign" -v k="$bok" "BEGIN{print (u<9000 && l<12 && b==\"\" && f==\"\" && k==1) ? 1 : 0}")
  [ "$ok" = "1" ] && { co "GATE OK used=${used}MiB load=$load board=OUT-pair procs=clear foreign=none"; break; }
  co "gate wait $i: used=${used}MiB load=$load ws79busy=${busy:-none} foreignllama=${foreign:-none} board_ok=$bok"
  sleep 300
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
load=$(cut -d" " -f1 /proc/loadavg)
busy=$(pgrep -f 'ws79_cell|ws79h_cell|ws79_chain' | head -1)
foreign=$(pgrep -f "build/bin/llama-server" | head -1)
bok=0; board_ok && bok=1
ok=$(awk -v u="$used" -v l="$load" -v b="$busy" -v f="$foreign" -v k="$bok" "BEGIN{print (u<9000 && l<12 && b==\"\" && f==\"\" && k==1) ? 1 : 0}")
[ "$ok" = "1" ] || { co "CHAIN ABORT: gate never cleared used=${used}MiB load=$load busy=${busy:-none} foreign=${foreign:-none} board_ok=$bok"; exit 1; }

grade () { # $1=tag
  [ -f "$R/ws82-$1-v2.json" ] && { co "SKIP graded $1"; return; }
  $G $S/lcb-harness/lcb_grade.py --raw "$R/ws82-$1-raw.jsonl" \
     --qids "$QM" --tag "ws82-$1" \
     --out "$R/ws82-$1-v2.json" >> "$R/chain.out" 2>&1 \
     && co "GRADED $1 pass=$(grep -o '\"pass\": *[0-9]*' "$R/ws82-$1-v2.json" | head -1)"
}

arm () { # $1=tag $2=passes $3=think $4=budget $5=port
  [ -f "$R/ws82-$1-v2.json" ] && { co "SKIP $1 (graded)"; return; }
  co "ARM START $1 passes=$2 think=$3 budget=$4 port=$5"
  python3 $S/ws82_cell.py "$5" "$1" "$2" "$3" "$4" 0 >> "$R/chain.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    co "ARM VOID/FAILED $1 rc=$rc - stopping THIS arm only, chain continues"
    return 1
  fi
  co "ARM DONE $1"
  grade "$1"
}

arm F1-T1-thinkon  1 on  -1  46820

# ---- unsaturation check (the reason F1 runs first) ----
p1=$(grep -o '"pass": *[0-9]*' "$R/ws82-F1-T1-thinkon-v2.json" 2>/dev/null | head -1 | grep -o '[0-9]*$')
if [ -z "${p1:-}" ]; then
  co "CHAIN ABORT: F1 grade missing - cannot judge tier saturation"
  exit 1
fi
if [ "$p1" -ge 36 ]; then
  co "TIER SATURATED: F1 pass=$p1/40 (>=36) - hard40 too easy for this ladder; owner to switch to hard+ contest subset. STOP."
  exit 2
fi
if [ "$p1" -gt 24 ]; then
  co "TIER OK: F1 pass=$p1/40 - below the >=36 too-easy stop; at/above the 25-60% expected band, ladder valid"
else
  co "TIER OK (low side): F1 pass=$p1/40 - below the 25-60% expected band, ladder still valid"
fi

arm F2-T1-b4096    1 on  4096 46821
arm F3-T1-thinkoff 1 off -1   46822
arm F4-T3-thinkon  3 on  -1   46823
arm F5-T3-thinkoff 3 off -1   46824

co "CHAIN DONE"
echo "$(date +%s) CHAIN_EXIT_OK" >> "$R/chain.out"
