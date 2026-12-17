#!/usr/bin/env bash
# WS73 chain (GPU0, serial): staged-MTP anomaly triage (fa-on A/B +
# acceptance), draft_n tau sweep T=3, thinking token-economics (medium40).
# Idempotent: skips cells whose jsonl line exists. Ports 467xx.
set -uo pipefail
S=~/llm-benchmarks/scripts/ws73
R=~/llm-benchmarks/results/ws73
mkdir -p "$R"
G=~/bench-venv/bin/python

loadgate () {
  while :; do
    L=$(awk '{print int($1)}' /proc/loadavg)
    if [ "$L" -lt 12 ]; then break; fi
    echo "$(date '+%F %T') loadgate load=$L waiting 120" >> "$R/chain.out"
    sleep 120
  done
}

cell_done () { grep -q "\"tag\": \"$1\"" "$R/ws73-speed.jsonl" 2>/dev/null; }

cell () { # tag T staged nmax mode think port
  cell_done "$1" && { echo "$(date '+%F %T') SKIP $1" >> "$R/chain.out"; return; }
  loadgate
  echo "$(date '+%F %T') CELL START $1 T=$2 staged=$3 nmax=$4 mode=$5 think=$6" >> "$R/chain.out"
  python3 $S/ws73_cell.py "$7" "$1" "$2" "$3" "$4" "$5" "$6" >> "$R/chain.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "$(date '+%F %T') CELL FAILED $1 rc=$rc - continuing" >> "$R/chain.out"
    return 1
  fi
  if [ "$5" = "speed" ]; then
    $G $S/../ws35_curve.py --json "$R/ws73-$1-curve.json" \
       "$R/ws73-$1-server.log" > "$R/ws73-$1-curve.out" 2>&1 \
      && echo "$(date '+%F %T') CURVE OK $1" >> "$R/chain.out"
    $G $S/ws73_accept.py "$R/ws73-$1-server.log" \
      >> "$R/ws73-accept.jsonl" 2>/dev/null \
      && echo "$(date '+%F %T') ACCEPT OK $1" >> "$R/chain.out"
  fi
  echo "$(date '+%F %T') CELL DONE $1" >> "$R/chain.out"
  sleep 6
}

echo "$(date '+%F %T') ws73 chain launched; GPU0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)MiB" >> "$R/chain.out"

# stale-guard: ws63/ws64 or any of our servers still on GPU0?
while pgrep -f 'ws63_chain.sh|ws64_chain.sh|ws63_cell.py|ws64_cell.py' >/dev/null; do
  echo "$(date '+%F %T') prior chain alive, sleeping 300" >> "$R/chain.out"
  sleep 300
done

# GROUP 1: fa-on staged vs legacy A/B (tg128 x3 medians + 1024 curve acceptance)
cell G1-T2-staged 2 on 3 speed na 46701
cell G1-T2-legacy 2 off 3 speed na 46702
cell G1-T3-staged 3 on 3 speed na 46703
cell G1-T3-legacy 3 off 3 speed na 46704

# GROUP 2: tau sweep T=3 (nmax 3 = G1-T3-* arms above)
cell G2-T3-legacy-n2 3 off 2 speed na 46705
cell G2-T3-legacy-n5 3 off 5 speed na 46706
cell G2-T3-staged-n2 3 on 2 speed na 46707
cell G2-T3-staged-n5 3 on 5 speed na 46708

# GROUP 3: thinking vs non-thinking token economics (T=1/T=3, mtp off,
# legacy env pinned, tg256 x 40 medium40 prompts)
cell G3-T1-thinkon 1 na - medium on 46709
cell G3-T1-thinkoff 1 na - medium off 46710
cell G3-T3-thinkon 3 na - medium on 46711
cell G3-T3-thinkoff 3 na - medium off 46712

# acceptance summary over ws64 fa-off logs too (side-by-side cause evidence)
for f in ~/llm-benchmarks/results/ws64/ws64-T2-staged-server.log \
         ~/llm-benchmarks/results/ws64/ws64-T2-legacy-server.log \
         ~/llm-benchmarks/results/ws64/ws64-T3-staged-server.log \
         ~/llm-benchmarks/results/ws64/ws64-T3-legacy-server.log; do
  $G $S/ws73_accept.py "$f" >> "$R/ws73-accept-faoff.jsonl" 2>/dev/null
done

echo "$(date '+%F %T') WS73 CHAIN DONE" >> "$R/chain.out"
