#!/usr/bin/env bash
# WS73 G3 retry (msgs-keying fix): 4 token-economics cells, idempotent.
set -uo pipefail
S=~/llm-benchmarks/scripts/ws73
R=~/llm-benchmarks/results/ws73
cell_done () { grep -q "\"tag\": \"$1\"" "$R/ws73-speed.jsonl" 2>/dev/null; }
run () {
  cell_done "$1" && { echo "$(date '+%F %T') SKIP $1" >> "$R/chain.out"; return; }
  while :; do
    L=$(awk '{print int($1)}' /proc/loadavg)
    if [ "$L" -lt 12 ]; then break; fi
    echo "$(date '+%F %T') loadgate load=$L waiting 120" >> "$R/chain.out"
    sleep 120
  done
  echo "$(date '+%F %T') CELL START $1 (g3retry)" >> "$R/chain.out"
  python3 $S/ws73_cell.py "$2" "$1" "$3" na - medium "$4" >> "$R/chain.out" 2>&1 \
    && echo "$(date '+%F %T') CELL DONE $1" >> "$R/chain.out" \
    || echo "$(date '+%F %T') CELL FAILED $1" >> "$R/chain.out"
  sleep 6
}
run G3-T1-thinkon  46709 1 on
run G3-T1-thinkoff 46710 1 off
run G3-T3-thinkon  46711 3 on
run G3-T3-thinkoff 46712 3 off
echo "$(date '+%F %T') WS73 G3RETRY DONE" >> "$R/chain.out"
