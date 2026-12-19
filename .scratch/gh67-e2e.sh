#!/bin/bash
# gh67 salvage e2e v2: tile-vs-packed paired arms on borg R9700 (HIP 0 = gfx1201 R9700)
# arms interleaved, medians-of-3, greedy tg256, same card, one process at a time.
set -u
WT=/home/caimlas/git/kvq-gh67-wt
BIN=$WT/build-hip/bin/llama-cli
OUT=$WT/cells-e2e
M=/home/caimlas/models/looped-omega0-socrates.gguf
mkdir -p "$OUT"
export HIP_VISIBLE_DEVICES=0
export LLAMA_LOOPED_PASSES=1

# clean-card guard: wait until card0 is idle (<5% busy, 3 consecutive samples)
wait_clean() {
  local ok=0
  for i in $(seq 1 240); do
    b=$(cat /sys/class/drm/card0/device/gpu_busy_percent 2>/dev/null || echo 100)
    if [ "${b:-100}" -lt 5 ]; then ok=$((ok+1)); else ok=0; fi
    if [ "$ok" -ge 3 ]; then echo "CLEAN after $i samples (busy=$b)"; return 0; fi
    sleep 10
  done
  echo "CLEAN-TIMEOUT (card never idle)"; return 1
}

run_arm() {
  local tag=$1 pfile=$2 ctx=$3 log=$4
  wait_clean || true
  if [ "$tag" = tile ]; then export LLAMA_KVQ_F16_TILES=1; else unset LLAMA_KVQ_F16_TILES; fi
  timeout 7200 "$BIN" -m "$M" -f "$pfile" -c "$ctx" -ngl 99 -fa on \
    --temp 0 -n 256 --kvq -st -v </dev/null >"$log.out" 2>"$log.log"
  local rc=$?
  echo "RUN $tag rc=$rc $(basename $log)"
  grep -aoE '\[ Prompt: [0-9.]+ t/s \| Generation: [0-9.]+ t/s \]' "$log.out" | tail -1
  grep -aE 'kvq f16 tiles:|published|task.n_tokens|tile_rows|GGML_ASSERT|abort' "$log.log" | tail -6
  grep -ac 'wmma' "$log.log" 2>/dev/null | xargs -I{} echo "  wmma_markers={}"
}

# staged-equivalence nmse cell first (rev-2 calibration probe, gfx1201)
wait_clean || true
"$WT/wmma-cal-gfx1201" > "$OUT/nmse-probe.log" 2>&1
echo "NMSE_PROBE_RC=$? $(grep -c PASS "$OUT/nmse-probe.log") PASS lines"
grep -E "nmse|verdict" "$OUT/nmse-probe.log" | tail -4

# depth 31K (2 chunks) then depth 127K (~15 chunks); tile/packed interleaved per rep
for rep in 1 2 3; do
  for arm in tile packed; do
    run_arm "$arm" /tmp/gh67-prompt-31k.txt 33536 "$OUT/c31k-${arm}-r${rep}"
  done
done
for rep in 1 2 3; do
  for arm in tile packed; do
    run_arm "$arm" /tmp/gh67-prompt-127k.txt 131072 "$OUT/c127k-${arm}-r${rep}"
  done
done

# the #99 rc check: one tier-2 run at -c 131072
wait_clean || true
timeout 7200 "$BIN" -m "$M" -f /tmp/gh67-prompt-127k.txt -c 131072 -ngl 99 -fa on \
  --temp 0 -n 256 --kvq --kvq-tier 2 -st -v </dev/null >"$OUT/gh99-tier2.out" 2>"$OUT/gh99-tier2.log"
echo "GH99_RC=$?"
grep -aE 'published|GGML_ASSERT|abort|\[ Prompt' "$OUT/gh99-tier2.log" | tail -3
echo "PM-DONE gh67-e2e"
