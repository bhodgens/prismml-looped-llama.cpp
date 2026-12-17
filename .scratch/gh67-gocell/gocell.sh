#!/bin/bash
# gh67 GO cell v2: paired tile-vs-packed tier-2 decode on borg R9700 (HIP 0 = gfx1201)
# Tree: ~/git/kvq-go-wt @ 6f20a5451 (d653e2438c lineage), FRESH build-gohip (KVQ_HIP_F16_TILES_PROVEN).
# Arms: LLAMA_KVQ_F16_TILES=1 (tiles) vs unset (packed, gate default OFF at store.cpp:1064).
# tier-2 is the default (--kvq-tier default = LLAMA_KVQ_TIER_HOST). T=1 mandatory (LLAMA_LOOPED_PASSES=1).
# Interleaved same-session, medians-of-3, greedy temp0 tg256, clean-card guard (busy + VRAM).
set -u
WT=/home/caimlas/git/kvq-go-wt
BIN=$WT/build-gohip/bin/llama-cli
OUT=$WT/cells-go
M=/home/caimlas/models/looped-omega0-socrates.gguf
P31=$WT/jobs/prompt-31k.txt
P127=$WT/jobs/prompt-127k.txt
mkdir -p "$OUT"
export HIP_VISIBLE_DEVICES=0
export LLAMA_LOOPED_PASSES=1

# clean-card guard: VRAM used <2GB AND no llama-cli process, 3 consecutive samples.
# (sysfs gpu_busy_percent is broken on this kernel; jobd foreign_policy=block already
# guarantees exclusive admission - this guard catches zombie drivers + foreign VRAM.)
wait_clean() {
  local ok=0 i v p
  for i in $(seq 1 60); do
    v=$(cat /sys/class/drm/card0/device/mem_info_vram_used 2>/dev/null || echo 999999999999)
    p=$(pgrep -cx llama-cli 2>/dev/null | tr -dc '0-9'); p=${p:-0}
    if [ "${v:-999999999999}" -lt 2000000000 ] && [ "$p" -eq 0 ]; then ok=$((ok+1)); else ok=0; fi
    if [ "$ok" -ge 3 ]; then echo "CLEAN after $i samples (vram_used=$v llama_cli=$p)"; return 0; fi
    sleep 10
  done
  echo "CLEAN-TIMEOUT (card never idle)"; return 1
}

run_arm() {
  local arm=$1 pfile=$2 ctx=$3 log=$4 rc
  wait_clean || true
  if [ "$arm" = tile ]; then export LLAMA_KVQ_F16_TILES=1; else unset LLAMA_KVQ_F16_TILES || true; fi
  timeout 7200 "$BIN" -m "$M" -f "$pfile" -c "$ctx" -ngl 999 -fa on \
    --temp 0 -n 256 --kvq -v -ngl 999 </dev/null >"$log.out" 2>"$log.log"
  rc=$?
  echo "RUN $arm ctx=$ctx rc=$rc $(basename $log)"
  grep -aoE '\[ Prompt: [0-9.]+ t/s \| Generation: [0-9.]+ t/s \]' "$log.out" | tail -1
  grep -aE 'kvq f16 tiles|store enabled|published|task.n_tokens|tile_rows|GGML_ASSERT|abort|Illegal|error' "$log.log" | tail -8
  echo "----"
}

# gate: both fixtures must exist with measured token counts (gen_prompt.py writes them)
[ -f "$P31" ]  || { echo "MISSING $P31";  exit 3; }
[ -f "$P127" ] || { echo "MISSING $P127"; exit 3; }

echo "=== depth 31K ctx 33536: tile/packed interleaved x3 ==="
for rep in 1 2 3; do
  for arm in tile packed; do
    run_arm "$arm" "$P31" 33536 "$OUT/c31k-${arm}-r${rep}"
  done
done

echo "=== depth 127K ctx 131072: tile/packed interleaved x3 ==="
for rep in 1 2 3; do
  for arm in tile packed; do
    run_arm "$arm" "$P127" 131072 "$OUT/c127k-${arm}-r${rep}"
  done
done

echo "=== optional nmse spot cell (KVQ_HIP_F16_TILES_PROVEN runtime probe) ==="
if [ -x /home/caimlas/git/kvq-gh67-wt/wmma-cal-gfx1201 ]; then
  wait_clean || true
  export LLAMA_KVQ_F16_TILES=1
  timeout 3600 "$BIN" -m "$M" -f "$P31" -c 33536 -ngl 999 -fa on \
    --temp 0 -n 8 --kvq -v -ngl 999 </dev/null >"$OUT/nmse-spot.out" 2>"$OUT/nmse-spot.log"
  echo "NMSE_SPOT_RC=$?"
  grep -aE 'store enabled|published|GGML_ASSERT|Illegal' "$OUT/nmse-spot.log" | tail -4
  unset LLAMA_KVQ_F16_TILES || true
fi

echo "PM-DONE gh67-gocell-v2"
