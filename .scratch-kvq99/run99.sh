#!/usr/bin/env bash
# #99 confirmation cell: llama-cli --kvq tier-2 at -c 131072 on V100 (socrates:0)
# Protocol mirrors the proven gh97 cell (gh97v100-cell.sh): -ngl 99 -fa on -st greedy.
# One job: env verify -> filler gen -> MEASURED token count -> run -> evidence markers.
set -u
export CUDA_VISIBLE_DEVICES=0
B=/home/caimlas/git/gh97v100-int/build-sm70
W=/tmp/kvq99
CLI=$B/bin/llama-cli
LOG=$W/run.log
mkdir -p "$W"

echo "=== ENV VERIFY ==="
sha256sum "$CLI" || { echo "CELL_RESULT rc=99 reason=missing_cli"; exit 99; }
git -C /home/caimlas/git/gh97v100-int log --oneline -1
df -h /home | tail -1

MODEL=/home/caimlas/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
if [ ! -f "$MODEL" ]; then
  echo "CELL_RESULT rc=98 reason=no_mtp_model"; ls /home/caimlas/models/ | head -20; exit 98
fi
echo "MODEL=$MODEL"

echo "=== FILLER GEN + MEASURE LOOP ==="
gen_filler() {
  python3 - "$1" <<'PYEOF'
import sys
lines = int(sys.argv[1])
words = ["cache","publish","tile","kernel","window","anchor","mirror","latency",
         "tensor","prefetch","ring","chunk","row","gain","stride","codec"]
out = []
i = 0
while len(out) < lines:
    i += 1
    w = [words[(i*k) % len(words)] for k in range(8)]
    out.append("doc %d: " % i + " ".join(w))
open("/tmp/kvq99/filler.txt","w").write("\n".join(out) + "\n")
PYEOF
}

measure() {
  rm -f /tmp/kvq99/tokcount.txt
  "$B/bin/llama-tokenize" -m "$MODEL" -f "$W/filler.txt" --show-count > "$W/tok.log" 2>&1 || true
  grep -aoE 'Total number of tokens: [0-9]+' "$W/tok.log" | grep -aoE '[0-9]+$'
}

TARGET_LO=120000; TARGET_HI=126000
LINES=7900
NT=""
ok=0
for attempt in 1 2 3 4 5; do
  gen_filler "$LINES"
  NT=$(measure)
  if [ -z "$NT" ]; then echo "MEASURE_FAILED attempt=$attempt"; tail -3 "$W/tok.log"; LINES=$((LINES + 100)); continue; fi
  echo "MEASURE attempt=$attempt lines=$LINES tokens=$NT"
  if [ "$NT" -ge "$TARGET_LO" ] && [ "$NT" -le "$TARGET_HI" ]; then ok=1; break; fi
  if [ "$NT" -gt 0 ]; then
    LINES=$(( (LINES * 123000 + NT/2) / NT ))
  fi
done
echo "FILLER_LINES=$LINES MEASURED_OK=$ok"
echo "MEASURED_TOKENS=$NT"

echo "=== RUN (proven gh97 protocol, -c 131072, n 64) ==="
cd "$W"
set +e
timeout 5400 "$CLI" -m "$MODEL" -f "$W/filler.txt" -ngl 99 -fa on --temp 0 -st -n 64 \
  -c 131072 -lv 4 -ctk q8_0 -ctv q8_0 --kvq --kvq-tier 2 </dev/null > "$LOG" 2>&1
rc=$?
set -e

echo "=== EVIDENCE ==="
grep -m1 -oE 'task.n_tokens = [0-9]+' "$LOG" || echo "TASK_NTOKENS_MISSING"
grep -m1 'kvq: store enabled' "$LOG" || echo "STORE_ENABLED_MISSING"
grep -m1 'kvq: published' "$LOG" || echo "PUBLISHED_MISSING"
grep -m1 'packed attn node built' "$LOG" || true
grep -m1 -E 'GGML_ASSERT|Aborted|SIGABRT|SIGSEGV|core dumped' "$LOG" || true
grep -m1 'exceeds the available context' "$LOG" || true
echo "--- generation tail ---"
tail -6 "$LOG"
STORE=$(grep -c 'kvq: store enabled' "$LOG")
PUB=$(grep -c 'kvq: published' "$LOG")
GEN=$(grep -acE 'Generation: [0-9.]+ t/s' "$LOG")
echo "CELL_RESULT rc=$rc store=$STORE pub=$PUB gentok=$GEN measured=$NT"
exit 0
