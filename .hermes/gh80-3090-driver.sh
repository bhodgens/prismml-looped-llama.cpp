#!/usr/bin/env bash
# gh80 3090 lane: q8/t1/t2 decode+pp cells on socrates:0 (RTX 3090 sm_86)
# Protocol mirrors gh80-pinned-cells.md: llama-cli -f prompt, -c 33000, -fa on,
# temp 0, -st, -n 256, 3 reps, arms interleaved per rep (q8 -> t1 -> t2).
# One llama-cli invocation per (arm, rep); prompt eval time doubles as the pp cell.
set -u
HOSTGUARD=$(hostname -s)
[ "$HOSTGUARD" = "socrates" ] || { echo WRONG_HOST_ABORT; exit 42; }

BIN=$HOME/git/gh80-3090/src/build-86/bin
export LD_LIBRARY_PATH=$BIN
export CUDA_VISIBLE_DEVICES=GPU-c8eb5cfd-aeaa-bc4a-019f-ba9eef491125   # 3090, pinned by UUID
export LLAMA_LOOPED_PASSES=1
export LLAMA_KVQ_F16_TILES=0   # CA-72 finding: tiles-ON publish aborts on CUDA (buffer not set); tiles are CUDA-dead-weight, 3060 protocol ran them OFF
MODEL=$HOME/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
PROMPT=/tmp/gh80-30k-prompt.txt
OUT=/tmp/gh80-3090
mkdir -p $OUT

echo "== gh80-3090 cell start $(date -u +%FT%TZ) build_sha=$(git -C $HOME/git/gh80-3090/src log --oneline -1)" > $OUT/result.txt
sha256sum $BIN/llama-cli >> $OUT/result.txt
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader >> $OUT/result.txt

ARMS="q8 t1 t2"
for r in 1 2 3; do
  for arm in $ARMS; do
    case "$arm" in
      q8) EXTRA="-ctk q8_0 -ctv q8_0" ;;
      t1) EXTRA="--kvq --kvq-tier 1" ;;
      t2) EXTRA="--kvq --kvq-tier 2" ;;
    esac
    LOG=$OUT/${arm}-${r}.log
    echo "== rep $r arm $arm start $(date -u +%FT%TZ)" >> $LOG
    $BIN/llama-cli -m $MODEL -f $PROMPT \
      -c 33000 -n 256 -ngl 99 -fa on --temp 0 -st -lv 4 \
      -p "" --no-conversation $EXTRA \
      > $OUT/${arm}-${r}.out 2>&1
    RC=$?
    TGS=$(grep "eval time" $OUT/${arm}-${r}.out | tail -1)
    PP=$(grep "prompt eval time" $OUT/${arm}-${r}.out | tail -1)
    NTOK=$(grep -m1 "n_tokens" $OUT/${arm}-${r}.out | tail -1)
    PUB=$(grep -E "published|n_coarse|chunks_fit|packed attn node" $OUT/${arm}-${r}.out | sort | uniq -c | head -6)
    EN=$(grep -m2 "store enabled" $OUT/${arm}-${r}.out | head -1)
    echo "REP arm=$arm rep=$r rc=$RC | $TGS | $PP | $NTOK" >> $OUT/result.txt
    echo "  act: $EN" >> $OUT/result.txt
    echo "$PUB" >> $OUT/result.txt
  done
done
echo "== gh80-3090 cells end $(date -u +%FT%TZ)" >> $OUT/result.txt
echo ALLDONE
