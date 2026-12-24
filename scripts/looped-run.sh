#!/bin/sh
# looped-run.sh - print or run the exact llama-server command line for looped
# Bonsai 2.5 (loop + optional MTP) on v100 / strix / 9700. Dry-run by default.
set -u

PROGRAM=$(basename "$0")
usage() {
    cat <<EOF
usage: $PROGRAM --platform v100|strix|9700 --T 1|2|3 [--mtp on|off]
               [--kv f16|q8_0] [--nomtp-for-prefill] --model PATH [--exec]

  --T N                   looped passes via LLAMA_LOOPED_PASSES (hard cap 3 on ternary)
  --mtp on|off            on: --spec-type draft-mtp (head ships only in looped GGUFs)
  --kv f16|q8_0           q8_0 KV: -ctk q8_0 -ctv q8_0 (measured -47 pct KV, Metal speed
                          ~free; CUDA verification pending)
  --nomtp-for-prefill     force --mtp off: MTP costs 9.6-14 pct prefill on
                          long-prompt short-answer workloads
  --exec                  run the command instead of printing it
Env overrides: LLAMA_SERVER (binary), PORT (default 8080), CTX_SIZE (default 4096),
GPU_TAG (v100 device ordinal or UUID; default = nvidia-smi V100 probe)
EOF
    exit 1
}

platform=""
T=""
mtp="on"
kv="f16"
model=""
do_exec=0

while [ $# -gt 0 ]; do
    case "$1" in
        --platform) platform="${2:-}"; shift 2 ;;
        --T)        T="${2:-}";         shift 2 ;;
        --mtp)      mtp="${2:-}";       shift 2 ;;
        --kv)       kv="${2:-}";        shift 2 ;;
        --nomtp-for-prefill) mtp="off"; shift ;;
        --model)    model="${2:-}";     shift 2 ;;
        --exec)     do_exec=1;          shift ;;
        -h|--help)  usage ;;
        *) echo "$PROGRAM: unknown arg: $1" >&2; usage ;;
    esac
done

case "$platform" in v100|strix|9700) ;; *) echo "$PROGRAM: --platform must be v100|strix|9700" >&2; exit 1 ;; esac
case "$T"         in 1|2|3)          ;; *) echo "$PROGRAM: --T must be 1|2|3" >&2;         exit 1 ;; esac
case "$mtp"       in on|off)         ;; *) echo "$PROGRAM: --mtp must be on|off" >&2       exit 1 ;; esac
case "$kv"        in f16|q8_0)       ;; *) echo "$PROGRAM: --kv must be f16|q8_0" >&2      exit 1 ;; esac
[ -n "$model" ] || { echo "$PROGRAM: --model is required" >&2; exit 1; }

# Default binaries per platform (convention paths - confirm the binary actually
# contains the looped model before use; see docs/looped-deployment.md section 7)
case "$platform" in
    v100)  LLAMA_SERVER="${LLAMA_SERVER:-$HOME/git/looped-v100/build/bin/llama-server}" ;;
    strix) LLAMA_SERVER="${LLAMA_SERVER:-$HOME/git/looped-amd/repo/build/bin/llama-server}" ;;
    9700)  LLAMA_SERVER="${LLAMA_SERVER:-$HOME/git/looped-amd/repo/build/bin/llama-server}" ;;
esac
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-4096}"

# Device pinning. Borg mapping is unchanged: hip:0 = R9700 (gfx1201), hip:1 =
# Strix iGPU (gfx1151); the R9700 is usually VRAM-blocked by tenants; see
# docs/looped-deployment.md. Socrates ordinals moved in the 2026-12 reboot
# (GPU 0 is now an RTX 3090, the V100 is GPU 1), so the v100 arm resolves its
# device by probe instead of a blind ordinal: GPU_TAG=<n|UUID> wins, else one
# nvidia-smi query, else hard fail naming the expected model.
resolve_v100() {
    if [ -n "${GPU_TAG:-}" ]; then printf '%s' "$GPU_TAG"; return 0; fi
    _smi=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null) ||
        { echo "$PROGRAM: GPU_TAG unset and nvidia-smi unavailable; cannot locate the V100" >&2; exit 1; }
    _idx=$(printf '%s\n' "$_smi" | awk -F', ' 'tolower($2) ~ /v100/ {print $1; exit}')
    [ -n "$_idx" ] || { echo "$PROGRAM: no V100 found by nvidia-smi (expected Tesla V100); set GPU_TAG=<ordinal|UUID>" >&2; exit 1; }
    printf '%s' "$_idx"
}
V100_DEV=""
[ "$platform" = v100 ] && { V100_DEV=$(resolve_v100) || exit 1; }
case "$platform" in
    strix) DEVENV="HIP_VISIBLE_DEVICES=1 " ;;
    9700)  DEVENV="HIP_VISIBLE_DEVICES=0 " ;;
    v100)  DEVENV="CUDA_VISIBLE_DEVICES=$V100_DEV " ;;
esac
[ "$platform" = v100 ] || DEVENV="env $DEVENV"

# -ngl 999 always: loop expansion makes 113 slots; -ngl 99 leaves 14 on CPU (~11x
# slower). Warn-only since 75a5beae6 and only at verbose log level, so never trust it.
cmd="${DEVENV}LLAMA_LOOPED_PASSES=$T $LLAMA_SERVER --model $model -ngl 999"

# Interim flash-attn policy: V100 T>=2 stays off until WS32 lands the CUDA wall fix.
if [ "$platform" = v100 ] && [ "$T" -ge 2 ]; then
    cmd="$cmd --flash-attn off"   # interim: revisit with --flash-attn on after WS32
else
    cmd="$cmd --flash-attn on"
fi

if [ "$mtp" = on ]; then
    cmd="$cmd --spec-type draft-mtp"
    case "$platform" in
        strix|9700) echo "$PROGRAM: note: MTP is a net -20 pct loss on HIP today (PT planar is CUDA-only)" >&2 ;;
    esac
fi

if [ "$kv" = q8_0 ]; then
    cmd="$cmd -ctk q8_0 -ctv q8_0"
fi

cmd="$cmd -c $CTX_SIZE --host 0.0.0.0 --port $PORT --jinja"

if [ "$do_exec" -eq 1 ]; then
    echo "+ $cmd" >&2
    eval "$cmd"
else
    echo "$cmd"
fi
