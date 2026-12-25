# Looped Bonsai 2.5 - Per-Platform Deployment Runbook

Scope: running looped Bonsai 2.5 (loop depth T=1/2/3 + optional MTP spec decode) on
three targets: socrates V100 (CUDA), borg Strix Halo iGPU (HIP, gfx1151), borg R9700
(HIP, gfx1201). Companion script: `scripts/looped-run.sh` (dry-run by default, `--exec`
to run); its output lines are the commands in the tables below.

Sources of truth: `loopedqwen-next-steps.md` (repo root), `/Users/caimlas/loopedqwen-amd-build.md`,
`/Users/caimlas/loopedqwen-amd-feasibility.md`, `docs/looped-qwen35-spec.md`.
Status (updated 2026-12-03, post-WS32/WS37): the CUDA T>=2 wall is root-caused to the
flash-attention kernel path and fixed by launch-flag policy (`--flash-attn off`, section 0.3);
CUDA quality parity with Metal is measured (15/20 every depth, FA off, no MTP). Ship state
pre-WS40: **V100 = T=2, `--flash-attn off`, NO MTP** (15/20 at 47.0 t/s, zero-risk). T=2 + MTP
(63.1 t/s) is conditional on the WS40 cross-request cascade fix; T=3 + MTP is dead until then.
T=1 + MTP remains the fallback on the old flags. This doc is the operational layer, not the
quality verdict.
Caveat (issue #19): FIXED, merged 8deeeddc5 (2026-12-07) - the loop LoRAs are now applied.
/20 quality rows in this runbook are adapter-null and SUPERSEDED: the current quality truth
is the n=75 tables (ws59 adapter-null control, flat 69/70/69/68; ws62 LoRA-live ladder,
T=1 70 / T=2 72 / T=3 72 vs LoRA-off anchors 68-70, easy tier saturated at 96%, medium-40
(ws63) running for significance). Ship config is now LoRA-live; the escape hatch is
`LLAMA_LOOPED_DISABLE_LORA=1` (kill-switch, bit-identity gate passed at n=75, ws62 W1 vs W2:
0/75 flips). Proof line at `-v` load time: `loop lora: core=96 coda=72 gated=yes
disabled_env=<0|1>`. Speed/decode
numbers are unaffected (the LoRA path was absent from all timing baselines too).

---

## 0. Flags and traps that apply to every platform

### 0.1 -ngl 999, never -ngl 99

Loop expansion lifts the logical layer/slot count above the base block count: the 27B
family runs **113 cache slots** (112 base + MTP slot). `-ngl 99` (copied verbatim from the
old stock service unit) leaves **14 slots on CPU and runs roughly 11x slower**, silently.
Always pass `-ngl 999` (or any value >= 113).

Why it stayed invisible: the loader warning added in commit `75a5beae6` prints both
numbers when `-ngl` is short, but it only surfaces under verbose logging (`-v` /
`--verbose`). Without `-v` a short `-ngl` is still a silent 11x tax. Never rely on the
warning; put 999 in every command and unit file.

### 0.2 T is an environment knob, not a CLI flag

Depth is selected with `LLAMA_LOOPED_PASSES=<T>` at process start. The binary logs
`looped graph passes = N` at load - **grep for it**; if it is missing or wrong, the
process is not running the config you think. Ternary weights are hard-capped at T=3
(`src/models/qwen35-looped.cpp`, `looped_clamp_passes` with the ternary clamp).

The LoRA gain (issue #2 O3) is `LLAMA_LOOPED_LORA_GAIN=<float>` with per-family
overrides `LLAMA_LOOPED_LORA_GAIN_CORE` / `_CODA` (default 1.0 = shipped scale
alpha/eff_rank; read per graph build). T=1 is gain-invariant by construction - the
gate test asserts bit-identity across a {0.5, 2.0} sweep at T=1.

### 0.3 Flash-attn: CONFIRMED policy on V100 (WS32 root cause closed)

**`--flash-attn off` is REQUIRED on V100 for T>=2.** WS32 root-caused the CUDA-only T>=2
token-repetition wall: it is the CUDA fused flash-attention kernel path, not the model. The
same FA kernels dispatch at T=1/2/3 (VEC/TILE/MMA_F16), so loop depth itself amplifies their
rounding through the pass-to-pass feedback; a walling request additionally poisons server
state for subsequent requests (pos-0 '3'-streams through the looped per-pass slots). With
`-fa off`, quality is 15/20 at T=2 and T=3 with 0 (and 2 residual model-level) walls -
parity with Metal - at **zero measurable throughput cost** (46.45 vs 46.67 tg t/s in the
LCB matrix). T=1 is unaffected and keeps `--flash-attn on` (64/64 token-identity gate PASS
vs stock, 1/20 wall). Metal (M2 Ultra) FA path does not exhibit this; `--flash-attn on`
stands on Metal.

**Activation is now logged, not assumed (issue #16).** The `flash_attn = enabled` context line
reflects the REQUEST only. When a node falls back to the dense mul_mat path despite `-fa on`
(today: any layer whose attention carries a KQ bias - FA has no bias support), llama logs
`flash-attn requested but not used for layer N ... see issue #16` once. Activation-gated harnesses
that count FLASH_ATTN_EXT nodes should also grep that warning: its absence plus the node count is
the activation proof.

> **WARNING - do NOT combine `--flash-attn off` with `--spec-type draft-mtp` at T=3 until
> the WS40 fix lands.** Measured (WS32 ship matrix): T=3 -fa off + MTP gives a catastrophic
> **cross-request wall-contamination cascade - 2/20 pass**: after one request walls mid-gen,
> every following request walls from position 0 with identical '3'-streams. This is a
> second, non-NaN contamination vector that survives the earlier pending_h fixes
> (cad1d84e6, 6f7c80c2c); fix in progress (WS40). T=2 + MTP under -fa off is *tolerable*
> but degraded: 12/20 with 6 late-onset walls (char pos ~4400-7100). **`-fa off` + MTP OFF
> is clean everywhere (15/20 at T=2, 0 walls)** - that is the zero-risk ship cell today.
> Candidate alternate combo under validation: `GGML_CUDA_BATCH_INVARIANT=1` + `-fa on`
> (routes decode/verify through the batch-invariant VEC kernel, keeps prefill on MMA);
> wall-free on the 8-prompt repro set, n=20+MTP matrix pending.

### 0.3b MTP + FA-off interaction (added with WS32)

| cell (CUDA, greedy, n=20 LCB) | pass | walls | verdict |
|---|---|---|---|
| T=2 -fa off, no MTP | 15/20 | 0 | SHIP NOW: 47.0 t/s, zero risk |
| T=2 -fa off + MTP | 12/20 | 6 late-onset | CONDITIONAL on WS40: 63.1 t/s |
| T=3 -fa off, no MTP | 15/20 | 2 residual | clean 38.2 t/s cell |
| T=3 -fa off + MTP | 2/20 | pos-0 cascade | DO NOT SHIP (WS40) |
| T=1 -fa on + MTP | 15/20 | ~0 | safe on old flags, 81.0 t/s |

### 0.4 Prefill workloads: turn MTP off

MTP costs prefill throughput: measured **-9.6 pct** (stock + vendor head) and **-10.2 pct**
(looped T=1 + transplanted) on a 2587-token prompt; looping itself costs another 4.7 pct
against vanilla. For long-prompt, short-answer workloads MTP is a net loss: **do not pass
`--spec-type draft-mtp`** (`scripts/looped-run.sh --nomtp-for-prefill` enforces this).
Measure your own prompt-to-answer ratio before enabling MTP; it only pays on
short-prompt, long-decode traffic. On HIP (Strix/9700) MTP is a net **-20 pct loss today**
regardless of workload shape, because batched drafting lands on the AoS vec_dot without
the CUDA-only PT planar fast path - keep it off on AMD by default.

### 0.5 KV quantization when memory-constrained

`-ctk q8_0 -ctv q8_0` measured **-47 pct KV with ~0 speed cost on Metal**. **CUDA
verified on the V100 (WS41, 2026-12-02, T=2 -c 8192 1745-tok greedy): KV buffer
928.00 -> 493.00 MiB (-46.9 pct), same as Metal. But two CUDA-specific costs:
(a) quantized V requires `-fa on` (hard error with `-fa off`: "quantized V cache
requires flash_attn to be enabled"), so q8_0 KV cannot ride the current
`-fa off` ship cell - it inherits the FA-on wall caveat. **K-only fallback
VERIFIED (WS42, same session as f16 controls): `-ctk q8_0` with V f16 runs fine
under `-fa off` (no FA requirement - the constraint is on V only). KV 928.00 ->
710.50 MiB (-23.4 pct), decode 46.15 -> 44.88 t/s (-2.7 pct), with MTP 66.90 ->
65.23 t/s and acceptance 0.543 -> 0.548 (no drop), 512-token greedy outputs
identical to f16. Usable memory fallback that keeps the ship cell.** (b) speed is
not free here: decode 46.34 -> 44.84 t/s (-3.2 pct) without MTP, and with MTP
acceptance drops 0.503 -> 0.459 (-0.044, inside the 0.05 gate but real), net
63.84 -> 59.00 t/s (-7.6 pct) - MTP still wins (1.32x). Quality: all 3 greedy
spot prompts diverged vs f16 at paraphrase level, but CUDA greedy is not even
rerun-deterministic in this build, so text equality is not a usable gate.
Headroom: T=3 -c 32768 KV = 3712 MiB f16 vs 1972 MiB q8_0 (both load; q8_0
matters at -c 65536+ or co-tenant pressure - pass `--fit off`, auto-fit refuses
the allocation). Also note `--fit off` is required whenever the resident GPU
daemons leave <16 GB free. On Strix the
118 GB GTT window makes the loop-expansion KV budget trivial, so q8_0 KV matters mainly
on the V100's 16/32 GB card and the R9700's 32 GB.

### 0.6 Model files: canonical and do-not-use

Use (all carry the fixed 15-tensor MTP head):

| file | bytes | role |
|---|---|---|
| `looped-omega0-socrates.gguf` | 7,938,482,208 | canonical base, 15-tensor head |
| `looped-omega0-vendorhead.gguf` | 6,478,667,808 | vendor head transplanted (best acceptance: 0.548 vs our 0.434) |
| `looped-omega0-mtphead-fix-f32.gguf` | 7,938,482,208 | head fix verified: 1548/1548 tensors identical to canonical, 66/66 KVs |
| `looped-omega0-mtphead-fix-q4.gguf` | 6,478,667,808 | Q4_0 head, costs 0.36 acceptance points |

Known locations (verified by read-only ssh, 2026-12-02):
- socrates: `/home/caimlas/models/looped-omega0-{socrates,vendorhead,mtphead-fix-f32,mtphead-fix-q4}.gguf`
  (plus the do-not-use files below, same directory)
- borg: `~/models/looped-omega0-socrates.gguf` and `~/models/looped-omega0-vendorhead.gguf`

DO NOT USE:

| file | why |
|---|---|
| `looped-omega0.gguf` (Mac copy) | stale: 14 head tensors, decorrelated head |
| `looped-omega0-mtphead-f32.gguf` (no "fix") | broken norms, 4.4 acceptance points low |
| `looped-omega0-mtphead-q4.gguf` (no "fix") | same defect, Q4 storage |

Rule: **the MTP head only ships in the looped GGUFs** - the stock
`Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` has zero `nextn` tensors and MTP fails to init
("failed to create MTP context"). Always run
`python3 tools/loopedqwen-convert/check_head.py <file>` before trusting a GGUF; it
exits non-zero on a 14-tensor or decorrelated head.

---

## 1. socrates V100 (CUDA)

Build: compile the `looped-qwen35` branch with `-DGGML_CUDA=ON`. NOTE (observed
2026-12-02, read-only ssh): the existing `~/git/llama.cpp-prismml` build on socrates is
branch `prism` and its `llama-server` binary contains **no looped strings**. That does
NOT apply to the looped repo: `~/git/bhodgens-llama.cpp/build-cuda/bin/llama-cli` is a
current `looped-qwen35`/`ws1-mtp-map` CUDA build (verified 2026-12-02: contains
`llama_model_qwen35_looped` symbols and runs `looped graph passes = N`). Use that path
for all commands below. Never touch the RTX 3060 (GPU 2 since the 2026-12 reboot) per
standing GPU-window etiquette. Pin the device by MODEL, not ordinal: the same reboot
moved the V100 from GPU 0 to GPU 1 (GPU 0 is now an RTX 3090), so a blind
`CUDA_VISIBLE_DEVICES=0` silently lands on the wrong card. Resolve it once per shell:

```
SOCRATES_GPU=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | \
  awk -F', ' 'tolower($2) ~ /v100/ {print $1; exit}')
```

or force it with `SOCRATES_GPU=<ordinal|UUID>` (repo scripts accept this, and
`scripts/looped-run.sh` also accepts `GPU_TAG`).

Command lines (policy corrected 2026-12-09: rms-guard (c867e0fd5) + reuse fix (2afb5102a)
retired the -fa-off mandate at T>=2 - ws55 re-gate T=3+MTP with -fa on + BATCH_INVARIANT =
17/20, 0 pos-0 poisons, 92/92 crash-arm clean; the WS40 cascade condition is CLOSED (issues
#1/#5/#6 resolved). Ship = -fa on + MTP everywhere at this table; MTP LEGACY route default
(issue #37 CLOSED by ws81: STAGED=1 and STAGED=2 both fail the ship-model tau bar -
legacy post-norm + trained block is final; LLAMA_MTP_STAGED env deprecated); n_max: 2 on V100 (ws73), 3 on AMD (ws78); add `-ctk q8_0 -ctv q8_0` when
KV-bound. RECOMMENDED CODING DEFAULT (ws79, validated): T=1 with --reasoning-budget 4096 -
medium-40 37/40 vs 28 free-think (+9/0, p=0.0039; seed-43 replicate 36/40), easy-75 73/75
no regression; mean output tokens 4819->3309 on medium (-31%), easy arm mean 1002. Hard tier (ws82 interim): budget ties free-thinking (net 0) - safe there too; do NOT default enable_thinking=false (net -4 on hard, p=0.42, 21 fail_exec - hard problems need the derivation; think-off stays a latency-only opt-in):

```
# resolve the V100 by model first (see the pinning note above); then:
# T=1 + coding default --reasoning-budget 4096 (add it to any pass count for coding traffic)
# (FA stays ON here; MTP pays: 81.0 t/s vs 61.8 MTP-off)
env CUDA_VISIBLE_DEVICES="$SOCRATES_GPU" LLAMA_LOOPED_PASSES=1 \
  llama-server --model /home/caimlas/models/looped-omega0-vendorhead.gguf --reasoning-budget 4096 \
  -ngl 999 --flash-attn on --spec-type draft-mtp -c 4096 --host 0.0.0.0 --port 8080 --jinja

# T=2 SHIP (-fa on + MTP, 63.1 t/s V100, 72/75 ws62):
env CUDA_VISIBLE_DEVICES="$SOCRATES_GPU" GGML_CUDA_BATCH_INVARIANT=1 LLAMA_LOOPED_PASSES=2 \
  llama-server --model /home/caimlas/models/looped-omega0-vendorhead.gguf \
  -ngl 999 --flash-attn on --spec-type draft-mtp --spec-draft-n-max 2 \
  --spec-draft-n-min 0 --spec-draft-p-min 0.1 -c 4096 --host 0.0.0.0 --port 8080 --jinja

# T=3 SHIP (-fa on + MTP, 52.7 t/s V100 / 57.0 R9700, 72/75 ws62):
env CUDA_VISIBLE_DEVICES="$SOCRATES_GPU" GGML_CUDA_BATCH_INVARIANT=1 LLAMA_LOOPED_PASSES=3 \
  llama-server --model /home/caimlas/models/looped-omega0-vendorhead.gguf \
  -ngl 999 --flash-attn on --spec-type draft-mtp --spec-draft-n-max 2 \
  --spec-draft-n-min 0 --spec-draft-p-min 0.1 -c 4096 --host 0.0.0.0 --port 8080 --jinja
# (AMD: drop GGML_CUDA_BATCH_INVARIANT, set --spec-draft-n-max 3 - ws78: nmax=3 wins +13%
#  tg on R9700; T=3+MTP there = 57.0 t/s cli = speed-free vs 57.2 vanilla.)

# EXPERIMENTAL alternate combo (restores FA prefill throughput without the wall):
# GGML_CUDA_BATCH_INVARIANT=1 + -fa on. Wall-free on the 8-prompt repro set; the
# n=20 + MTP validation is pending -- treat as experimental, not a ship default.
env CUDA_VISIBLE_DEVICES="$SOCRATES_GPU" GGML_CUDA_BATCH_INVARIANT=1 LLAMA_LOOPED_PASSES=2 \
  llama-server --model /home/caimlas/models/looped-omega0-vendorhead.gguf \
  -ngl 999 --flash-attn on -c 4096 --host 0.0.0.0 --port 8080 --jinja
```

Reference decode speeds (256-token greedy, fixed prompt, median of 3, clean GPU, FINAL
CUDA ladder under the FA policy - `ws32-speed-ladder.jsonl`): T=1 (-fa on) 61.8 off /
81.0 on t/s (1.31x), T=2 (-fa off) 47.0 / 63.1 (1.34x), T=3 (-fa off) 38.2 / 52.7 (1.38x).
The previous 105.2/77.2/67.6 headline was FA-on at all depths in a different session and is
superseded for T>=2. Quality under the policy (n=20 LCB, no MTP): 15/20, 15/20, 15/20 (Metal
reference 15/14/17). Per extra pass costs ~3.3-3.4 ms GPU kernel time of required fused
ternary matvec work (section 1.3). Acceptance: transplanted vendor head 0.548, our converted
head 0.434, vendor reference 0.678-0.731.

### 1.1 The old stock systemd unit and its -ngl 99 trap

The live unit `/etc/systemd/system/bonsai25-ptq1-v100.service` (stock serving, read-only
inspected 2026-12-02) launches the stock `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` with
`--gpu-layers 99 --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --ctx-size
1048576 --parallel 4`. For stock that is harmless (112 layers, 99 offloads most). **Copied
into a looped service it is the 11x CPU-fallback trap of section 0.1.**

Corrected looped unit - TEXT ONLY in this doc. **Do not install or edit anything on
socrates from this runbook**; land it deliberately with the WS40 fix / post-WS32 matrix.

```ini
# /etc/systemd/system/bonsai25-looped-v100.service  (proposal - NOT installed)
[Unit]
Description=Looped Bonsai 2.5 27B (T=1 + MTP) on V100 CUDA, looped-qwen35 build
After=network-online.target

[Service]
Type=simple
User=caimlas
# MUST be the Tesla V100's ordinal. Verify with nvidia-smi before install:
# after the 2026-12 socrates reboot the V100 is GPU 1 (GPU 0 = RTX 3090,
# GPU 2 = RTX 3060). systemd cannot probe, so re-check on every host change.
Environment=CUDA_VISIBLE_DEVICES=1
Environment=LLAMA_LOOPED_PASSES=1
ExecStart=/home/caimlas/git/looped-v100/build/bin/llama-server \
  --model /home/caimlas/models/looped-omega0-vendorhead.gguf \
  --flash-attn on \
  --gpu-layers 999 \
  --spec-type draft-mtp \
  --ctx-size 4096 \
  --parallel 1 \
  --host 0.0.0.0 \
  --port 8083 \
  --jinja \
  --alias bonsai-2.5-looped \
  -v \
  -n -1
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Unit notes: `--gpu-layers 999` (section 0.1); `-v` kept ON so the 75a5beae6 short-`-ngl`
warning is actually visible in the journal (drop it only once you are sure); T comes from
the env var, so changing depth never means touching ExecStart; for T>=2 flip
`--flash-attn` to `off` (confirmed policy, section 0.3) and keep MTP OFF until WS40 lands;
add `-ctk q8_0 -ctv q8_0` for
KV pressure once CUDA verification of q8_0 KV completes (section 0.5); the stock unit's
q4_0 KV + 1M ctx + parallel-4 choices were sized for stock serving, not looped - re-size
before shipping.

### 1.2 V100 verification checklist

1. `python3 tools/loopedqwen-convert/check_head.py <gguf>` -> 15 head tensors,
   correlation ~1.0 against `model-mtp.safetensors`, exit 0.
2. Build and run the config gate: `test-looped-config` (58 checks, registered in
   `tests/CMakeLists.txt`; catches the mixer bug class). All pass.
3. Launch, then in the log confirm BOTH: `looped graph passes = <T>` and the offload
   line shows 114/114 (or 113-slot-equivalent) layers on GPU, none on CPU.
4. T=1 byte-identity probe (T=1 is adapter-invariant, logit delta 0.00000, so looped T=1
   must reproduce the stock trunk token stream):

```
# looped T=1, greedy, fixed prompt, 24 tokens
env CUDA_VISIBLE_DEVICES="$SOCRATES_GPU" LLAMA_LOOPED_PASSES=1 llama-cli \
  --model /home/caimlas/models/looped-omega0-vendorhead.gguf -ngl 999 \
  --flash-attn off --temp 0 -p "The capital of France is" -n 24
# vs stock trunk same prompt; compare token streams (use -verbose prompt tokens
# or diff the outputs). Any divergence at T=1 = engine bug, not model behavior.
```

5. MTP acceptance: read it from **slot `print_timing`** output, cross-checked against the
   JSON draft counts. Do NOT use the `statistics` line - it overcounts on this arch (same
   run printed 25/61 and 42/61 there).
6. Measurement hygiene (from next-steps): discard a warm-up request (cold first request
   drafts the prompt region, ~70 extra draft tokens at ~1 pt lower acceptance), take
   median of 5, and measure paired configs in ONE session - two sessions nine minutes
   apart produced a phantom 18 pct gap. Do not steer greedy decoding by "varying" the
   prompt with trailing digits (suffix "1" gave 0.56 acceptance, "2"-"5" gave 0.84).

### 1.3 Decode-path facts (WS33 + WS37 - closed with evidence, no code change)

The per-pass speed cost on V100 is FINAL and not a fixable routing inefficiency:

- **Decode never pays a dequant round trip.** Exact per-token kernel windows (nsys, windows
  segmented by the per-token logits DtoH memcpy) show ZERO `dequantize_block_ptq1_0` or
  cutlass `Kernel2` calls in decode at stock T=1 or looped T=2/T=3. Every decode matmul -
  including MTP verify at 2-8 columns - runs the fused PTQ1_0 vec kernels
  (`mul_mat_vec_q` via `vec_dot_ptq1_0_q8_1` + the PT planar switch). The old "82% of kernel
  time is the dequant->f16->GEMM round trip" figure was a **prefill-window misattribution**:
  the PTQ1_0 MMQ tile path is Turing-gated (`turing_mma_available`, cc>=750), so on sm_70 only
  **prefill** (batch > 8) falls to dequant + cuBLAS. That costs pp (55-82 t/s), not decode tg.
- **Per extra pass = required matvec work:** +84 fused ternary `mul_mat_vec_q` launches
  (16 loop-core layers x 5 trunk projections), +3.3-3.4 ms GPU busy/token, near the bandwidth
  floor (~0.55-0.8 GB PTQ1_0 reads/pass at ~200 GB/s for the 1-col vec geometry), plus
  ~0.6 ms activation-quant/fwht/rms and ~1-1.5 ms chunk-launch/sync overhead. The f32
  overlay (mixer/gate/LoRA) ops contribute only ~0.3 ms/pass.
- **Graphs are banked:** looped decode runs as captured CUDA graph replays (zero instantiates
  in decode); graphs ON vs OFF differs by +0.8-2.5%, and the earlier "43% launch gaps" premise
  was host starvation under a co-tenant + nsys attribution artifact.
- Remaining CUDA speed levers are out of scope for ops: a Volta PTQ1_0 MMQ tile kernel
  (prefill only) and 1-col vec bandwidth tuning (~1.5-2 ms/pass theoretical headroom).
  The MTP multiplier (1.31-1.38x at the shipped settings) IS the speed story.
- Levers measured and rejected: forcing PT-planar at 1 col (`GGML_CUDA_BATCH_INVARIANT=1`
  routing) is speed-neutral/slightly negative (T2 21.7 vs 22.1 t/s paired) - its interest is
  the FA-wall workaround (section 0.3), not speed; f32->f16 overlays save <=0.3 ms/pass and
  risk the T=1 byte-identity gate.

---

## 2. borg Strix Halo iGPU (HIP, gfx1151)

Build (verified working 2026-12-02, zero source changes): tree at
`~/git/looped-amd/repo` on borg, configured with:

```
cmake -B build -G Ninja -DGGML_HIP=ON -DGGML_CUDA=OFF \
  -DGPU_TARGETS="gfx1151;gfx1201" -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CURL=OFF -DGGML_OPENMP=ON
```

Pin the iGPU explicitly: `HIP_VISIBLE_DEVICES=1` (hip:0 is the R9700). Do not use
`llama-bench -t 0` on this fork+ROCm combo (asserts at ggml-cpu.c:3473); pass explicit threads.

Command lines (MTP OFF by default on AMD - net -20 pct, section 0.4):

```
# T=1 (27.4-27.9 t/s)
env HIP_VISIBLE_DEVICES=1 LLAMA_LOOPED_PASSES=1 \
  ~/git/looped-amd/repo/build/bin/llama-server --model ~/models/looped-omega0-vendorhead.gguf \
  -ngl 999 --flash-attn on -c 4096 --host 0.0.0.0 --port 8080 --jinja

# T=2 (21.3 t/s)
env HIP_VISIBLE_DEVICES=1 LLAMA_LOOPED_PASSES=2 \
  ~/git/looped-amd/repo/build/bin/llama-server --model ~/models/looped-omega0-vendorhead.gguf \
  -ngl 999 --flash-attn on -c 4096 --host 0.0.0.0 --port 8080 --jinja

# T=3 (17.7 t/s)
env HIP_VISIBLE_DEVICES=1 LLAMA_LOOPED_PASSES=3 \
  ~/git/looped-amd/repo/build/bin/llama-server --model ~/models/looped-omega0-vendorhead.gguf \
  -ngl 999 --flash-attn on -c 4096 --host 0.0.0.0 --port 8080 --jinja
```

If you must test MTP here (acceptance is healthy at 0.583, it just does not pay): add
`--spec-type draft-mtp`. KV stays f16 by default - the 118 GB GTT window makes q8_0 KV
unnecessary unless Strata/other tenants squeeze the pool.

Memory discipline (borg is a shared tenant box, ~113/124 GB committed at last check):
check `MemAvailable` before every launch and abort below ~8 GB; never restart or signal
other tenants' processes (Strata, the PrismML b12232 server).

### 2.1 Strix verification checklist

1. `check_head.py` on the GGUF (same rule as V100; the file was scp'd, verify size 6,478,667,808).
2. CPU-vs-GPU correctness gate (the mandated pattern on this box): greedy temp 0,
   `-ngl 0 -t 8` vs `-ngl 999 -fa 1` + `HIP_VISIBLE_DEVICES=1`, same 24-token prompt -
   stock was token-identical, looped T=1 text-identical at last gate run.
3. Kernel unit tests on the HIP build: `test-ptq1_0-cuda-dot` and
   `test-ptq1_0-element-map` - both PASS on this build (LOGIC EXACT / 0 mismatches).
4. Log: `looped graph passes = <T>`, offload 114/114, exit 0, zero NaN token strings.
5. MTP acceptance (if enabled) from slot `print_timing`, not the statistics line.
6. Long-context prefill caveat: the hipBLAS fp16-dequant fallback (mmq.cu:573) has an
   open accuracy question at scale - run `llama-perplexity` before trusting long pp on
   AMD (not yet done; the 8-token and 512-token gates agreed clean).

---

## 3. borg R9700 (HIP, gfx1201)

Same binary as section 2 (fat `gfx1151;gfx1201` build). Pin `HIP_VISIBLE_DEVICES=0`.

**Window policy (blocking):** the R9700's 32 GB dedicated VRAM is currently ~33.4/34.2 GB
held by Strata + the PrismML server (KFD pids). A native `-ngl 999` load fails with
`cudaMalloc failed: out of memory` on the 5.4-5.9 GB weights buffer.
`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` loads but crawls (1.8 pp / 1.2 tg t/s - 23x slower
than Strix) because it spills into the same oversubscribed DDR pool. **R9700 numbers
require a maintenance window where Strata/server release VRAM; none exists yet.** Until
then, treat Strix as the AMD ship target.

Command lines (identical shape to Strix, different pin; only run inside a confirmed
maintenance window):

```
env HIP_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=<1|2|3> \
  ~/git/looped-amd/repo/build/bin/llama-server --model ~/models/looped-omega0-vendorhead.gguf \
  -ngl 999 --flash-attn on -c 4096 --host 0.0.0.0 --port 8080 --jinja
```

Code correctness on gfx1201 is already established: all ptq1_0 MUL_MAT cases and both
unit tests pass on the R9700. Known secondary item: one flaky pq2_0 MUL_MAT accuracy
FAIL on gfx1201 (fork-only format, not used by our models) - worth an upstream report,
not a blocker.

### 3.1 R9700 verification checklist

Same six steps as Strix (section 2.1) plus: re-read `rocm-smi` memory usage immediately
before launch and abort unless >= 8 GB VRAM is actually free - capacity state changes on
this box between minutes, and yesterday's numbers are not today's.

---

## 4. scripts/looped-run.sh quick reference

```
scripts/looped-run.sh --platform v100  --T 2 --mtp on  --model /home/caimlas/models/looped-omega0-vendorhead.gguf
scripts/looped-run.sh --platform strix --T 1 --mtp off --model ~/models/looped-omega0-vendorhead.gguf
scripts/looped-run.sh --platform strix --T 1 --nomtp-for-prefill --kv q8_0 --model ~/models/looped-omega0-socrates.gguf
scripts/looped-run.sh --platform 9700  --T 3 --exec    # maintenance window only
```

Default is dry-run (prints the command). `--exec` runs it. Env overrides:
`LLAMA_SERVER`, `PORT` (8080), `CTX_SIZE` (4096), `GPU_TAG` (v100 device ordinal
or UUID; without it the v100 arm probes nvidia-smi for a Tesla V100 and hard
fails if none is found - the 2026-12 socrates reboot moved ordinals). The
script bakes in: `-ngl 999`
always; `--flash-attn off` on v100 T>=2 (confirmed policy, section 0.3); the
device pin per card (borg HIP ordinals unchanged: strix = HIP 1, 9700 = HIP 0;
v100 = probe or `GPU_TAG`); the AMD MTP-loss warning on stderr; `--nomtp-for-prefill`
forcing MTP off.

---

## 5. Open items this runbook must absorb from in-flight agents

- **MTP + FA-off cascade (WS40):** the cross-request wall-contamination vector at
  `-fa off` + `draft-mtp` (T=3: 2/20 pos-0 cascade; T=2: 6/20 late walls) is the top open
  quality bug. When the fix lands: re-run the T=2/T=3 + MTP n=20 cells, flip the section
  0.3/0.3b WARNING to resolved, and make T=2 + MTP (63.1 t/s) the headline CUDA config.
  Trace hint from WS32: what MTP step state crosses the request boundary at T>=2 (mixer/gate
  workspace slot state; rs_rollback snapshot depth `n_rs_seq=3` vs T*span KV planes).
- **FA-on revival (BATCH_INVARIANT):** `GGML_CUDA_BATCH_INVARIANT=1` + `-fa on` was wall-free
  on the 8-prompt repro set; the n=20 + MTP matrix (~35 min) decides whether FA can stay on
  for T>=2, restoring prefill throughput (T2-noFA pp was 390 vs 412 t/s). If clean, section 0.3
  becomes "FA on + BATCH_INVARIANT" and the -fa off requirement can be relaxed.
- **Residual cells:** T=3 -fa off no-MTP has 2 residual walls (model-level repeats) and one
  borderline acceptance window (0.396 vs the 0.40 gate, long_2, content jitter) - characterize
  vs Metal same prompt before shipping T=3 at all.
- **PT-planar ratios:** the MTP-net-loss claim on HIP (-20 pct) and the prefill 35 pct-of-
  V100 figure are pre-port numbers; if the PT planar/SOA HIP port (2-5 day item) lands,
  sections 2-3 need fresh paired MTP on/off and pp tables.
- **q8_0 KV CUDA number:** DONE (WS41, 2026-12-02): measured -46.9 pct KV
  (928 -> 493 MiB at T=2 -c 8192), decode -3.2 pct, MTP acceptance -0.044 (gate
  pass) / -7.6 pct t/s, and the hard constraint that quantized V requires `-fa on`
  on CUDA. Section 0.5 updated. Open follow-up: K-only (`-ctk q8_0 -ctv f16`) cell
  for the `-fa off` ship row, and the unit-default decision (recommend: not default
  until the FA wall fix lands, since q8_0 KV forces FA-on).
- **R9700 window policy:** section 3's "maintenance window required" should become a
  standing scheduling rule (or be retired if Strata moves); first real R9700 native bench
  replaces the Strix proxy numbers.

---

## 6. posmask: position-derived attention mask (WS52-WS55, plans/posmask)

posmask replaces the materialized kq_mask tensor on the flash-attention path with an
in-kernel visibility predicate derived from KV/query positions (kpos/qpos int32 buffers,
4 B/cell instead of ~16 KiB/token of mask fill + H2D). It is a representation change, not
a math change: greedy token streams are identical to the dense-mask path except at
near-tie positions described by the C5 tolerance rule (master.md Contract Amendments) -
single-tile contexts are bitwise identical; multi-tile flips are accumulation-order
noise at or below the dense fa-on/fa-off kernel-swap band.

Activation (all must hold, per graph build; log line `posmask on/off[: reason]` at `-v`):

- `--flash-attn on` (the FA path only; `-fa off` is untouched dense math)
- backend capability C2: CUDA true, HIP true (gfx1201 + gfx1151 verified), CPU/Metal/Vulkan false
- causal attention, single sequence (`n_seq_max == 1`), no alibi, standard or no SWA
  (SWA layers get n_window = n_swa; full layers unbounded)
- M-RoPE models (including the qwen35 ship files): eligible for TEXT-ONLY sessions
  (C6: dims 0/1/2 all-equal); the first vision span latches the cache dense for its
  lifetime - vision models/spans run the dense mask, always correct, never mixed
- op-level probe C3b: a node shape the CUDA kernel dispatch declines (head sizes with
  mask-coupled routes, quantized K/V) silently falls back to the dense mask per node
- kill-switch env: `LLAMA_ATTN_POS_MASK_DISABLE=1` forces the dense path. The check is
  getenv-presence based: setting it to `0` STILL disables. unset = enabled.
- graph reuse: posmask inputs resolve the per-decode memory context by role + cache
  identity (ws53 fix, 2afb5102a); a mismatch rebuilds the graph instead of dereferencing.

Window semantics (contract C1): `visible(q,k) = kpos[k] != INT32_MAX && 0 <= qpos[q]-kpos[k] < n_window`.

Default state (post-ws55, 2026-12-05): posmask ships ON by default on CUDA and HIP
builds. Every measured gate is green on the fixed binary; declined shapes and any host
can force dense via the env var. Metal/CPU are unaffected (dense path unchanged).

Gate status (2026-12-05, looped-qwen35 @ 5e76c7e72, report loopedqwen-ws55-regate.md):
- crash arm (posmask + MTP + BI + reuse): 92/92 clean (pre-fix baseline 4/94 segfaults)
- paired perf V100 ship model: tg128 -0.11 %, tg256 +0.14 %, pp -0.5 to -1.6 % (true kernel
  cost; the earlier -15 % tg tax was the reuse bug, now closed)
- graph reuse proof: 119 reused = dense 119 (pre-fix: 0)
- parity: all ship configs byte-identical off-vs-on incl. the three previously-crashed
  cells; one HIP near-tie flip 30x under the C5 bar
- WS47 combo: 17/20 (bar 13±1), fail set == ws47's, 0 pos-0 poisons; server tg median
  48.1 t/s (reuse recovery visible)
- buffer win: CUDA compute -7.97 MiB and host -7.97 MiB at -c 8192 (kq_mask off graph),
  verified on V100 and Strix


## 7. kvq: two-tier compressed deep-context KV (plan/kvq, issue #9)

### 7.1 What it is

kvq replaces the K/V of the 16 full-attention layers (the other 48 of 64 layers are
Gated DeltaNet with no per-token KV, src/models/qwen35.cpp:19-23) with a metric-weighted
K2V1 compressed representation: about 2-bit keys and 1-bit values (per-chunk codec
tables, packed code rows) resident in VRAM, plus an exact Q8_0 mirror of every row in
pinned host RAM, an N-2 layer lookahead prefetch, a 4096-row resident LRU (4 pinned
attention sinks), and fused code-domain attention (GGML_OP_KVQ_ATTN,
ggml/include/ggml.h:616). The codec is the JetBrains two-tier KV cache ported from the
vendor snapshot; attribution in NOTICE and per-file provenance headers.

DEFAULT OFF. Opt-in only via `--kvq`. It never changes existing outputs when the flag is
absent: with no flag the graph builds zero kvq nodes and the byte-identity gate
(scripts/kvq-parity.sh cell P4) holds.

Scope honesty (issue #9's "500K on 16 GB" claim, shrunk to the true version): kvq touches
the attention minority (16/64 layers), so the cache win is about 20x on those layers
(device codes+tables ~1.57 GiB vs ~16 GiB f16-KV per slot at 256K/T=1, CA-9 memo s2),
NOT 4x on the whole cache. Host pages at 256K/T=1 are ~10.07 GiB pinned RAM.

### 7.2 Ship-mode table (all defaults from src/llama-kvq-params.h:12-31)

| flag/env | default | meaning |
|---|---|---|
| `--kvq` | OFF | enable the two-tier mode; implies `-ctk q8_0 -ctv q8_0` and `--flash-attn on` (common/arg.cpp:2498-2511) |
| `--kvq-tier` | 2 (host) | 1 = VRAM-only, 2 = host mirror in pinned RAM; default stays 2 (src/llama-context.cpp:4756). (2026-12-08, CA-32) the store wiring landed (2602a0ec8) and tier-1 (VRAM) now ENGAGES on HIP via the SIMT seam post-CA-29 rewire: tier1 == tier2 == dense byte-identical outputs on gfx1201/gfx1151 (sha 011be94058c5); leaf 07 ship cells may choose either tier on HIP. The mma/WMMA fast path stays NVIDIA-only |
| `--kvq-resident-cap` | 4096 | VRAM resident LRU rows |
| `--kvq-bits-k` / `--kvq-bits-v` | 2 / 1 | K2V1 default bit budgets |
| `--kvq-lead` | 2 | N-2 lookahead depth in chunks (T=1 assumption) |
| `LLAMA_KVQ_DISABLE=<any>` | unset | kill switch -> full dense/f16 path, zero kvq nodes (src/llama-graph.cpp:87-90; getenv-presence, so `=0` STILL disables) |
| `LLAMA_KVQ_DENSE_FALLBACK=<any>` | unset | gh #66/#71 escape hatch: in ring mode the store otherwise overrides the posmask gate so the packed node runs (llama-graph.cpp:3348-3349); setting this restores the dense q8_0 FA path - bit-exact vs stock q8 (verified in the campaign). getenv-presence, so `=0` still disables |
| `LLAMA_KVQ_FORCE_NP=<any>` | unset | gh #73: `--kvq` clamps `-np` to 1 (single-stream contract OQ4); setting this keeps `-np N` (common/common.cpp:1462-1466). Eligibility then refuses multi-seq, so inference stays dense via OQ4 - bit-exact vs stock q8. getenv-presence |
| `LLAMA_KVQ_SYNC_PUBLISH=<any>` | unset | gh #64 opt-out: the chunk fit runs on the worker thread by default now (async handoff, src/llama-kvq-store.cpp:1965); unpublished rows ride the precise tail window until the next poll's join. Setting this restores the old inline fit on the poll thread (the decode-thread stall at chunk boundaries) |
| `LLAMA_KVQ_PREFILL_SYNC=<any>` | unset | gh #126 opt-out: the prefill path publishes its chunks through the same gh #64 worker handoff by default (`prefill_poll_async`, non-blocking); unpublished rows ride the precise tail window. Setting this routes prefill_poll_async per-call to the old blocking `prefill_poll` body, but `publish_chunks` itself stays worker-async, so the pre-gh#64 blocking-prefill baseline is NOT restored (multi-chunk fit batches still land outside prefill); the env controls the decode-median shape only (basis: 2026-12-24 ladder pipeline BENCH-VERDICT addendum). getenv-presence |
| `LLAMA_KVQ_ARC=1` | unset | graded HOT/WARM residency (v1): opt-in; unset = today's placement exactly (identity); chunk-granular ghost state + score-then-LRU victims + admission hysteresis; D4 (COLD-CODES) and D5 (COLD-ROWS) not built in v1; owner gates SC1 (decode >= 39.6 tok/s) / SC2 (prefill unregressed) / SC4 (identity) before any default-on ruling. getenv-presence |
| `LLAMA_KVQ_FIT_THREADS=<N>` | unset | gh #64 test knob: fit fan width; 0/unset = auto (one thread per unit up to hw concurrency), 1 = the old serial fit path (src/llama-kvq-store.h:433) |
| `LLAMA_KVQ_FIT_PROFILE=<any>` | unset | gh #64 test knob: prints the per-phase fit histogram (src/llama-kvq-store.cpp:1846) |
| `LLAMA_KVQ_UP_REPEAT=<k>` | unset (=1) | test knob: repeats every base upload k times to emulate a slower bus (src/llama-kvq-store.cpp:535) |
| `LLAMA_KVQ_TEST_GEOM=<crow,prefetch_n,cap>` | unset | test knob: shrinks the coarse geometry so a tiny fixture can cross chunk boundaries; unit/e2e cells only (src/llama-kvq-store.cpp:79) |
| chunk rows | 8192 | rows per codec chunk (`--kvq` has no CLI override; cparam `kvq_chunk_rows`) |
| pinned sinks | 4 | `kvq_n_sink` rows never evicted |
| (2026-12-08) quality status | - | band pending owner ruling - DO NOT cite any kvq quality number except this 32K table (the CA-30 32K sim row in 7.4) |

### 7.3 Eligibility matrix (contract C4; predicate at src/llama-graph.cpp:74-125)

kvq engages ONLY when ALL hold; every ineligible case takes today's dense cache path,
byte-identical:

| condition | check site | notes |
|---|---|---|
| `--kvq` flag on | llama-graph.cpp:77-80 | default-off doctrine |
| `LLAMA_KVQ_DISABLE` unset | llama-graph.cpp:87-90 | presence-based |
| tier | llama-graph.cpp:82-85 | (2026-12-08, CA-32) both tiers graph-reachable since the store wiring landed (2602a0ec8); tier 1 (VRAM) engages on HIP via the SIMT seam, tier 2 remains the default. UPDATE (2026-12-10, gh #62): first live ship-geometry enablement dead-waits on R9700 (hang, fix lane running) - the CA-32 byte-identity was an n_coarse=0 smoke, NOT two-tier e2e proof |
| flash attention on | llama-graph.cpp:92-94 | `--kvq` implies `-fa on` |
| posmask OFF (CA-2 ruling, 2026-12-08, CA-32) | llama-graph.cpp:3326 (`!use_posmask` term) | SHIP MODE IS POSMASK-OFF-ONLY: with posmask ON (the default on CUDA builds) the kvq packed branch structurally never executes - the graph yields at llama-graph.cpp:3326. posmask OFF + `-fa on` engages packed nodes on both gfx targets, bitwise deterministic runs. `LLAMA_ATTN_POS_MASK_DISABLE=1` in kvq-parity.sh is now the RULING, not a caveat. Future kvq+posmask coexistence needs a C1 op-schema change (the kvq op has no kpos/qpos operand; posmask NULLs the FA mask, ggml.c:5714-5718, while kvq kernels read only their own mask slot, kvq-coarse-sm70.cu:188) - recorded, not scheduled |
| causal attention | llama-graph.cpp:96-98 | |
| `n_seq_max == 1` | llama-graph.cpp:100-103 | hard-refuse multi-seq (OQ4); no `--parallel` |
| loop passes == 1 (explicit env, or now the default) | llama-graph.cpp:105-108 + qwen35-looped.cpp:660-667 | T>=2 + `--kvq` logs `kvq refused, loop passes = N` and takes the dense path (leaf 05 NOT-NOW ruling, plans/kvq/05-decision.md). (2026-12-24) default depth used to silently refuse: with `LLAMA_LOOPED_PASSES` unset the looped graph ran T=cfg.count, so `--kvq` fell back to dense; the default T selection is now 1 (plans/kvq-no-loop leaf 02), so default depth is kvq-eligible with no loop knob |
| head_dim in {128, 256} | llama-graph.cpp:110-114 | vendor CUDA constraint |
| non-CPU device | llama-graph.cpp:117-120 | CPU serves the reference forward in tests only |
| `ggml_backend_dev_supports_kvq_attn(dev)` | llama-graph.cpp:122-124 (decl ggml-backend.h:205) | (2026-12-08, CA-26/27/32) all kernel legs have landed and are verified: CUDA sm_80+ path (02a, commit 665c2fef3), V100 SIMT path (02b, commit f74e4ffd8), HIP SIMT path (06, commits e0057f9cf + fc54ece69 + 7ac6f0d37). Kernel verification rows: F4 executed on real Ampere (RTX 3060 sm_86, 15 cases nmse 9.33e-08..7.25e-07, 30/30 bitwise); F5 green on V100 (17 cases nmse 9.3e-08..7.3e-07, 30/30 bitwise + page identity); F9 green on BOTH gfx targets (nmse<=7.3e-07, 30/30 bitwise) |
| MTP/spec-verify kv-only paths | GGML_ASSERT refusals, src/models/qwen35.cpp:841-842 and :1249-1250 | kvq refuses the MTP store path and the MTP chain decode path |
| Strix (gfx1151, unified memory) | leaf 06 rule | host tier is DOWNGRADED there (the "host mirror" is the same LPDDR5x - no PCIe win); VRAM tier informational |
| eval graphs (cb_eval backup sched) | src/llama-kvq-params.h:5-8, llama-graph.cpp:3313-3315 | no copy callback registered, kvq triggers never fire - documented caveat |

OOM/degrade path: pinned-RAM budget is printed at store enable
(src/llama-kvq-store.cpp:860-871); allocation failures log and degrade
host->VRAM->dense, never crash (store.cpp:819-845).

### 7.4 Measured numbers

PERF MATRIX: still NONE for end-to-end rows. Every cell in the perf matrix (scripts/kvq-perf.sh:
hosts x {32K, 128K, 256K} x {off, q8, kvq-vram, kvq-host}, paired same-session, medians of 3,
dual-instrument empty-cache vs fill-then-decode rows, WS51 harness labels) is
ORCHESTRATOR-LAUNCHED. The 32K decode row is RECORDED WHATEVER IT SHOWS: near-zero or negative
vs q8 is the honest expected result (fit/scratch overhead; #9's success bar is decode ratio
kvq-best/q8 >= 1.15 at ctx >= 131072 on R9700, V100 informative only per CA-19).

QUALITY BAND (2026-12-08, CA-30/31/33 + owner ruling): status =
**band pending owner ruling - DO NOT cite any kvq quality number except this 32K table**

| cell | KLD (bar <= 0.005) | top-1 (bar >= 0.99, frozen C5b) | flips | max pre-flip margin (bar <= 12.0) | verdict |
|---|---|---|---|---|---|
| whole-model 32K sim, first REAL (CA-30) | 0.004235 PASS | 0.9840 (525 flips; 88% margin-under-1 near-ties) | 525 | 11.60 PASS | frozen bar top-1 >= 0.99 MISSED by 1.6 pts; STOP branch (< 0.90) NOT met |
| q8_0-vs-f16 floor, same harness (context) | 0.000760 | 0.9969 | 102 / 32768 | 11.60 | reference |

Owner ruling 2026-12-08: HOLD pending the 128K floor + sim cells on the fast harness
(range-based sim IO, 3.0x, e2d0ec6ae, CA-33; full-table ETA 2026-12-09 evening). Citation
trap: socrates sim32c/compare32C.txt prints 'gate: PASS' from a placeholder-threshold run -
the frozen-bars verdict is GATE FAIL at top-1; cite ~/kvq-audit/c5b-evidence.md (CA-31
bundle), not that file.

H2D BANDWIDTH, MEASURED (2026-12-07, CA-28; replaces the assumed ~22 GB/s everywhere in
this doc): R9700 (PCIe, hip:0, tenant resident) 7.2 GB/s; Strix (unified, hip:1) 79.2 GB/s.
Consequence: prefetch overlap headroom on the R9700 bar host is ~2x, not ~6x - host-tier
pipelining claims must cite 7.2 GB/s for R9700 cells, never the old estimate. Measured-conditions
values (single-stream staging, one tenant resident; D2H not probed - H2D is the prefetch direction).

KERNEL VERIFICATION (2026-12-08, CA-26/27/32; leaves 02a/02b/06 all REVIEWED + COMMITTED):
| leg | host | result |
|---|---|---|
| F4, sm_80+ vendor CUDA path | RTX 3060 sm_86 (socrates) | 15 cases nmse 9.33e-08..7.25e-07 (bar 2e-5), 30/30 bitwise, 30/30 shuffled-page, LSE/TOPK/streams green |
| F5, V100 SIMT | socrates V100 | green, nmse <= 7.3e-07, bitwise (2 determinism bugs found + fixed, CA-27) |
| F9, HIP SIMT | borg gfx1201 + gfx1151 | green BOTH targets, nmse <= 7.3e-07, 30/30 bitwise |

W1 STOCK BASELINE (2026-12-10, R9700, build b12424, STOCK decode no-MTP, labeled rows):
R9700 tg128 15.21 +-0.05 t/s (r5) @load 3.1; pp2048 346.76 +-1.11 t/s (r3).

POST-FIX PARITY (2026-12-12): tg128 llama-bench q8 56.02 +-0.11 t/s | kvq tier-2
55.80 t/s (0.996x) | kvq tier-1 55.68 t/s (r3, build b12553). kvq now within 0.4 pct
of the q8 baseline at tg128.

FLEET NOTE (CA-25): findings-s3's premise "no Ampere+ GPU in the fleet" was WRONG - socrates
has a third GPU, RTX 3060 12GB (sm_86). It serves correctness cells only; the 11.9 GB VRAM
cannot hold deep-context cells, so the perf bar stays on borg R9700 per #9.

Current tree state for honesty: leaves 00T/01/03/04/02a/02b/06 + the T=1 store integration
(2602a0ec8) have landed; the only gate blocking hardware perf/ship cells is the band owner
ruling above (HOLD), not missing code.

### 7.5 kvq upstream/rebase surface (R4; facts: /Users/caimlas/kvq-audit/rebase-surface.md, 2026-12-05, CA-15)

- kvq -> looped-qwen35: 3 conflicts, 1 hunk each (docs/looped-deployment.md,
  plans/kvq/master.md, src/models/qwen35-looped.cpp), measured 2026-12-11 on
  looped-qwen35 5519195a6 vs plan/kvq 769305bcc. The looped tip is now 69 commits past
  the merge base and none of them add kvq symbols. Resolution: take the plan side for
  master.md and qwen35-looped.cpp, keep the newer posmask gate block here and append
  the kvq section. Supersedes the earlier "0 expected conflicts" line.
- kvq -> upstream/prism directly: that is a FULL FORK MERGE, not a kvq rebase (the fork
  is 70 commits ahead of upstream's merge-base, ~25 shared files diverged; the posmask
  fattn.cu hook against upstream's 17-commits-per-60-days edit history is the expensive
  hunk). Do NOT attempt inside this tree.
- Active collision watchlist (re-run the rev-list census before any real merge):
  ggml-backend.cpp / ggml-backend-impl.h - upstream f53b886b1 (2026-12-03) added a
  266-line batched tensor copy API in exactly leaf 04's copy-callback-early
  neighborhood: PRIMARY risk; ggml-cuda.cu - 3 commits since merge-base, upstream
  reshaping the dispatch area, verify the device-interface table slot survives;
  fattn.cu - 0 commits since merge-base but the densest 60-day history, re-check first
  if the merge is late.
- Upstream refs were ~1 day stale at analysis; FETCH immediately before any real rebase
  (upstream cadence ~daily).
- Protocol: throwaway merge on a scratch branch in the primary checkout, run the
  Integration gate subset (default-off identity + WS47 combo + `ctest -R kvq|posmask`),
  discard the branch, THEN decide.

### 7.6 Revisit conditions (from plans/kvq/05-decision.md, leaf 05 CLOSED NOT-NOW)

The looped T>=2 replay-safe prefetch is ruled NOT-NOW (2026-12-06). kvq ships T=1-only;
T>=2 + `--kvq` refuses with a log line. ANY one of these five triggers fires a wave-2
leaf 05b:

1. RECALL INSTRUMENT LANDS AND PASSES: scripts/kvq-lookahead-recall.sh exists (leaf 07;
   distribution-proxy implementation, lower bound of true row recall - row-level recall
   needs the GGML_KVQ_SCORE dumps once 02a lands) and on T=2/T=3 dumps at 128K shows
   per-pass recall@1024 >= 0.9 for BOTH pass1 and pass2 at lead=2.
2. SHIP DEMAND MATERIALIZES: a concrete product request for T>=2 + `--kvq` serving at
   >= 128K ctx (the only regime where the 1.15x bar and the VRAM win coexist).
3. REAL PIPELINING COST EXISTS: leaf 04's timeline counters + a replay-vs-T1 paired
   sweep measure prefetch pipelining cost < 30% of step time at T>=2. (The H2D figure this
   trigger used to defer - assumed ~22 GB/s - was MEASURED 2026-12-07 (CA-28): R9700
   7.2 GB/s, Strix 79.2 GB/s; see 7.4. The R9700 number makes overlap headroom ~2x, not
   ~6x, so this trigger stands stronger than written.)
4. LEAD-1 VARIANT SHOWS THE RECALL CLIFF GONE: pass-boundary recall failing at lead=2
   but a lead=1 (or same-pass-trigger) variant clearing 0.9 per pass shrinks the
   state-machine cost (lead window halves) and re-prices the redesign.
5. HOST-TIER HARDWARE CHANGE: any discrete-GPU host change (PCIe gen5 or CXL-attached
   host tier) moving the s3 bandwidth by > 2x.

Gate tooling: `scripts/kvq-parity.sh` (band + identity cells; exit 0/1/2/3 with
stop-recommendation on top-1 < 0.90 at 128K), `scripts/kvq-perf.sh` (matrix + bar),
`scripts/kvq-lookahead-recall.sh` (trigger 1). WS47 regression cell (Integration step 7:
13/20 +-1 adopted, NOT posmask's +-0, CA-17 item 4) and the LCB n=20 executed-test cell
(step 9: identical ~126K filler preamble both arms + per-request activation proof +
saturation screening, CA-17 item 3) run from the same evidence dirs under
~/git/kvq-eval/ on the hosts.

### 7.7 Dials reference + shipped config + sweep plan (issue #79)

Every knob that changes kvq behavior, one row per dial. "Ship status" labels:
**proven** (default-off identity + band or parity evidence on the ruling config),
**band-re-arm-required** (works, but any ship claim needs the C5b band re-run for
that config first - owner gate), **research** (no ship path, evidence sim-only or
placeholder thresholds).

#### 7.7.1 Dial table

| dial | CLI / env | values | default | measured effect | interactions | ship status |
|---|---|---|---|---|---|---|
| mode enable | `--kvq` / `LLAMA_ARG_KVQ` | flag | OFF | default-off doctrine: absent flag = zero kvq nodes, byte-identical (parity cell P4) | implies `-ctk q8_0 -ctv q8_0` and `-fa on` (arg.cpp:2498-2511) | proven (identity) |
| tier | `--kvq-tier N` / `LLAMA_ARG_KVQ_TIER` | 1 (VRAM) / 2 (host) | 2 | tier-1 = capacity mode: q8 parity at shallow-mid ctx + VRAM win; tier-2 depth cost is the #66/#67/#110 line | tier-1 never engages below ~131K on 12 GB cards (gh80: 4096 resident slots < 8192-row chunks, chunks_fit=0, dense no-op at 31K/65K); Strix host tier is same-LPDDR5x (downgraded, leaf 06) | tier-1 proven (capacity); tier-2 band-re-arm-required |
| K bits | `--kvq-bits-k N\|auto` / `LLAMA_ARG_KVQ_BITS_K` | 1..8, or `auto` (#83 branch) | 2 | THE quality lever at fixed kernels: sealkv A/B + #71 re-gate show 2/1 fails band + adversarial-text degeneration, 4/4 generates clean; effective bits per chunk-8192 b/v: base 1.794, +BMS 2.048, +sink 2.548 (tables 0.263 = biggest single lever) | in auto mode the explicit value is the CAP (floor 2bK/1bV); interacts with resident-cap (bigger tables = more VRAM per resident row) | band-re-arm-required |
| V bits | `--kvq-bits-v N\|auto` / `LLAMA_ARG_KVQ_BITS_V` | 1..8, or `auto` (#83 branch) | 1 | see K bits; V rides the same effective-bits accounting | in auto mode the explicit value is the CAP (floor 1bV) | band-re-arm-required |
| resident cap | `--kvq-resident-cap N` / `LLAMA_ARG_KVQ_RESIDENT_CAP` | rows | 4096 | more q8 rows in VRAM = less coarse-scan load = faster AND closer to q8, VRAM linear; ALSO the engagement floor: cap < 8192 means no chunk ever fits resident (gh80 dense no-op) | gates tier-1 engagement at shallow ctx on 12 GB cards; trades against bits (table VRAM per row) | proven (mechanism); swept value pending #67/#110 |
| lookahead | `--kvq-lead N` / `LLAMA_ARG_KVQ_LEAD` | chunks | 2 | N-2 lookahead; lead window = recall vs state-machine cost | T=1 assumption; lead=1 halves the window but recall cliff unproven (leaf 05 trigger 4) | proven at 2 (default); other values research |
| sinks | (no CLI; `kvq_n_sink`) | rows | 4 | pinned attention-sink rows never evicted | sink-exact(128) is a sim-only shaping lever (2.548 b/v effective); live CLI form does not exist | proven at 4; sink-exact research |
| chunk rows | (no CLI; `kvq_chunk_rows`) | rows | 8192 | frozen by leaf 01 from C2; the engagement granularity | resident-cap must be >= chunk rows for any packed-path engagement | frozen |
| BMS-K | sim harness only: `--bms 16` (test-kvq-fidelity), `--bms-v 0` to keep V legacy | dim count | off in ship binaries | effective bits 1.794 -> 2.048 b/v; BMS-on-V is net-negative (ruled OFF in every fair cell) | sim shaping lever; interacts with sink/window-exact | research (sim-only) |
| RHT / window-exact / v-writeback | sim harness only: `--rht`, `--window 256`, `--v-writeback 0/1` | - | off | shaping cell D/E levers (issue #27 sweep); no live CLI | sim-only, pairs with BMS rows | research (sim-only) |
| kill switch | `LLAMA_KVQ_DISABLE=<any>` | presence | unset | full dense/f16 path, zero kvq nodes; presence-based (`=0` STILL disables) | overrides everything, emergency-only | proven |
| dense fallback | `LLAMA_KVQ_DENSE_FALLBACK` | presence | unset | restores the old dense numerics of the q8-identical path (llama-graph.cpp:3574-3577) | none at ship defaults | proven |
| fit threads | `LLAMA_KVQ_FIT_THREADS=N` | 0 = auto | 0 | fit fan width, perf-only, codes unchanged | none (determinism-safe) | proven |
| N-parallel guard | `LLAMA_KVQ_FORCE_NP=1` | presence | unset | keeps n_parallel=N instead of forcing 1 -> stays dense (OQ4 refusal escape) | multi-seq is hard-refused anyway | proven |

Feature-branch dials (UNMERGED, no ship status until they land + band re-arm):

| dial | branch | CLI / env | values | default | effect | ship status |
|---|---|---|---|---|---|---|
| adaptive bits L1 (#81) | feat/kvq-adaptive-bits @ 84da33df9 | `LLAMA_KVQ_ADAPTIVE=<presence>` + per-class rates | rates 0.0..x fractions of base bits | OFF; on = all rates 1.0 (identity) | per-chunk position-class bit schedule: `LLAMA_KVQ_BITS_SINK` (chunk 0), `LLAMA_KVQ_BITS_WINDOW` (newest `LLAMA_KVQ_BITS_WINDOW_N` chunks, default 2), `LLAMA_KVQ_BITS_AGED` (the rest) | band-re-arm-required (default-off identity proven) |
| adaptive bits L2 (#82) | feat/kvq-adaptive-bits @ 84da33df9 | `LLAMA_KVQ_FROB_THRESH=f`, `LLAMA_KVQ_FROB_BUDGET=n`, `LLAMA_KVQ_BMS_GATE=<presence>` | thresh > 0 arms; budget caps re-fits per publish | 0 / 0 / off | frob-triggered per-chunk re-fit at base bits, one at most, budget-capped; BMS-on-K only when frob ok | band-re-arm-required (default-off identity proven) |
| autobits (#83) | feat/kvq-autobits @ 1984b0be0 | `--kvq-bits-k auto` / `--kvq-bits-v auto`; explicit N = CAP | floor 2bK/1bV, caps default 4bK/2bV | OFF | quality-at-budget closed loop on frob / margin-EWMA / gap proxies; budget-capped allocation; edge-triggered with hold=8 (deterministic schedule) | band-re-arm-required - thresholds are PLACEHOLDERS until the C5b band re-arm recalibrates them (owner gate, llama-kvq-autobits.h header note); tunable via `LLAMA_KVQ_AUTO_FROB_HI` / `LLAMA_KVQ_AUTO_MARGIN_LO` / `LLAMA_KVQ_AUTO_MARGIN_HI` |

#### 7.7.2 Recommended shipped config (per tier)

Tier-1, capacity mode (the shippable-today AMD config post-#65/#71):

```
--kvq --kvq-tier 1 -fa on -ctk q8_0 -ctv q8_0 \
  --kvq-bits-k 4 --kvq-bits-v 4 \
  --kvq-resident-cap 8192 \
  LLAMA_ATTN_POS_MASK_DISABLE=1
```

- bits 4/4 not the 2/1 defaults: 2/1 fails band + adversarial-text degeneration, 4/4
  generates clean (sealkv A/B + #71 re-gate). Ship status: band-re-arm-required for the
  exact 4/4 tier-1 cell (one C5b re-run closes it).
- resident-cap 8192 not 4096: 4096 < one 8192-row chunk = packed path never engages
  (gh80). This is the documented engagement floor: tier-1 never engages below ~131K ctx
  on 12 GB cards at any cap that fits VRAM; below that it is a dense no-op by design.
- Proven facts to cite: q8 parity at 127.5K (20.5 vs 20.4 t/s) + the big VRAM win;
  C5b owner bars top-1 0.9779@32K / 0.9686@128K hold on the ruling config.
- Requires posmask OFF (CA-2 ruling, section 7.3).

Tier-2, host mirror (default tier): NO shipped config yet. The depth cost is the
#66/#67/#110 line; every combination (bits x cap x tier-2) is band-re-arm-required
and the perf matrix has no recorded e2e tier-2 depth rows. Recommend nothing here
until the sweep below produces a winner.

Adaptive (L1/L2) and autobits: research. Not recommended in any shipped config:
both branches need the band re-arm on their own configs before any ship claim, and
autobits thresholds are placeholders by the branch's own header.

#### 7.7.3 Sweep plan (produces swept defaults once #67/#110 land)

Cells: {bits 2/1, 2/4, 4/4} x {resident-cap 8192, 16384} x {tier 1, 2}, plus the
autobits arm (auto/auto at default caps) as a fifth bits cell once #83 lands.
Ctx depths: 32K, 64K, 127.5K, 256K (32K documents the tier-1 dense no-op floor
per gh80; 127.5K is the #9 bar depth). Bars per cell, same harness as
scripts/kvq-parity.sh + kvq-perf.sh:

1. t/s ratio kvq/q8 (paired same-session, medians of 3) - the #9 bar >= 1.15 at ctx
   >= 131072 stays the headline gate.
2. VRAM + pinned-host footprint per cell (the capacity claim).
3. Band cell: KLD <= 0.005, top-1 >= frozen C5b bar (0.9779@32K / 0.9686@128K),
   max pre-flip margin <= 12.0 - one band run per WINNING cell, not per cell in the
   matrix (cost control).
4. Adversarial-text degeneration probe on the winning cell (the 2/1 failure mode).

Output: the winning cell per tier becomes the baked default in llama-kvq-params.h +
server defaults, gets a band cell in section 7.4, and this section's table flips its
ship status to proven. Until then the recommendation in 7.7.2 stands with its
band-re-arm-required label. Constraint carried forward: tier-1 never engages below
~131K on 12 GB cards (gh80) - sweep rows below that depth are no-op-documenting
cells only, not quality evidence.
