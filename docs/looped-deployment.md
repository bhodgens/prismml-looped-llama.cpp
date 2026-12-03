# Looped Bonsai 2.5 - Per-Platform Deployment Runbook

Scope: running looped Bonsai 2.5 (loop depth T=1/2/3 + optional MTP spec decode) on
three targets: socrates V100 (CUDA), borg Strix Halo iGPU (HIP, gfx1151), borg R9700
(HIP, gfx1201). Companion script: `scripts/looped-run.sh` (dry-run by default, `--exec`
to run); its output lines are the commands in the tables below.

Sources of truth: `loopedqwen-next-steps.md` (repo root), `/Users/caimlas/loopedqwen-amd-build.md`,
`/Users/caimlas/loopedqwen-amd-feasibility.md`, `docs/looped-qwen35-spec.md`.
Status of the ship config itself is provisional pending WS32 (CUDA T>=2 numerics wall);
T=1 + MTP remains the fallback. This doc is the operational layer, not the quality verdict.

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

### 0.3 Flash-attn: interim policy on V100

**INTERIM (until WS32 lands): test with `--flash-attn off` on V100 for T>=2.** WS32 is
root-causing the CUDA-only T>=2 token-repetition wall and the first suspects are the
FA-off path and the cache type; `--flash-attn on` is the stock-unit default and may be
part of the interaction. Revisit this line the moment WS32 reports - this whole
subsection is expected to be replaced by a verified per-platform FA recommendation.
Strix/9700 ran the gate2 matrix with `-fa 1` and were coherent at T=1/2/3 (zero NaN),
so `--flash-attn on` stands there.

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
verification pending** (WS32 post-fix matrix will fold it in, lever P2). On Strix the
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
branch `prism` and its `llama-server` binary contains **no looped strings** - the looped
engine is not built on that host yet. Point `LLAMA_SERVER` at a `looped-qwen35` CUDA
build before using any command below. Never touch the RTX 3060 (GPU 1) per standing
GPU-window etiquette; pin `CUDA_VISIBLE_DEVICES=0`.

Command lines (MTP on; drop `--spec-type draft-mtp` per section 0.4/0.6 rules; add
`-ctk q8_0 -ctv q8_0` when KV-bound):

```
# T=1 (MTP pays here: 105.2 t/s vs 62.9 MTP-off)
env CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=1 \
  llama-server --model /home/caimlas/models/looped-omega0-vendorhead.gguf \
  -ngl 999 --flash-attn on --spec-type draft-mtp -c 4096 --host 0.0.0.0 --port 8080 --jinja

# T=2 (interim: FA off, section 0.3)
env CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=2 \
  llama-server --model /home/caimlas/models/looped-omega0-vendorhead.gguf \
  -ngl 999 --flash-attn off --spec-type draft-mtp -c 4096 --host 0.0.0.0 --port 8080 --jinja

# T=3 (interim: FA off, section 0.3)
env CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=3 \
  llama-server --model /home/caimlas/models/looped-omega0-vendorhead.gguf \
  -ngl 999 --flash-attn off --spec-type draft-mtp -c 4096 --host 0.0.0.0 --port 8080 --jinja
```

Reference decode speeds (256-token greedy, MTP on/off paired, from
`loopedqwen-next-steps.md`): T=1 105.2/62.9, T=2 77.2/47.4, T=3 67.6/38.5 t/s. Per extra
pass costs ~6-7 ms/token. Acceptance: transplanted vendor head 0.548, our converted head
0.434, vendor reference 0.678-0.731.

### 1.1 The old stock systemd unit and its -ngl 99 trap

The live unit `/etc/systemd/system/bonsai25-ptq1-v100.service` (stock serving, read-only
inspected 2026-12-02) launches the stock `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` with
`--gpu-layers 99 --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --ctx-size
1048576 --parallel 4`. For stock that is harmless (112 layers, 99 offloads most). **Copied
into a looped service it is the 11x CPU-fallback trap of section 0.1.**

Corrected looped unit - TEXT ONLY in this doc. **Do not install or edit anything on
socrates from this runbook**; land it deliberately with the WS32 post-fix matrix.

```ini
# /etc/systemd/system/bonsai25-looped-v100.service  (proposal - NOT installed)
[Unit]
Description=Looped Bonsai 2.5 27B (T=1 + MTP) on V100 CUDA, looped-qwen35 build
After=network-online.target

[Service]
Type=simple
User=caimlas
Environment=CUDA_VISIBLE_DEVICES=0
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
`--flash-attn` to `off` per section 0.3 until WS32 lands; add `-ctk q8_0 -ctv q8_0` for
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
env CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=1 llama-cli \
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
`LLAMA_SERVER`, `PORT` (8080), `CTX_SIZE` (4096). The script bakes in: `-ngl 999`
always; `--flash-attn off` on v100 T>=2 (interim, section 0.3); the `HIP_VISIBLE_DEVICES`
pin per card; the AMD MTP-loss warning on stderr; `--nomtp-for-prefill` forcing MTP off.

---

## 5. Open items this runbook must absorb from in-flight agents

- **FA flag (WS32):** section 0.3 interim `--flash-attn off` on V100 T>=2 becomes either
  permanent guidance or is deleted once WS32 root-causes the CUDA wall (FA-off path and
  cache type are its first suspects).
- **PT-planar ratios:** the MTP-net-loss claim on HIP (-20 pct) and the prefill 35 pct-of-
  V100 figure are pre-port numbers; if the PT planar/SOA HIP port (2-5 day item) lands,
  sections 2-3 need fresh paired MTP on/off and pp tables.
- **q8_0 KV CUDA number:** section 0.5 is Metal-measured only; the CUDA verification is
  folded into the WS32 post-fix matrix (lever P2) - replace "pending" with the measured
  V100 delta and decide the unit default.
- **R9700 window policy:** section 3's "maintenance window required" should become a
  standing scheduling rule (or be retired if Strata moves); first real R9700 native bench
  replaces the Strix proxy numbers.
