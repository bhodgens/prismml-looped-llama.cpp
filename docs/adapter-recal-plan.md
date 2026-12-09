# Adapter recalibration plan for issue #2 - failure anatomy + ranked options

Date: 2026-12-09. Design lane only: no code, no GPU, no commits. Deliverable = this plan
for owner approve/kill. Scope: issue #2 (bhodgens/prismml-looped-llama.cpp) - "does a
ternary-calibrated adapter recover T>=2 quality toward T=1".

Evidence base (all read-only):
- Issue #2 body (WS25 framing: the "neutral" verdict was measured on a non-discriminating
  5-problem spot check; revisit only if T>=2 looping is revived).
- `home-archive/2026-12-08-home-cleanup/loopedqwen-ws3-trained-report.md` (the 200-step run),
  `loopedqwen-ws3-plan.md`, `loopedqwen-ws3-exec-report.md`, `loopedqwen-ws25-report.md`,
  `loopedqwen-ws26-report.md` (mixer-hypothesis A), `loopedqwen-ws32-report.md` (FA artifact
  + mixer-recal demotion), `loopedqwen-ws79` / `loopedqwen-ws72-final.md` (compression claim
  refuted; depth chapter closed), `loopedqwen-ws63-PROTOCOL.md` + `-ws63-medium40.md`.
- `loopedqwen-next-steps.md` (ternary-recal entries lines 314, 351-353; mixer-recal demotion
  line 274).
- Reference stack: `/Users/caimlas/git/loopedqwen` @ 1b6d42f - `train_loop.py`,
  `scripts/train_v3_rlvr.py`, `docs/V3_PLAN.md` (stage-1A/1B/2 invocations),
  `docs/V31_AND_LOOPCD_REVIEW.md`, distiller 1b1124e (open-r1/OpenR1-Math-220k +
  open-r1/codeforces xhigh frontier regeneration).
- Engine: `src/models/qwen35-looped.cpp` (looped_lora_scale :111, load_proj_lora :264-354,
  lora_live gating :643-654, :757-806), `src/llama-graph.cpp` (`loop_lora_apply` :2023-2088),
  issue #19 (CLOSED, fixed 8deeeddc5 2026-12-07).
- Artifacts on disk: `/Volumes/LLMs/prism-ml/loopedqwen-adapter-v31-ternary/ckpt_200.safetensors`
  (251 MB) and the recal f32 GGUF; `/Users/caimlas/wk/v3_ternary_recal/` (train.jsonl, ckpt 50-200).

## 0. What the 200-step run actually was (reconstructed exactly)

- **When/where:** 2026-12-01, M2 Ultra 64 GB, MLX venv `venvs/loopedqwen-mlx`
  (mlx 0.32.2 / mlx-lm 0.31.3), ternary PTQ1_0 pack loaded via the `prism_loader.py` shim
  into `train_loop.py` (trainer byte-unchanged). Wall 70.9 min, peak 40.6 GB.
- **Recipe** = reference v3.1 stage-1A, warm-started from the **shipped BF16-trained**
  v3.1 `ckpt_200` + shipped MTP head, 200 steps:
  `--seq-len 1536` (reference: 2048; deviate because 2048 cost 15.4 s/micro-batch),
  `--grad-accum 2 --lr 3e-5 --lora-lr 1e-5 --lam-kl 0.15 --lam-mtp 0.15 --lam-dflash 0.02
  --thinking-mix 0.80 --ret-frac 0.25 --max-train-passes 4 --t2-prob 0.45
  --code-data sft_train_2k.jsonl --ext-coding-frac 0.85 --ckpt-every 50`.
  Objective: supervised CE on completion tokens + top-128 KL retention whose teacher is
  **the same ternary model at T=1** (frozen stem, detached), applied at sampled depths
  T in {2,3,4}. So yes: the student forward already ran against the dequantized ternary
  trunk (MLX `Packed` modules, affine 2-bit group-128 + signed FWHT, tagged bits=2) - this
  was NOT BF16-teacher distillation; the "teacher" was ternary-self T=1.
- **Data:** reference `build_v3_dataset.py --target-total 1200 --seed 42`, **857 items kept**
  (510 meromorphic/Qwen3.8-27B-Distillation-40K + 120 direct + 120 think verified traces +
  102 bugfix + 4 opt + 1 ukisai). Three documented defects vs the reference build:
  contamination dedup was a **no-op** (benchmark parquets absent from the checkout),
  bucket mix 12/32/28/28 vs the reference 35/25/20/20 (ukisai 843 MB shard unfetchable,
  SWE trajectories all dropped by the token window), and `--seq-len 1536 --drop-truncated`
  silently shrank the effective corpus further.
- **Export:** f32 overlay GGUF (f16 aborts at T>=2 on Metal; later fixed by 91fc109a1),
  682/682 provenance vs shipped control - **but no MTP block** (`n_layer_nextn=0`; the
  exporter head-keep fix 0fe143764 postdates it), so the recal file could not run the
  ship config's speculative path at all.
- **The "neutral" measurement:** 5-problem LCB v6 spot check, greedy, 2048-token cap,
  shipped 2/5/2/5/2/5 vs recal 2/5/2/5/2/5 at T=1/2/3. Known-now reasons it could not
  move: T=1 is provably adapter-invariant (delta 0.00000), 3 of 5 problems never emit a
  fenced block at any T (budget exhaustion, not wrong code), and the only visible
  difference (recal T=2 finishing the 2 solvable problems in ~24% fewer tokens) is
  invisible to pass@1.

## 1. Failure anatomy - ranked causes of the "neutral" verdict

**C1 (decisive): the eval binary did not apply the trained LoRAs.** The 200-step run
happened Dec 1; issue #19 ("loop LoRA tensors loaded and never applied", core+coda = 59.2%
of the adapter's 37.2M params) was discovered Dec 7 and fixed in 8deeeddc5 Dec 7. Every
ws3 T>=2 spot-check cell therefore ran a binary where the recalibrated LoRA delta - the
main trainable surface - was **dead**. Only the mixer (dk/gamma) and workspace tensors
differed between arms. Neutrality was structurally guaranteed for the LoRA half of the
adapter. Post-fix evidence flips the prior: ws62 (n=75) LoRA-live activation +3/+4, ws63
(medium-40) T=3 LoRA-live 29/40 vs LoRA-off 24/40 (+5, p=0.063) - "the dead adapters were
actively suppressing trained quality". The recal verdict must be re-measured on the
LoRA-live binary before any conclusion stands.

**C2 (decisive for the *verdict*, not the *adapter*): the harness had zero discriminating
power.** n=5, 3 saturated problems, adapter-invariant T=1 column, 2048 cap that converts
everything into budget failures. WS25 showed the same 5-problem set hides an 11-0
depth regression (n=20: T=1 15/20 vs T=2 4/20, p=0.001). "Neutral" from this harness means
"unmeasured", in either direction. This is the literal premise of issue #2.

**C3 (objective mismatch): KL-to-own-T=1 retention does not target the depth failure mode.**
The failure the recal was supposed to fix (ws26 hypothesis A, the one claim that survived
ws32's FA-artifact purge) is an **off-manifold repetition attractor**: "the trained nudge,
applied off-manifold to PTQ1_0 ternary weights, actively drives greedy decoding into
repetition collapse" at T>=2. The loss ran 200 steps of CE + pass-T=1 KL, with **no
collapse penalty, no repetition/entropy term, no downstream-task signal** - nothing in the
objective penalizes the exact behavior that was broken. ws26's prescribed repair ("retrain
or rescale the mixer ... with the collapse mode penalized ... or shrink the ~0.029-magnitude
nudge and retrain pass/rem tables against the quantized trunk") was only half-attempted:
the run trained against the quantized trunk, but warm-started the BF16-trained params and
kept the generic v3.1 objective.

**C4 (undertrained + data drift, moderate):** 200 steps where reference stage-1A ran 600
(seq 2048) + stage-1B 1200 (seq 4096); cosine annealed to 0 at 200 regardless. The SFT
corpus is BF16-teacher-distilled traces (off-manifold for a ternary student), with dedup
no-op'd, bucket mix skewed, and ~29% of items truncated away by seq 1536. Loss means fell
45% - real movement, but on a small, mismatched corpus.

**C5 (export fidelity, minor now):** no MTP block in the recal GGUF (fixed since: exporter
0fe143764 keeps the head); f16 dtype trap (fixed since: 91fc109a1). Neither biased the
greedy T<=3 spot check; both would bias a ship-config rerun if repeated naively.

**Context, not a cause:** the ws27 mixer-recal (recal300) demotion - its "CUDA improvement"
story was an FA-rounding artifact (ws32), so mixer-recal evidence must not be reused to
support or sink adapter recal. And LoopCD omega stays off on ternary (every nonzero omega
harmful/degenerate) - a recal rerun must keep omega=0.

## 2. Ranked options by expected value

### O0 (new, added by this plan): re-adjudicate the existing ckpt - zero training, ~2 h
Run `/Volumes/LLMs/prism-ml/loopedqwen-adapter-v31-ternary/ckpt_200.safetensors` through
the *current* exporter (f32, MTP head kept), and re-score it vs the shipped adapter on the
LoRA-live binary using the **medium-40** harness at T=2 and T=3 (ship flags, budget
matched). This isolates C1+C2 with artifacts that already exist on disk. If the recal
adapter is +5 net (p<0.05) over stock-on-ternary at fixed T, recal is real and O1 is a
finishing move; if it is <= +2 net, the 200-step recipe was genuinely inert (C3/C4) and
the decision shifts entirely to O3 then kill. **Every path below assumes O0 runs first;
it is the cheapest information-per-hour in the whole lane.**

### O3 (cheap, highest EV/effort): per-family / per-pass LoRA gain knob + calibration sweep
- **What exists today:** `looped_lora_apply` (llama-graph.cpp:2077-2080) applies
  `delta = scale * B(A(x))` with `scale = alpha/eff_rank` fixed at load
  (`looped_lora_scale`, qwen35-looped.cpp:111-119; alpha=32, rank=16 -> 2.0). The only
  runtime knobs are boolean (`LLAMA_LOOPED_DISABLE_LORA`) and pass-count
  (`LLAMA_LOOPED_PASSES`). **There is no gain knob today - confirmed.**
- **The change (~30 lines, engine only, no retrain):** an
  `LLAMA_LOOPED_LORA_GAIN` env (and/or GGUF KV override) multiplying `l.scale` at graph
  build, optionally per family (core vs coda) since coda is not pass-gated
  (qwen35-looped.cpp:643-647 semantics: core LoRA runs only on extra passes p>=1, coda
  only when T>1, T=1 stays bit-exact - so a gain knob is T=1-safe by construction).
  Golden-config asserts + `test-looped-lora.cpp` extension; BATCH-free numeric sanity on
  the tiny fixture (6dceee999).
- **The sweep:** gains {0.5, 0.75, 1.25, 1.5, 2.0} x T{2,3} on medium-40 (T=1 needs no
  arm - provably invariant), vs the gain=1.0 anchor (29/40 from ws63 and the 24/40
  LoRA-off anchor X4 - the "24-anchor" floor). This directly measures whether the
  BF16-trained delta wants rescaling on the ternary trunk - the exact C3-adjacent
  hypothesis from ws26 ("shrink the nudge") without any training. If LoRA-off T=3
  (24) > LoRA-on T=3 (29) < any rescaled arm, we learn the recal direction and magnitude
  for free.
- **Cost:** 1 dev session + ~5-7 GPU-hours on socrates GPU0 (ws63 cells ~90 s mean;
  5 arms x 40 cells). Zero training. Metal rerunnable on the Mac for cross-backend sanity.
- **Ceiling:** bounded by the adapter already in the file; cannot add behavior the LoRAs
  never learned.

### O1 (moderate): corrected full recal retrain - reference recipe against the ternary forward
The proper version of WS3, fixing C1-C5. MLX trainer only runs on Apple silicon
(V100 SM 7.0 hard-gates MLX - ws3-plan BLUF 1; borg is AMD and currently owned by kvq),
so training is **M2 Ultra-bound**; the V100s are for eval.
- **Recipe anchors (from `docs/V3_PLAN.md` stage-1A, our shim path):** 600 steps (not 200),
  `--seq-len 2048` now that the timebox allows an overnight run (~31 s/step measured at
  2048 x 2 micro-batches -> ~5.2 h; fall back to 1536 + 900 steps if memory pressure),
  lr 3e-5 / lora-lr 1e-5, lam-kl 0.15 / lam-mtp 0.15 / lam-dflash 0.02, thinking-mix 0.80,
  ret-frac 0.25, max-train-passes 4, t2-prob 0.45, ckpt-every 100 (49 GB peak is fine;
  600-step cosine).
- **Objective delta targeting C3:** keep CE + KL(T=1-ternary teacher); the KL-at-depth is
  already the on-manifold term. If O0/O3 show residual collapse behavior, add the
  repetition-aware penalty ws26 prescribed as a *new* loss - this requires editing the
  reference `train_loop.py` (fork it locally; do not touch the reference repo). Budget
  +1 Mac day.
- **Data fixes:** materialize the 3,929 benchmark dedup strings (the builder's
  `data/public_benchmarks` gap), re-fetch ukisai via parquet direct download instead of
  the rows endpoint, restore the 35/25/20/20 bucket mix, and regenerate the frontier
  subset the way 1b1124e does (open-r1/OpenR1-Math-220k + open-r1/codeforces, xhigh
  effort) if a BF16 teacher serve is available locally. **License check before any
  redistribution of the ckpt**: meromorphic distill-40K is an unofficial distillation
  set (check its HF license entry), open-r1 datasets are ODC-BY, LiveCodeBench used
  eval-only. For internal-only recal the exposure is low; flag before publishing weights.
- **Export:** current exporter (MTP head kept, f32); run `check_head.py`; keep LoopCD
  omega=0.
- **Eval protocol:** O0's arms exactly (recal vs stock, T=2/T=3, medium-40) + easy-75
  regression guard + one n=20 WS25-style row for continuity; paired in one session,
  fresh server per cell, median-of-rules per next-steps facts.
- **Cost:** ~6 h Mac training + ~8 socrates GPU-hours eval (two depths x two adapters x
  40 cells + guards) ≈ one free socrates day; $0 rental.

### O2 (heavy, deprioritized): task-driven RLVR on LCB pass/fail
`scripts/train_v3_rlvr.py` is a real GRPO/GSPO implementation (rollout + update phases,
lr 1.2e-5 / lora-lr 4e-6, eps-clip 0.20, beta-ref 0.04, lam-kl 0.20, G=6, thinking-mix
0.75, t2-prob 0.70, 250 steps). But the rollout phase drives **vLLM** (`--vllm-python`),
which is a non-starter on our fleet: no CUDA box above SM 7.0 (vLLM dropped Volta), 27B
doesn't fit 2x32 GB V100s, and Mac has no vLLM path. Realistic only as a RunPod A100
rental: ~480 prompts x G=6 x 4k tok rollouts dominate; order 100-200 GPU-h ~ $120-280
plus the reward-pool rebuild (the reference's `rlvr_pool.jsonl` path - ~2,000
unit-tested deduped problems - buildable per `distill_v3_direct.py` docstring at $0 on
Mac). Only worth its cost if O0+O3+O1 all say "adapter sensitivity exists but SFT-cal
margins are too thin" AND a RAM-constrained T>=2 deployment actually gets approved.

### Ranking
O0 (re-adjudicate, ~2 h) -> O3 (gain-knob sweep, ~1 dev-day + 5-7 GPU-h) -> O1 (corrected
600-step recal, ~1 Mac-night + 8 GPU-h) -> O2 (rental RLVR, $150+ and weeks).
O3 strictly dominates O1 *as a probe*; O1 dominates O2 by an order of magnitude in $/effort.

## 3. Recommended recipe (concrete, pre-registerable)

**Recommendation: run O0 now, gate everything else on it; do NOT launch O1 training until
O3's sweep is done.** Expected total spend to a final #2 verdict: ~1 Mac-day of wall
(pre-export checks), ~15 socrates GPU0-hours, ~200 lines of engine/test code, $0 rental.

Phase 1 - O0 re-adjudication (no new code beyond exporter invocation):
1. Mac: `export_adapter_overlay.py --ckpt /Volumes/LLMs/prism-ml/loopedqwen-adapter-v31-ternary/ckpt_200.safetensors --base Ternary-Bonsai-2.5-27B-PTQ1_0.gguf --mtp model-mtp.safetensors --dtype f32` ->
   `ternary-recal-v2.gguf`; `check_head.py` PASS; `llama-cli -v` line must read
   `loop lora: core=96 coda=72 gated=yes disabled_env=0` (proof the trained half is live).
2. socrates GPU0, binary >= 8deeeddc5 (reuse ws63 fixture: medium-40 sha 2cd6115..., greedy,
   seed 42, BI=1, -fa on, MTP OFF, 8192 budget under -c 16384):
   arms R1 recal T=2, R2 recal T=3, paired against ws63 X2/X3 (29/40 T=3, stock T=2 30/40)
   and X4 (24/40 LoRA-off floor) - same-session rerun of the stock arms for pairing hygiene.
3. Grade with `tools/lcb-harness/lcb_grade.py` v2 (4 outcomes), compare via `lcb_compare.py`.

Phase 2 - O3 gain sweep (only if Phase 1 is not already PASS-adjacent): engine gain knob +
gains {0.5, 0.75, 1.25, 1.5, 2.0} x T=3 on medium-40, then re-run the best gain at T=2 and
easy-75 guard. ~6 arms.

Phase 3 - O1 corrected recal (only if Phase 1/2 show adapter sensitivity: any arm net >=
+3 vs stock-adapter at fixed T, or Phase 1 shows stock-vs-recal net >= +3): 600-step run
per section O1, eval = Phase 1 protocol rerun.

**Pre-registered success bar (all phases, ws63 rule shape):** recal arm beats the matching
stock-adapter arm at the same T/budget by net >= +5 on medium-40 with exact sign-test
p < 0.05, net losses <= F (the extraction-fail floor), and <= -1 net on the easy-75 guard.
Against the 24-anchor (LoRA-off T=3): any recal arm must beat 24 decisively (net >= +6,
p < 0.05) - the campaign's standing lesson is that a "recal" nobody can distinguish from
LoRA-off is not a recal.
**Realistic target ceiling** (see section 5): 37-40/40 band at T=2/3+budget4096 to *tie*
the T=1 champion arm (B2=37/40); "recover toward T=1" means closing the depth *deficit*,
not exceeding T=1.

## 4. Kill criteria - what closes #2 permanently

Close #2 as WONTFIX if any of:
- **K1:** O0 shows recal-vs-stock net <= +2 at both T=2 and T=3 on medium-40 (p > 0.2)
  AND the LoRA-off floor is not undercut - i.e., the 200-step run left no detectable
  trace once the LoRAs are actually applied. The recipe demonstrably does not move
  behavior on ternary; retraining needs a new objective, not more steps.
- **K2:** O3 sweep is flat in gain (every arm within +-2 of gain=1.0, monotone-free) AND
  K1 holds - the BF16 adapter neither over- nor under-applies on ternary; the C3
  "rescale the nudge" hypothesis is dead and only O1/O2-class retraining remains.
- **K3:** O1 corrected recal fails the success bar (K1 test rerun on the new ckpt).
  600 steps, fixed data, collapse-aware eval - the full reference-grade attempt. Failure
  here means no SFT-class recal closes the gap and O2 is not fundable ($150+ and a vLLM
  rental for a capability with no ship route, see K4).
- **K4 (independent, already nearly true):** no deployment decision revives T>=2 for
  quality. ws72/75 closed the depth chapter FLAT in both thinking regimes and NEGATIVE
  when stacked (B4: T3+budget4096 net -5 vs T1+budget4096, p=0.0625); the ship champion
  is T=1 `--reasoning-budget 4096` (37/40). Under the issue's own revisit condition,
  if the owner re-affirms "T>=2 is speed/RAM-only", recal has no consumer and #2 closes
  regardless of K1-K3 - run O0 anyway (2 h) as the record, since "never measured on a
  discriminating test" is the one sentence issue #2 exists to erase.
- **K5 (regression kill during any phase):** any recal arm loses > 3 net on easy-75 or
  shows a new wall/contamination class (fresh-server rule applies before blaming the
  adapter - ws32 poisoning fact) -> stop, do not merge into ship lineage.

## 5. What "quality" target is realistic - the compression claim is dead

The reference repo's headline - 52-71% CoT shortening from looping - **does not replicate
on the ternary build** (ws79: paired T=1 vs T=3 token deltas, best p=0.061, wrong
direction, median |delta| <= 0.3% of a 4-5k-token generation). The honest framing for
recal: there is no token-efficiency prize to win, and the quality prize is bounded by the
medium-40 ceiling structure:
- depth arms top out at 30-32/40; T=1+budget4096 is 37/40; oracle-router bound 32/40.
- the adapter's own contribution is real but small (+5 at fixed T, p=0.063) and was
  measured on a *BF16-trained* adapter merely made live - not on ternary recal.
So the realistic target for recal is: **T=2 quality parity with T=1 (>= 35/40 at the same
budget), converting depth from a net-negative marginal (ws72: -3 to -5) to a
net-neutral RAM/speed tradeoff** - i.e., making issue #1's "T>=2 for RAM-constrained
deployments" revisit condition honest, not chasing a compression or uplift story. If a
recal arm cannot beat its own T=1+budget anchor, looping stays off the quality table and
K4 closes #2. Expectation set accordingly: probability recal yields a *ship decision*
quality delta is low; probability it yields a defensible final verdict on a
discriminating harness is ~1 after O0.

## 6. Sequencing / ops notes

- Training: Mac only (MLX). Eval: socrates GPU0 evenings (ws-lane convention; one
  contiguous session per paired comparison; fresh server per cell). borg: kvq-owned,
  don't plan on it; its R9700 windows are speed-only anyway.
- Do not reuse ws3's f16 export or the no-MTP-block f32 file for ship-config cells; always
  re-export through the current exporter and `check_head.py`.
- The ws3 ckpt artifacts (`wk/v3_ternary_recal/`, `/Volumes/LLMs/prism-ml/loopedqwen-adapter-v31-ternary/`)
  are the only recal tensors that exist; keep them until #2 closes.
- Every arm needs the `-v` proof lines (`looped graph passes = T`, `loop lora: core=96
  coda=72 gated=yes disabled_env=0`) logged per cell; a cell without them is void (ws63
  hygiene rule).
