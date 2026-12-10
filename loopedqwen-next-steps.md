# LoopedQwen on Bonsai 2.5 - FINAL STATE (consolidated 2026-12-03)

Single source of truth for the next engineer. This revision absorbs the
WS32-WS39 reports and deletes every superseded layer (the T=1-only ship
verdict, the FA-on CUDA quality tables, the "pending WS32" markers, the
82%-dequant and 43%-launch-gap claims). Report files cited inline live at
/Users/caimlas/loopedqwen-*.md and /Users/caimlas/{r9700-window,amd-build}.md.

## CORRECTIONS (2026-12-06, ws53-ws57) - read before quoting anything below

The consolidated state above predates five measurement waves. Changes that
supersede it:

1. QUALITY CLAIM RETIRED: "depth improves quality on AMD" was a cross-build
   artifact. ws57 ran the whole ladder on ONE build (5e76c7e72, posmask on,
   executed-test grading): Strix vanilla 18/20, T=1 18/20, T=2 17/20, T=3 17/20
   (no MTP); T=2+MTP 16/20, T=3+MTP 15/20. Depth and MTP COST quality on AMD
   HIP. MTP remains a speed lever only (~1.5-2x tg there).
   Report: /Users/caimlas/loopedqwen-ws57-strix.md
2. V100 SHIP CELL UPDATED: the fixed binary (rms clamp c867e0fd5 + posmask
   reuse fix 2afb5102a) measures T=3+MTP 17/20 at -fa on + BATCH_INVARIANT,
   0 poisons (ws55 g5-grade PASS_COUNT 17, re-verified). The 13/20 ws47 row
   and the 12/20 FA-off rows are stale. V100 vanilla baseline = 16/20 (ws56,
   both FA arms agree). So on V100, looped T=3+MTP now BEATS vanilla (17>16)
   - the one live quality-from-depth data point, from bug fixes not passes.
   Reports: /Users/caimlas/loopedqwen-ws55-regate.md, -ws56-vanilla.md
3. "BEST ROW ON ANY BACKEND" now ties: R9700 17/20 (ws47) and V100 17/20
   (ws55) are equal; hip:0 has no vanilla baseline (GPU held by Strata since
   ws56), so R9700 numbers are unverified-on-current-build. ws57's Strix
   vanilla 18/20 is the highest single number measured on this rig.
4. BYTE-IDENTITY SCOPED: T=1 == stock at token level holds on CUDA and Metal.
   On HIP it holds at PASS-SET level only; token streams diverge from stock
   ~token 20-60, deterministically (ws57 finding - candidate HIP follow-up
   issue).
5. POSMASK SHIPS: on by default CUDA+HIP for text-only sessions incl. the
   MRoPE ship files (C6); vision spans latch dense. Perf: tg -0.1/+0.1%,
   pp -0.5..-3.4% (grows with ctx, no sign flip), buffer -7.97 MiB.
6. PREFILL NUMBERS REPLACED by ws56 at HEAD: V100 stock pp2048 ub2048
   1042.5 t/s (old 598-935 rows were shorter-prompt/older-build); the
   "+8-9% draft-skip" claim does NOT reproduce (neutral); q8_0 KV on V100 is
   a 2-5% speed LOSS (capacity-only, like Metal). R9700 955/725 = PT-planar
   window, unreproducible while hip:0 busy; Strix current-build ladder:
   stock 359, T1 358, T2 282, T3 234 (pp2048 ub2048).
   Reports: /Users/caimlas/loopedqwen-ws56-prefill.md, -ws56-amd.md
7. HARNESS NOTE: the n=20 set is 18 easy + 2 medium (verified in dataset); v2 harness + easy75 set at tools/lcb-harness/ (grader 4 outcomes, sign-test compare); all /20 quality rows in this doc predate the label fix.
8. QUALITY NARRATIVE CORRECTED (ws59 + ws62, 2026-12-07): "looping regresses quality" is
   DEAD. ws59 (adapter-null control, n=75 easy): ladder 69/70/69/68, MTP -1/-2, every
   transition p >= 0.727 - FLAT, not a regression verdict. #19 (loop LoRAs loaded but never
   applied) was FIXED and merged (8deeeddc5); ws62 re-laddered n=75 with LoRAs live on
   binary 8deeeddc5: T=1 70, T=2 72, T=3 72, T=3+MTP 70, LoRA-off anchors 68/69/70 (all
   /75). Verdict (ws62 report, compact): "Not PASS ... Not FLAT either: this is the first
   ladder in the campaign with EVERY directional comparison pointing the right way - depth
   +2 with LoRAs live (adapter-null was -1 per step), LoRA activation +3/+4 at fixed depth
   ... the dead adapters were actively suppressing trained quality ... the easy tier cannot
   resolve it statistically - 72/75 = 96% pass is saturated." All deltas are still within
   n=75 jitter (sign-test p = 0.219-0.688; no cell significant). ws58's seed-jitter +1-2 at
   n=20 and ws57's "depth COSTS quality" read are both superseded by the n=75 tables.
   DECISIVE NEXT (LANDED 2026-12-09): medium-40 ladder ws63 FINAL - depth FLAT by the
   pre-registered rule (X1 T=1 28 / X3 T=2 30 / X2 T=3 29 / X4 T=3-LoRAoff 24 of 40; net
   depth +1/+2), but LoRA-live at T=3 beats LoRA-off T=3 by +5 (24->29, p=0.063) and T=3's
   wins over T=1 were all 8192-cap truncation conversions (0 new capability). Headline: the
   adapter is the win, extra passes are marginal. Oracle-router bound: 32/40 (issue #35).
   Ship default is LoRAs-live (kill-switch env LLAMA_LOOPED_DISABLE_LORA=1;
   proof line at -v: "loop lora: core=96 coda=72 gated=yes disabled_env=0").
   Reports: /Users/caimlas/loopedqwen-ws59-n75.md, /Users/caimlas/loopedqwen-ws62-reladder.md.
9. SPEED/ROUTE STATE (2026-12-09): R9700 measured at HEAD (ws71/ws78): pp ladder
   1233/1191/875/701 (stock->T=3); MTP-on tg 80.2/64.2/57.0 = 1.43-2.45x (T=3+MTP ~= vanilla
   speed - first card where deep looping is speed-free). PT-planar 126/92/75 rows retired.
   MTP route: LEGACY is the ship default (cb8e20715) - staged (#21/#37) fails the tau bar on
   the ship model (1.36 vs 3.19; p_pos>=1 degenerate; basis fix 6a3627510 partial, issue #37
   open for the self-feedback leg). draft_n: 2 on V100, 3 on AMD (tails are card-specific).
   Draft-skip: neutral, not a lever (ws56 + ws78). Thinking/budget ladders ws72/ws75 running
   on socrates GPU0; staged-MTP triage full data: /Users/caimlas/loopedqwen-ws73-stagedtriage.md.
   Reports: loopedqwen-ws71-r9700.md, loopedqwen-ws78-amdmtp.md.
10. THINKING/BUDGET FINAL (ws72, 2026-12-09, 7/8 arms, medium-40 @ cb8e20715): depth adds
   nothing once thinking is off (A2 T1-off 33 vs A4 T3-off 30, p=0.45) - the depth-quality
   chapter closes FLAT in both thinking regimes. The winner lever is the in-tree reasoning
   budget: B2 T1+budget4096 = 37/40, +9 net / 0 losses vs free-think A1 (p=0.0039) - first
   significant quality result of the campaign, zero code, server flag only. B1 (budget 2048)
   ~= think-off cost/quality; B3 budget2048-at-T3 = 32. Ship-config recommendation:
   T=1 --reasoning-budget 4096 for quality-max coding; T=1 think-off for latency; looping
   (T>=2) for adapter-fidelity/latent-value cases, not for quality uplift. B4 (T3+budget4096)
   pending - stacking check only, don't block on it. Reports:
   /Users/caimlas/loopedqwen-ws72-final.md, issues #33/#36.
Unchanged: the ship-flag table's CUDA/Metal decode rows, converter gates,
and the defect-history sections remain accurate.

## Objective

Ship the best depth (T=2/T=3) + MTP spec decode, with NO draft-acceptance
decay, at maximum tok/s. CUDA (V100, socrates) first, then AMD (borg: Strix
gfx1151, R9700 gfx1201, ROCm 7.2.1). Metal is the reference/debug lens only,
never a ship target. T=1 + MTP remains the universal fallback.

## 1. CUDA V100: wall bug root-caused, FA policy (ws32-report)

Root cause of the CUDA-only T>=2 token-repetition wall: the CUDA
flash-attention kernel path, amplified through the looped per-pass feedback.
NOT the model, NOT KV dtype (-ctk/-ctv f32 still walls), NOT shape-dependent
dispatch (identical kernels at every depth). Metal's FA path does not exhibit
it. Policy (shipped in docs/looped-deployment.md): `-fa off` at T>=2 on V100,
`-fa on` at T=1. Zero measurable decode cost (46.45 vs 46.67 tg t/s; pp 390
vs 412).

Quality post-fix (n=20 LCB, greedy, 4096 cap; ws32-report ship matrix):

| config | pass | walls | vs Metal |
|---|---|---|---|
| T=2 -fa off no-MTP | 15/20 | 0 | 14/20 |
| T=3 -fa off no-MTP | 15/20 | 2 (model-level repeats) | 17/20 |
| T=2 -fa off +MTP | 12/20 | 6, all late-onset | - |
| T=3 -fa off +MTP | 2/20 | 17, pos-0 cascade | - |

Speed ladder (256-tok greedy, fixed prompt, median of 3;
ws32-report ws32-speed-ladder.jsonl):

| depth | fa | MTP off t/s | MTP on t/s | MTP speedup |
|---|---|---|---|---|
| T=1 | on | 61.8 | 81.0 | 1.31x |
| T=2 | off | 47.0 | 63.1 | 1.34x |
| T=3 | off | 38.2 | 52.7 | 1.38x |

No-decay certification (ws32-report, via ws35_curve.py): T=2/T=3 FA-off
acceptance curves FLAT, no WS29-style cliff. One flagged window: T=2+MTP
prompt long_2 at 0.396 vs the 0.40 gate (content jitter, not a cliff).
T=1 byte-identity vs stock re-gated: 64/64 token ids identical (PASS).

CLOSED (WS40/WS44, ws40/ws44-reports): the FA-off + MTP cross-request poison
split into two mechanisms. T=3: carrier = context-checkpoint restore of NaN
snapshot planes - fixed by 3589f9924 (checkpoints disabled for qwen35_looped).
Gates on final build: T=3+MTP 0/20 poison, 12/20, flat acceptance -> SHIPS.
T=2: WS44 DISPROVED the second prompt-cache theory (cache-off and graph-off
still poison; cache restore fires 0x in this workload) - the NaN is generated
IN-PREFILL by the poisoned request itself (GDN gather/conv shift-in r-row
writes; byte-identical poison across different prompts implies a
content-independent seed). No flag workaround exists; T=2+MTP DO NOT SHIP
until WS45 closes the in-prefill source. WS44 also fixed a real defect found
en route: ec4c88b7a (sanitize ran before the deferred io-flush -> all
host-blob restores landed unscrubbed; now scrubbed at flush, arch-gated).
T=2 -fa off WITHOUT MTP remains the zero-risk ship (14-15/20, 47 t/s).
Secondary option: GGML_CUDA_BATCH_INVARIANT=1 with -fa on was wall-free on
the 8-prompt repro set; full n=20 + MTP validation pending (ws32 item 2).

Prefill caveat (still true): MTP costs ~10% prefill throughput; drop
--spec-type draft-mtp for long-prompt short-answer workloads
(docs/looped-deployment.md, ws39-report).

## 2. Decode speed: CLOSED at kernel level (ws33/ws37-reports)

- CUDA graphs are ALREADY fully active on the looped decode path: 93% GPU
  duty inside the decode window, zero eager kernels. Graphs on/off paired A/B
  is only +0.8-2.5% tok/s at every depth. The old "43% launch gaps" figure
  was an nsys attribution artifact. No code change warranted; branch
  ws33-graphs, zero commits (ws33-report).
- The "82% of kernel time is the dequant->f16->GEMM round trip" claim is
  REFUTED for decode: exact per-token windows show ZERO
  dequantize_block_ptq1_0 / cutlass Kernel2 calls in decode at any depth.
  Decode is already all-fused PTQ1_0 vec kernels. The 82% was prefill
  kernels misattributed into the decode window. Branch ws37-ternary-path,
  zero commits (ws37-report).
- Per-extra-pass cost = +84 fused ternary matvecs (16 loop-core layers x 5
  projections) = required weight-read bandwidth, ~3.3-3.4 ms at ~200 GB/s
  effective for the 1-col vec geometry. There is no fixable decode
  inefficiency; MTP remains the only big multiplier (1.31-1.38x).
- Optional new-kernel projects (not ship blockers):
  - sm_70 PTQ1_0 MMQ tile for PREFILL (the real dequant round trip lives
    there; PTQ1_0 MMQ is Turing-gated, pp 55-82 t/s on V100).
  - Bandwidth-tuned 1-col PT-planar vec kernel: ~1.5-2 ms/pass theoretical
    headroom at sm_70.
- q8_0 KV (lever P2): -47% KV on Metal, near-zero cost; CUDA verified (WS41): -46.9%
  but -3.2% tg, and quantized V REQUIRES -fa on -> conflicts with the T>=2 ship cell.
  Ship-cell fallback verified (WS42): -ctk q8_0 (V f16) under -fa off: KV -23.4%,
  tg -2.5%, acceptance unchanged, greedy text identical. Use K-only at deep ctx.

## 3. AMD Strix gfx1151: healthy, NO wall inheritance (borg-strix.md)

- Build: zero CUDA-only blockers. HIP fat build (gfx1151;gfx1201) compiles
  clean from looped-qwen35 with NO code changes (amd-build.md).
- NO wall inheritance from CUDA: T=2/T=3 runs through 2048-token windows stop
  clean or ramble without degenerating (tail trigram uniqueness >=0.92);
  acceptance stays FLAT in the 0.53-0.69 band across all four 512-token
  windows, no monotone decay, never 0.000. The wall is CUDA-backend-specific,
  not intrinsic to depth (borg-strix.md). HIP acceptance is actually higher
  than Metal (~0.6 vs ~0.34).
- T=1 on-device byte-identity vs stock: 5/5 PASS. Stock PTQ1_0 greedy shares
  the exact 91-char prefix with the CUDA reference (borg-strix.md).
- MTP on/off ratios (Strix, vendorhead, patched vs unpatched, WS38):
  - Protocol A (256-tok, -fa on, -c 4096): unpatched 0.69/0.79/0.70 ->
    patched **1.43/1.65/1.55** (T=1/2/3).
  - Protocol B (1024-tok, -c 8192, LCB): unpatched 0.78/0.84/0.85 ->
    patched **1.69/1.84/2.00**.
  - The earlier 0.93-baseline discrepancy is reconciled (ctx ~3pts, prompt
    ~6pts, rep-ordering; honest unpatched = ~0.7). Off-columns unchanged
    (+/-2%) - no decode regression. AMD MTP should ship ON.
  - Port committed to looped-qwen35 as 32c7bd2d3 (all hunks HIP-guarded or
    additive; CUDA/MUSA untouched, verified pre-merge).
- Memory: the iGPU maps via GTT into system RAM; the whole 124 GB is
  effective VRAM. Every gate cell ran with only ~6 GB "available". The 20 GB
  MemAvailable gate is NOT needed on Strix (borg-strix.md).
- AMD quality CLOSED (WS43, patched build, MTP on, n=20 real-test grading
  validated 20/20 vs LCB ground truth): T=1 16/20, T=2 17/20, T=3 16/20 -
  best depth-quality row on any backend; decode 46.9/37.9/32.4 t/s;
  acceptance flat ~0.54. loopedqwen-ws43-report.md.

## 4. AMD R9700 gfx1201: GATES CLOSED 2026-12-03 (maintenance window executed; loopedqwen-r9700-closeout.md)

- Window ran 18:54-19:24 UTC: flashnext.service (Strata) +
  bonsai25-ptq1-borg.service (prism-llama, port 8453) stopped via systemctl,
  all gates run, both units restarted and verified byte-identical (ports
  listening, VRAM re-allocated, same command lines).
- Build note: `~/git/looped-ws38/build` on borg was gfx1151-ONLY. The patched
  PT-planar tree was rebuilt with gfx1201 into `~/git/looped-ws38/build1201`
  and verified (loads 65/65 layers, stock greedy byte-identical vs CPU and
  vs unpatched).
- Correctness: stock CPU-vs-GPU greedy 2/2 identical; T=1 byte-identity
  looped-vs-stock 5/5. PASS.
- WALL INHERITANCE: **NO**. T=2/T=3, 2048 tok, 3 fixed LCB prompts, MTP off:
  4 EOS + 2 coherent limit runs, tail trigram uniqueness 0.92-0.99, zero
  digit-streams, on both unpatched and patched builds. Confirms the CUDA wall
  was FA-kernel-specific.
- Acceptance curves (MTP on, 2048 cap): FLAT at T=2 and T=3 on both builds
  (slope <= +0.0008/1k tok); aggregate 0.61-0.62 patched, matches Strix.
- Speed ladder (256 tok, median of 2): PATCHED PT-planar build: T=1 126.2,
  T=2 92.3, T=3 75.1 t/s with MTP on -> **2.1-2.2x MTP speedup at every
  depth** (off: 57.9/44.3/35.7). UNPATCHED build REGRESSES with MTP (~0.83x)
  - PT-planar is a hard requirement to ship MTP on gfx1201.
- Native prefill (llama-bench pp512): stock ~955 t/s, looped ~725 t/s.
- VANILLA baseline CLOSED (second window 20:24-20:55Z, 30m45s downtime):
  stock PTQ1_0 decode on build1201, no spec flags, 256 tok median of 3 =
  **57.3 tg t/s** (with pp512 ~955 the full vanilla row is 955/57.3).
- QUALITY CLOSED (second window): n=20 LCB matrix, MTP on, 4096 cap, same
  prompts + validated grader as WS43: **T=2 17/20, T=3 17/20** (3 cap-wall
  fails each, same known-hard 1883_B/1883_C family as Strix; Strix ref
  17/20 / 16/20 - R9700 matches/inherits exactly). Pooled acceptance 0.544
  (T2) / 0.543 (T3); gen-class mean tg 81.1 / 66.9 t/s. Matrix walls:
  657 s / 692 s total for 20 runs each.
- MTP ratio re-check (second window): 2.15/2.12/2.12 (T=1/2/3), acceptance
  0.768/0.705/0.681 - identical to window 1, no drift from merged fixes.
- Caveat closed; remaining note: T=2 patched-vs-unpatched 256-tok outputs
  diverge at char 289 (sampling-neutral decode reordering, not a
  correctness fail - CPU/GPU parity holds).

## Ship table (now)

| target | config | quality | speed | status |
|---|---|---|---|---|
| V100 | T=2 -fa off, no MTP | 15/20, 0 walls | 47.0 t/s | ZERO-RISK SHIP |
| V100 | T=3 -fa off + MTP | 12/20, 0 contamination | 52.7 t/s | **SHIP (WS40)** |
| V100 | T=2 -fa off + MTP | 6/20 in-prefill poison | 63.1 t/s | DO NOT SHIP (WS45) |
| Strix | T=2/T=3 -fa on + MTP | 17/20 / 16/20 | 37.9 / 32.4 t/s | SHIPS (WS38+WS43) |
| R9700 | T=2 -fa on + MTP (PT-planar build1201 ONLY) | **17/20** n=20 LCB (2nd window), accept 0.544 | 92.3 t/s (2.08-2.12x); vanilla base 955 pp / 57.3 tg | SHIPS patched (2026-12-03 windows 1+2); unpatched MTP regresses 0.83x |
| fallback | T=1 + MTP everywhere (V100 -fa on) | - | 81.0 t/s V100 | universal fallback |

## Artifacts (ws39-report canonical table)

Use:
- `looped-omega0-vendorhead.gguf` (6,478,667,808 B) - the vendor-head file
  every perf/quality table in this doc was measured on; best serving head
  (acceptance 0.5484 vs 0.4339 on the self-converted head).
- `looped-omega0-socrates.gguf` (7,938,482,208 B) - canonical base,
  15-tensor head.
- `looped-omega0-mtphead-fix-f32.gguf` / `looped-omega0-mtphead-fix-q4.gguf`
  - the "fix" variants only; q4 costs 0.36 acceptance points.

Do NOT use:
- `looped-omega0.gguf` on the Mac - stale, 14 head tensors, decorrelated head.
- `looped-omega0-mtphead-f32.gguf` / `-q4.gguf` (no "fix") - broken norms,
  4.4 points low.

`tools/loopedqwen-convert/check_head.py` gates EVERY file: head tensor count
+ correlation vs model-mtp.safetensors, non-zero exit on a broken head.
Run it before trusting any GGUF. The head only ships inside looped GGUFs.

Mixer-recal (wk/ws27/recal300 -> looped-mixer-recal-f32.gguf): DEMOTED to
amplifier-role A/B only. The "ternary wall attractor at T>=2" was an FA
artifact (ws32); the CUDA recal depressions were the same artifact, so
"mixer zeroed improves CUDA" was an FA-interaction effect, not mixer
evidence. Metal depth numbers stand unchanged. Artifacts kept, not shipped.

LoopCD stays off by default at both depths (every nonzero omega tried was
harmful or degenerate on ternary weights).

## Commits and issues

Branch `ws1-mtp-map` (socrates ~/git/bhodgens-llama.cpp; pushed to 6f7c80c2c):
- cad1d84e6 MTP NaN draft gate; 6f7c80c2c pending_h carry reset.

Branch `looped-qwen35` (this repo; pushed to aeb11d0b7):
- 47ceb2a21, 3cece4dd2 cross-pass mixer residual identity (the zeroing bug).
- 54730f947, 97bf6c8d8 rs_rollback arch support (261 MiB checkpoint-per-step
  MTP slowdown, proven causal by A/B/A).
- 3bd5725b7 qwen35-looped: create nextn shared_head_norm.
- 1792ece6f m_prev zero-channel NaN reciprocal-free rms_match.
- 91fc109a1 f16 overlay f32 upcast (Metal T>=2 aborts).
- 75a5beae6 warn when -ngl is below the expanded slot count (-v only).
- 5b3ce17a1 config gate expansion (46 checks pass at 6f7c80c2c; the "58" in
  older docs predates ws30-era trims - ws33-report).
- de9c97b6d converter MTP map / head layout / +1.0 norm offsets (parity
  CLOSED); 397c8316b exporter +1.0 norms; 0fe143764 exporter keeps MTP head;
  6dceee999 tiny-fixture LoRA module segment.
- aeb11d0b7 speculative: port of cad1d84e6 + 6f7c80c2c (pushed tip).
- 98ba297e7 docs: per-platform deployment runbook + scripts/looped-run.sh.
- 6184d8b01 docs: final CUDA numbers - FA wall policy, cascade warning,
  decode-path closed (docs/looped-deployment.md).

Push state: ws1-mtp-map pushed to 6f7c80c2c; looped-qwen35 pushed to
aeb11d0b7. Commits AFTER those (98ba297e7 runbook, 6184d8b01 deck-docs, and
this consolidation) are LOCAL, NOT pushed - awaiting user push decision.
Do not push without it.

Issues #1-#6 on bhodgens/prismml-looped-llama.cpp, all OPEN:
1. MTP acceptance collapse at T>=2 long gens - CUDA channel CLOSED by the
   -fa off policy (flat curves); kept open as regression tracker.
2. Ternary adapter recalibration - CLOSED 2026-12-10 (issue #2): O0 re-adjudication
   on the LoRA-live binary, 20 paired medium-40 cells: recal ckpt_200 net -2 vs ship
   adapter (p=0.50) -> NEUTRAL CONFIRMED, do-not-ship stands on valid evidence; O1
   retrain not recommended (plan docs/adapter-recal-plan.md K1). Revisit only for a
   task-driven (RLVR/LCB-signal) adapter objective. Report /Users/caimlas/loopedqwen-o0-report.md.
3. llama-bench: -t 0 asserts on ROCm builds - tooling, open.
4. ggml-hip: flaky pq2_0 MUL_MAT on RDNA (test-backend-ops) - tooling,
  open, not a looped ship blocker.
5. CUDA sm_70: FA rounding amplified by T>=2 feedback into repeat walls -
   ROOT-CAUSED (WS32); interim fix is the -fa off launch policy; real kernel
   fix / BATCH_INVARIANT validation pending.
6. FA-off + MTP cross-request wall leak (T=3 cascade 16/20 dead-from-pos-0)
   - TOP open bug; WS40 fixing; gates the T>1+MTP ship cells.

## Facts that must not be lost

- Read acceptance from `slot print_timing`, cross-checked against JSON draft
  counts. The spec `statistics` line OVERCOUNTS on this arch (same run
  prints 25/61 and 42/61).
- Varying the prompt by a trailing digit steers greedy decoding: suffix "1"
  gave 0.56 acceptance, "2"-"5" gave 0.84. Use genuinely different prompts
  or one fixed prompt.
- A cold first request drafts the prompt region: ~+70 draft tokens at ~1
  point lower acceptance. Discard a warm-up, use a median of 5 (of 3 for
  speed ladders).
- Measure paired IN ONE SESSION. Two sessions nine minutes apart produced a
  phantom 18% gap between configurations that actually tie.
- Co-tenant load halves absolute t/s (WS37 saw 29.8 vs 63.0 paired); only
  same-session paired ratios/ratios-of-medians are trustworthy.
- `-ngl 999` always. Loop expansion makes 113 slots; `-ngl 99` puts 14 on
  CPU at 11x slowdown. The 75a5beae6 warning is `-v`-only: never trust its
  absence.
- A walling request POISONS the server for subsequent requests on this arch
  (FA-on T>=2; and MTP-on T>=2 even with FA-off): later prompts emit
  byte-identical '3'-streams from pos 0. Use a fresh server per cell for any
  wall reproduction (ws32-report).
- Segment decode windows by the per-token logits DtoH memcpy, NOT by
  inter-kernel gaps; gap-based windows leak prefill kernels into decode
  totals - this is how both the "43% launch gaps" and "82% dequant" figures
  were born (ws33/ws37-reports).
- T=1 is adapter-invariant (logit delta 0.00000), so T=1 quality can only
  change via the base model, never via adapter training.
- The 200-step ternary recalibration produced a neutral adapter. Do not
  ship it.
- Conftest fixture fidelity gap (conftest.py:191-211) is a known gap, not a
  bug. Converter parity itself is closed (de9c97b6d).

## Open items, in order

1. WS45: fix the T=2+MTP in-prefill NaN source (issue #6 T=2 branch) -
   GDN gather/conv shift-in r-row writes; content-independent seed puzzle
   unresolved. LAST functional bug. IN PROGRESS.
2. R9700 window: user grants ~30 min Strata/prism-llama pause; watcher
   2558381 auto-fires ~/amd-gates.sh; wall-inheritance confirmation fires
   with it.
3. Optional: BATCH_INVARIANT n=20 + MTP cell to restore FA at T>=2
   (ws32-report open item 2).
4. Push decision for looped-qwen35 (ws1-mtp-map pushed through ec4c88b7a).
CLOSED since last revision: WS40 (T=3 ships, 0/20), WS44 (prompt-cache
theory disproven; ec4c88b7a flush-scrub fix merged 5f9bcb3df), WS38 (Strix
MTP 1.43-2.0x, merged 32c7bd2d3), WS43 (Strix 16/17/16 quality).

Then DONE.
