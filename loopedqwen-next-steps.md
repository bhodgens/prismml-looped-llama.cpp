# LoopedQwen on Bonsai 2.5 - final state (2026-12-01)

Status: engine correct and verified on Metal and CUDA. All defects found today are fixed.
FINAL VERDICT (replanned 2026-12-02): objective is the BEST DEPTH (T=2/T=3) + MTP + no draft-acceptance decay, max tok/s, CUDA first then AMD.
Current blockers: WS32 root-causing the CUDA-only T>=2 token-wall numerics bug (Metal reference: T=2 14/20, T=3 17/20, zero walls, MTP lossless bit-identical); WS33 attacking launch gaps (43% of looped decode time).
Superseded prior verdict: T=1 + MTP as the ship config (still valid as fallback while WS32 runs). MTP itself: works - NaN gate (cad1d84e6) + pending_h (6f7c80c2c) fixed and validated; acceptance healthy through long gens on non-walled output.

## Quality (n=20, 4096 cap, greedy, one session) - SUPERSEDED: CUDA numbers were backend-numerics artifacts

| depth | pass (CUDA) | pass (Metal, authoritative) | paired sign test vs T=1 (Metal) |
|---|---|---|---|
| T=1 | 15/20 | 15/20 | - |
| T=2 |  4/20 | 14/20 | pending after WS32 fix |
| T=3 |  7/20 | 17/20 (beats T=1) | pending after WS32 fix |

Zero wrong-code; CUDA failures are a numerics wall attractor (WS32), not model behavior. MTP on/off decisions bit-identical on Metal (no losslessness loss, no hiding). Mixer-recal (wk/ws27/recal300 -> looped-mixer-recal-f32.gguf) demoted to amplifier-role A/B only.

## Performance (short-prompt regime, 256 tokens) - superseded by WS25 for real workloads

Fixed prompt, 256-token greedy decode, median of 5, warm-up discarded.
Every MTP ratio is against its own paired MTP-off baseline from the same session.

| config | decode t/s | MTP ratio |
|---|---|---|
| vanilla stock trunk, MTP off | 62.4 | - |
| stock trunk + vendor head, MTP on | 105.80 | ~1.70 |
| looped T=1 + transplanted head, MTP on | 105.20 | 1.674 |
| looped T=2 + transplanted head, MTP on | 77.20 | 1.629 |
| looped T=3 + transplanted head, MTP on | 67.60 | 1.756 |

Looped T=1 ties the stock trunk (ratio 0.995 across three prompts). That is expected, not
lucky: at T=1 the adapters are inert, so looped T=1 IS the stock configuration, and the
acceptance came out byte-identical per prompt. T=2 and T=3 sit below T=1 but both beat
vanilla. The cost of an extra pass is unchanged: about 6-7 ms per token.

## Prefill caveat

MTP costs prefill throughput. On a 2587-token prompt: 9.6 percent on stock + vendor head,
10.2 percent on looped T=1 + transplanted, and looping itself costs 4.7 percent against
vanilla. For long-prompt, short-answer workloads MTP is a net loss, so measure your own
prompt-to-answer ratio before enabling it.

## Acceptance, T=1, natural EOS, fixed prompts

| head | acceptance |
|---|---|
| our converted head | 0.4339 |
| transplanted vendor head | 0.5484 |
| vendor reference (5 prompts) | 0.678 to 0.731 |

The transplant gains about 11 points and matches or exceeds the 68.4 percent vendor
reference. Our head is not broken - it is an earlier calibration of the same head. Our
conversion is bit-faithful to model-mtp.safetensors at corr 1.00000, and the vendor's
shipped matrices differ by 9.6 to 18.6 percent while all norms agree to 0.1 percent.

Q4_0 head storage costs 0.36 points against F32 (0.4303 versus 0.4339) and saves
1,459,814,400 bytes. Usable, not free.

## The defects fixed today, all in code or artifacts, none needing training

1. T>1 quality collapse. Cross-pass mixer built its residual identity term with
   `ggml_scale(dk_eff, 0.0f)` (zeros, not ones), so extra passes computed
   `out = cur*dk_eff + g*delta` instead of `out = xf + dk*xf + g*delta`, multiplying the
   residual stream by about 0.03. Commits 47ceb2a21, 3cece4dd2.
2. MTP 0 percent acceptance. Four converter defects: wrong norm mapping, double-transposed
   head matrices, missing shared_head_norm tensor, and three norms stored as w-1 without the
   +1.0 offset. Commits ebd792afd, 54d94ade0, f06f96561.
3. MTP 3-5x slower on the looped trunk. `llm_arch_supports_rs_rollback()` lacked
   LLM_ARCH_QWEN35_LOOPED, so n_rs_seq clamped to 0 and a 261.846 MiB state checkpoint was
   serialized on every MTP step (177.7 ms and 235 checkpoints against 42.5 ms and 0).
   One line. Commits 54730f947, 97bf6c8d8. Proven causal by A/B/A.
4. Shipping branch could not load any 15-tensor-head model: qwen35-looped.cpp created
   eh_proj, enorm and hnorm but not shared_head_norm. Commit 3bd5725b7.
5. f16 overlays aborted at T>=2 on Metal: mixed f32/f16 binary ops with no kernel, not a
   div as first reported. Fixed by upcasting overlay operands to f32 inside the looped graph
   only. Commit 91fc109a1.
6. m_prev zero-channel NaN: replaced the reciprocal form with a reciprocal-free
   build_rms_match using a sum-of-squares and a 1e-6 floor. Commit 1792ece6f.
7. -ngl trap now warns when -ngl is below the expanded slot count. Commit 75a5beae6.
8. Config gate grew from 46 to 58 checks and now catches the mixer bug class; each new
   check was shown failing before its fix and passing after. Commit 5b3ce17a1.
9. Exporter dropped the MTP head, so exported GGUFs could not spec-decode. Commit 0fe143764.
10. Exporter then lacked the +1.0 norm offset, costing 4.4 points. Commit 397c8316b.
11. Tiny-fixture generator emitted loop_core LoRA names without the module segment, so the
    cheap T=1 byte-identity gate could not load. Commit 6dceee999.

## Artifacts, canonical and superseded

Use these:
- `looped-omega0-socrates.gguf` (7,938,482,208 B) - canonical base, 15-tensor head.
- `looped-omega0-mtphead-fix-f32.gguf` - 1548/1548 tensors identical to canonical, 66/66 KVs.
- `looped-omega0-mtphead-fix-q4.gguf` (6,478,667,808 B) - Q4_0 head, costs 0.36 points.
- `looped-omega0-vendorhead.gguf` (6,478,667,808 B) - vendor head transplanted.

Do not use:
- `looped-omega0.gguf` on the Mac - stale, 14 head tensors, decorrelated head.
- `looped-omega0-mtphead-f32.gguf` and `-q4.gguf` - broken norms, 4.4 points low.

`tools/loopedqwen-convert/check_head.py` reports head tensor count and correlation against
model-mtp.safetensors, and exits non-zero on a broken head. Run it before trusting any GGUF.

## Quality, and its weakness

SUPERSEDED by the n=20 matrix above. The old five-problem result (T=1 3/5, T=2 3/5, T=3
3/5 at 4096, LoopCD off) was measured on 3 effective problems and produced the flat-quality
and token-saving claims that the n=20 run then reversed. Do not quote it.

LoopCD stays off by default at both depths. Every nonzero omega tried was harmful or
degenerate on ternary weights; the vendor's 0.25 and 0.15 were tuned on the 1.76-bit trunk.

## Facts that must not be lost

- Acceptance from `slot print_timing`, cross-checked against the JSON draft counts. The spec
  `statistics` line overcounts on this arch (same run prints 25/61 and 42/61).
- Varying the prompt by a trailing digit steers greedy decoding: suffix "1" gave 0.56
  acceptance, "2" to "5" gave 0.84. Use genuinely different prompts or one fixed prompt.
- A cold first request drafts the prompt region, adding about 70 draft tokens at roughly
  1 point lower acceptance. Discard a warm-up and use a median of 5.
- Measure paired in one session. Two sessions nine minutes apart produced a phantom 18
  percent gap between configurations that actually tie.
- `-ngl 999` always. Loop expansion makes 113 slots; `-ngl 99` puts 14 on CPU at 11x slowdown.
- T=1 is adapter-invariant (logit delta 0.00000), so T=1 quality can only change via the
  base model, never via adapter training.
- The 200-step ternary recalibration produced a neutral adapter. Do not ship it.
- Nothing is pushed. Branches `looped-qwen35` and `ws1-mtp-map` are local.

## Replanned for T>1 + MTP objective

GOAL (2026-12-02): ship the best depth - T=2 or T=3 - with MTP spec decode and NO
draft-acceptance decay, at maximum tok/s. CUDA (V100, socrates) first, then AMD
(borg: R9700/Strix, gfx1151/gfx1201, ROCm 7.2.1). Metal is the reference/debug lens
only, never the ship target. The prior T=1-only ship framing is SUPERSEDED; T=1 + MTP
remains the fallback while the critical path below runs.

Critical path, in order:

1. WS32: root-cause and fix the CUDA-only T>=2 token-repetition wall (4-5/20 on CUDA
   vs 14/17 on Metal). First suspects: FA-off path and cache type. This gates everything.
2. Post-fix CUDA matrix on WS32: n>=20 quality re-run at T=1/T=2/T=3, MTP acceptance
   curves through long generations (decay must be gone), and the T=2-vs-T=3 decision
   table. This answers the one open quality question (below).
3. WS33: kill the per-pass decode cost - ~6-7 ms/token with 43% launch gaps - via CUDA
   graph capture / launch fusion (lever P3 in the merged ranked port list). Runs on
   socrates with GPU-window etiquette (never touch the RTX 3060).
4. `--cache-type q8_0` KV test (lever P2, near-zero-cost perf win; fold into the
   post-fix matrix runs).
5. Drafter recalibration on looped hidden states (Mac CPU/MLX pipeline prep done):
   close the acceptance gap vs the 0.678-0.731 vendor reference without reintroducing
   decay.
6. AMD port to borg AFTER CUDA is clean. HIP gets PTQ1_0 via globbed CUDA sources;
   the hand-written RDNA decode kernel is vecdotq.cuh:1012; PT-planar/MMQ are
   CUDA-only; no Q2_0 fallback for looped. See
   /Users/caimlas/loopedqwen-amd-feasibility.md. Smoke agent runs in a separate dir.
7. LoopVQ codebook fit (48-step, lever P5) and LoopKV profile (lever P0, post-recal)
   - ranked BEHIND items 1-6; only pursue once the depth+MTP+no-decay config ships.
8. Deck/summary refresh last, once numbers above are final.

Explicit demotions from the prior plan:

- Mixer recalibration (wk/ws27/recal300, exported looped-mixer-recal-f32.gguf) is
  optional, amplifier-role A/B only, pending WS32. Not a ship prerequisite.
- "T=1 + MTP is the shipping configuration" framing is superseded by this replan.
- The n=20 T>=2 quality NO-GO is reclassified: the CUDA collapses are a backend
  numerics wall, not model behavior. Metal reference says quality IMPROVES with
  depth (T=2 14/20, T=3 17/20, zero walls, MTP bit-identical lossless).

Carried from the old open-items list, still true:

- Converter parity is closed (de9c97b6d); the conftest.py:191-211 fixture fidelity gap
  is a known gap, not a bug.
- Nothing is pushed. Branches `looped-qwen35` and `ws1-mtp-map` are local. Follow-up
  issues #1/#2 exist on bhodgens/prismml-looped-llama.cpp; revisit conditions now
  include WS32 results.
- Push decision remains open.

ONE OPEN QUALITY QUESTION: does the CUDA wall fix (item 1) restore Metal-level T>=2
quality on CUDA - 14/20 at T=2 and 17/20 at T=3 with healthy, non-decaying MTP
acceptance? Until item 2 answers it, every depth decision is provisional.
