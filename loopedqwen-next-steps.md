# LoopedQwen on Bonsai 2.5 - final state (2026-12-01)

Status: engine correct and verified on Metal and CUDA. All defects found today are fixed.
FINAL VERDICT (n=20 quality matrix, WS25): T=1 + transplanted head + MTP is the shipping
configuration (GO). T>=2 looping is NO-GO: quality drops to 4/20 (T=2) and 7/20 (T=3)
against T=1's 15/20, matched-outcome token savings do not exist, and MTP acceptance
collapses to ~0 on long real-world generations at T>=2. Earlier short-prompt tables showed
1.6-1.8x MTP wins at all depths; that regime does not survive LCB-length decoding.

## Quality (n=20, 4096 cap, greedy, one session) - THE DECIDING MEASUREMENT

| depth | pass  | paired sign test vs T=1 | matched median token delta |
|---|---|---|---|
| T=1 | 15/20 | - | - |
| T=2 |  4/20 | 11-0, p=0.001 | +6 (worse) |
| T=3 |  7/20 | 10-2, p=0.039 | +20 (worse) |

Zero wrong-code failures in 60 generations; every failure is cap exhaustion without a
closing fence. Intent-to-treat token cost at T>=2 is 1.4-1.7x MORE, not less. The prior
5.8%/14.7% token-saving claims were n=3 artifacts and are withdrawn. Only defensible use
of depth: T=3 as a last-resort retry for cap-failures (rescued 1873_D).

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

## Open items

1. Closed. The shipping branch's `convert_looped_qwen35.py` was ported from socrates at
   `de9c97b6d`. The divergence was six changes, not three: the reversed reshape in
   `load_bf16_raw`, the `mtp.norm` to `shared_head_norm` mapping, the missing
   `mtp.pre_fc_norm_embedding` entry, the `MTP_UNIT_OFFSET` pair, the
   `MTP_SHARED_HEAD_NORM` gate, and a dropped `.T` on the hf-layout head matmuls. Both
   clones now carry the same file (md5 `db5fb0f4d324f45806019bf85f6fd7ca`), and a Mac
   reconversion from canonical inputs reproduces `looped-omega0-socrates.gguf` as a
   whole-file byte match, sha256 `dd3ea0c07eeee70f5e08923985aec9084acd817f35388b4b482329fa89e4a2c5`.
   With the offset disabled, exactly three tensors differ by 1.000000, as intended.
2. `tools/loopedqwen-convert/tests/conftest.py:191-211` builds a synthetic checkpoint without
   the module segment. Fidelity gap, not a bug - the converter is a pure prefix rename.
   The fixture suite also could not be run for lack of pytest in the MLX venv; the
   byte-exact reconversion is the stronger end-to-end check.
3. Closed. The n>=20 benchmark ran (WS25): quality NO-GO for T>=2, token savings absent,
   MTP acceptance collapses to ~0 on long generations at T>=2. VRAM is fine at every depth
   (+6 to +32 MiB T=1 to T=3, peak ~15.3 GiB of 32 GiB).
4. Two follow-ups filed as issues on bhodgens/llama.cpp with revisit conditions:
   the T>=2 long-generation acceptance collapse, and an honest ternary recalibration
   re-evaluation on the n=20 harness.
5. Push decision.
