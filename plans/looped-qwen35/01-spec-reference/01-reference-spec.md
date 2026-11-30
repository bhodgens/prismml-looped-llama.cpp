# Reference Spec Extraction — Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> Implement ALL tasks below using TDD. Do NOT commit - the orchestrator
> handles all git operations after review. Do NOT use read_file on existing
> source files - explore with search_files or terminal cat. After writing a
> file, do NOT read it back - write once and stop. Report what you built,
> files touched, and any deviations.

## Meta

- **Parent:** ../orchestrator.md
- **Scope:** Extract the exact looped forward-pass math from the loopedqwen reference into a spec doc with file:line citations.
- **Dependencies:** none
- **Estimated Context:** 75K
- **Concurrency Group:** A

## Goal

Produce `docs/looped-qwen35-spec.md`: the machine-checkable spec of the LoopedQwen forward pass that the C++ graph leaf implements verbatim. Every formula traces to a cited file:line in the reference repo.

## Context

Reference repo: https://github.com/jasontitus/loopedqwen (MIT). The canonical math lives in `vllm_looped_qwen38/` (Python). `plugins/looped_qwen38/` (Zig) is the cross-check for LoopCD + entry gate. The adapter checkpoint is v3.1 ckpt_200 (already analyzed; its config is inlined in this brief below).

ckpt_200.json loop_config (verbatim, frozen):
```json
{"core_start": 24, "core_end": 40, "num_passes": 4, "mode": "gated_workspace",
 "mixer_rank": 128, "entry_rank": 128, "lora_rank": 16, "lora_alpha": 32.0,
 "lora_targets": "routing_and_out", "coda_lora_rank": 16, "coda_lora_layers": 12,
 "per_pass_conditioning": true, "fp32_lora_eval": false, "enable_dflash_bridges": false,
 "deep_supervision": true, "grad_checkpoint": true, "max_passes": 8}
```
T_max in the JSON is 4; max_passes 8 explains the [7, S] pass-conditioning shapes (7 slots beyond pass 0).

Adapter tensor families (from the safetensors header, 682 tensors): workspace_entry.{entry_a[128,10240], entry_b[5120,128], norm_a.weight[5120], norm_s.weight[5120], g_mix_base[5120], g_mix_pass[7,5120], g_mix_rem[7,5120], g_state_base, g_state_pass, g_state_rem}; core_steps.N.mixer.{mix_a[128,5120], mix_b[5120,128], norm.weight, gamma[5120], gamma_pass[7,5120], gamma_rem[7,5120], delta_kappa, dkappa_pass[7,5120], dkappa_rem[7,5120]}; core_steps.N.layer.<proj>.{lora_a[16,in], lora_b[out,16], pass_delta[7,16], rem_delta[7,16]}; coda.N.<proj>.{lora_a, lora_b} (12 coda layers).

## Verified Anchors

<!-- Anchors below are confirmed from the HF repo + blog sources; the reference
     CODE anchors (file:line in vllm_looped_qwen38/) are what YOU produce. -->

- vllm_looped_qwen38/ - canonical forward pass (your citations go here)
- plugins/looped_qwen38/plugin.zig, mtp.zig, config.zig - cross-check material
- LoopCD math: h_cd = rms_match(m_last + omega*(m_last - m_ref), m_last), arXiv:2610.02185 Eq. 2

## Interface Contracts (From Parent)

### What This Leaf Exposes

- `docs/looped-qwen35-spec.md` per contract C01-1 in ../orchestrator.md

### What This Leaf Consumes

- Nothing upstream. You clone the reference repo yourself into a scratch dir (NOT inside plans/, NOT committed): use `/tmp/loopedqwen-ref` or the worktree root as `loopedqwen/` gitignored.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Clone reference shallow into scratch | scratch dir | `ls /tmp/loopedqwen-ref/vllm_looped_qwen38` | dir absent | dir present with plugin sources | Given network OK; When clone runs; Then plugin sources exist |
| T2 | Read vLLM plugin forward pass; extract formulas | notes | n/a (analysis) | n/a | every C01-1 section has >=1 file:line citation | Given plugin source; When read; Then formulas extracted with citations |
| T3 | Write docs/looped-qwen35-spec.md | Create: docs/looped-qwen35-spec.md | `grep -c 'file:line\|\.py:' docs/looped-qwen35-spec.md` returns >= 15 | file absent | file present, all 6 sections, >=15 citations | Given T2 notes; When written; Then C01-1 contract satisfied |
| T4 | Resolve "routing_and_out" -> exact proj list | section in spec | `grep -A5 'routing_and_out' docs/looped-qwen35-spec.md` shows per-layer-type list | not yet resolved | authoritative mapping recorded (which projections carry core LoRA + which carry coda LoRA, and why in_proj_qkv appears in ckpt but may map to 2 projections) | Given ckpt tensor families; When cross-read with plugin code; Then mapping is definitive |
| T5 | Pin workspace entry concat order | section in spec | spec states which of [state, x] order feeds entry_a [128, 10240] | order unknown | order stated + cited | Given entry_a shape [128,10240]=2*n_embd; When plugin read; Then concat order pinned |

T3 details - the six required spec sections (contract C01-1):
1. Workspace entry gate: full formula from input hidden + prev-pass state to gated output; where norm_a vs norm_s apply; how g_mix_base/pass/rem and g_state_base/pass/rem combine into the gate scalar/vector; zero-init tanh anchoring semantics.
2. Cross-pass mixer: exact formula h_{p+1} = f(h_p, h0, pass) via mix_a/mix_b low-rank path and gamma/delta_kappa conditioning; what norm.weight normalizes.
3. Pass-conditioning indexing: ckpt stores [7, S] arrays; define the mapping pass p (1-based extra passes) -> array index; what happens at p=0 (identity/no-op expected - confirm from code).
4. LoopCD-Hidden: formula, ref selection per T (T=2: ref=m_0 omega=0.25; T=3: ref=m_{T-2} omega=0.15), thinking-gate behavior (omega=0 when thinking off), rms_match definition (per-token RMS normalize to m_last's RMS).
5. LoRA application points: which projections get core LoRA (with pass_delta/rem_delta pass-gating) vs coda LoRA (no pass gating); how pass_delta/rem_delta enter the effective LoRA (the exact gate formula); lora_alpha=32 scaling placement.
6. Per-pass cache semantics: new KV slot + new GDN state slot per pass; how attention positions/mask are handled on re-passes (same positions re-attended? causal within pass?); what the vLLM hybrid cache does per pass.

## Self-Verification Checklist

- [ ] All tasks implemented
- [ ] Contract C01-1 satisfied: all six sections present, each formula has a file:line citation
- [ ] File at exact path docs/looped-qwen35-spec.md
- [ ] No deviations (or documented)
- [ ] No scope creep; reference clone NOT staged for commit

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format

1. **Files touched:** [paths]
2. **Verify command + output:** [T3/T4/T5 greps]
3. **Deviations:** [none / list]

## Review Checklist (For Review Agent)

- [ ] All six spec sections present with citations (>= 15 total)
- [ ] Formulas are complete pseudocode, not prose hand-waves
- [ ] "routing_and_out" resolved definitively (T4)
- [ ] Entry concat order pinned (T5)
- [ ] Pass-indexing mapping unambiguous for implementers (pass p -> array slot)
- [ ] No reference-repo files committed; no line-number corruption

Output: APPROVED or specific gaps.

## Notes

- If the plugin code and the Zig plugin disagree, the Python plugin wins; record the disagreement in the spec's Notes.
- Do not run vLLM; this leaf is static reading + writing. The golden harness leaf executes the math.
- effort buckets / BPE token-count conditioning from v3.1 exist in the reference; if the forward pass reads them, document where, but mark "port-scope: defer" - our GGUF port targets inference with fixed effort config.
