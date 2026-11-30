# Spec + Reference Capture (goldens, tensor mapping) — Implementation Orchestrator

> **For the executing agent:** You are the orchestrator for this tree node.
> Your job: (1) dispatch implementation agents, (2) review their work,
> (3) re-dispatch if incomplete, (4) track completion.
> Do NOT implement code yourself. All implementation happens in leaf agents.
> Full operational detail: skill `hierarchical-plan-execution`.

## Meta

- **Role:** Branch
- **Parent:** ../master.md
- **Children:** 2 leaves
- **Scope:** Produce the machine-checkable spec of the looped forward pass (from the loopedqwen Python/Zig sources) and the golden-output fixtures that every downstream leaf diffs against.

## Goal

Freeze the forward-pass semantics: exact workspace gate formula (incl. the 10240-wide entry concat order), mixer formula, pass-conditioning slot indexing, LoopCD math, LoRA target mapping ("routing_and_out"), and per-pass cache semantics. Emit golden tensors (.npy + sha256 + a manifest) for fixed inputs at T=1/2/3 from the reference implementation running on CPU torch.

## Architecture

Leaf 01 reads the reference code (clone jasontitus/loopedqwen into the worktree as an UNTRACKED directory - never committed) and writes the spec doc. Leaf 02 builds the golden harness (tiny synthetic Qwen3.8-shaped model, CPU torch, fixed seed), runs the vLLM plugin math on it, and stores fixtures. Fixtures land in `tools/loopedqwen-convert/tests/goldens/` (small tensors only; full-size goldens stay out of git - manifest carries sha256 of the big tarball parked in /tmp).

## Interface Contracts

### C01-1: Spec document

```
Path: docs/looped-qwen35-spec.md (committed)
Must contain, each as exact pseudocode + tensor shapes:
  - workspace gate: inputs (state, gate_input) concat order -> entry_a/b path -> norm -> gate scalar form
  - cross-pass mixer: h_next = mix(h_p, h0, pass) with mix_a/b low-rank path + gamma conditioning
  - pass-conditioning indexing: which slot of pass_delta/rem_delta/g_mix_pass/gamma_pass is read at pass p (ckpt stores [7, S]; pass p in 1..7 reads index p-1; pass 0 = identity)
  - LoopCD-Hidden: m' = rms_match(m_last + omega*(m_last - m_ref), m_last); ref selection per T (T=2: ref=m_0 omega=0.25; T=3: ref=m_{T-2} omega=0.15; omega=0 when thinking off)
  - LoRA target map: "routing_and_out" -> exact proj list per layer type
  - per-pass cache semantics: new slot per pass for KV and GDN state; attention mask/pos handling per pass
Owner: 01-reference-spec.md; Consumers: all leaves in 02/, 03/ branches + 04, 05
```

### C01-2: Golden fixtures

```
Dir: tools/loopedqwen-convert/tests/goldens/
Contents (synthetic tiny model, n_embd=64, 8 layers, core layers 2..5, T_max=4
scaled shapes - all shapes documented in manifest.json):
  manifest.json          # seed, shapes, per-file sha256, torch version
  t1_*.npy t2_*.npy t3_*.npy   # per-layer hidden states, workspace states, final logits
  inputs.json            # the exact token sequences + config used
Owner: 02-golden-harness.md; Consumers: 03 branch graph leaf, 05-validation.md
```

## Child Document Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 01 | 01-reference-spec.md | leaf | none | 75K | A |
| 02 | 02-golden-harness.md | leaf | 01 (spec frozen first) | 90K | B |

## Dispatch Protocol

For each concurrency group, in dependency order.

### Phase 0: Test Gate

This branch's product IS verification material. Gate: 02's harness self-test (runs the reference math twice, asserts determinism + shape conformance). Covered by 02's tasks; no separate test leaf. Branch reaches TESTS_VALIDATED when 02's self-test passes in-session review.

### Phase 1: Dispatch 01 (spec)

Dispatch 01 alone. Review: spec formulas must trace to cited file:line in the reference repo; every ckpt_200.json field explained; LoRA target map resolved.

### Phase 2: Dispatch 02 (goldens)

Dispatch 02 after 01 REVIEWED. Review: run the harness script in-session; verify manifest hashes match files; shapes match spec.

### Phase 3: Integration

Commit docs/looped-qwen35-spec.md + goldens dir + harness script. Report COMPLETE to root.

## Review Checklist

The orchestrator (main model) verifies each child in-session:

- [ ] All tasks from the leaf document are implemented
- [ ] Contracts C01-1/C01-2 satisfied exactly
- [ ] Spec formulas cite reference file:line (no uncited math)
- [ ] Golden fixtures reproduce: re-running harness script yields same sha256s
- [ ] No debug artifacts; no reference-repo files committed
- [ ] No line-number corruption in any written file

Output: APPROVED or a list of specific gaps.

## Coding Conventions

- Python 3, torch CPU only, numpy, safetensors. No new deps.
- Pseudocode in the spec uses numpy-style notation, one formula per line.
- Do NOT commit the loopedqwen reference clone; it is a scratch checkout.
- Do NOT modify any src/ or ggml/ file in this branch.

## Requirement Traceability

| Req | Source | Plan element | Verified by |
|-----|--------|--------------|-------------|
| R1 (root R4, R6 basis) | v2 plan Phase 1 | 01-reference-spec.md | spec review |
| R2 | v2 plan Phase 1 golden harness | 02-golden-harness.md | harness self-test |

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 01-reference-spec.md | PENDING | 0 | |
| 02-golden-harness.md | PENDING | 0 | |

## Integration Test Plan

1. `python3 tools/loopedqwen-convert/tests/goldens/make_goldens.py --check` re-runs determinism check (or equivalent script path from leaf 02).
2. Spec doc exists at docs/looped-qwen35-spec.md with all six required formula sections.
3. `git status` shows no loopedqwen/ clone files staged.

## Test Gate

Gate: harness determinism self-test (leaf 02). No separate test leaf - this branch produces verification material itself.

| # | Feature | Source | Gate | Status |
|---|---------|--------|------|--------|
| G1 | Spec formulas cited | C01-1 | review checklist | PENDING |
| G2 | Golden determinism | C01-2 | harness self-test | PENDING |

## Frozen Documents

Leaf documents freeze at dispatch. Corrections ride dispatch context as dated addenda.

## Notes

- The reference vLLM plugin (vllm_looped_qwen38/) is the canonical math. The MLX Zig plugin is cross-check material for the LoopCD + entry-gate semantics only.
- Reference repo: https://github.com/jasontitus/loopedqwen (MIT). Clone shallow.
- If the vLLM plugin cannot run on CPU torch, leaf 02 may implement the math directly from leaf 01's spec with the plugin's own invariant tests as the oracle - record which oracle was used in manifest.json.
