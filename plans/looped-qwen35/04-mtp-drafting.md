# MTP Drafting on the Looped Graph — Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> Implement ALL tasks below using TDD. Do NOT commit - the orchestrator
> handles all git operations after review. Do NOT use read_file on existing
> source files - explore with search_files or terminal cat. After writing a
> file, do NOT read it back - write once and stop. Report what you built,
> files touched, and any deviations.

## Meta

- **Parent:** ../master.md
- **Scope:** Wire the looped graph as the MTP draft-head source: the existing qwen35 `graph_mtp` path consumes the looped final hidden (post LoopCD + exit layers) and the calibrated MTP sidecar tensors packaged by the converter.
- **Dependencies:** branch 03 COMPLETE (C3-C6 landed)
- **Estimated Context:** 85K
- **Concurrency Group:** B (sequential after branch 03)

## Goal

Greedy decode with MTP drafting ON produces byte-identical output to drafting OFF on the looped model (house byte-equality protocol), on the tiny synthetic GGUF, at T=1 and T=2.

## Context

The MTP head reads the final pre_norm hidden state; on the looped model that state comes from the looped graph (post-exit). The reference ships a calibrated head (v3.1.2, plugin v0.3.5) whose tensors ride the GGUF via the converter's --mtp flag. This leaf's job is WIRING, not calibration: v1 = reuse their calibrated tensors; acceptance-rate OPTIMIZATION is a hardware-phase concern (plan Phase 5). Correctness bar here: byte-equality, plus smoke acceptance > 0 (drafts are sometimes accepted - proves the head is live, not dead).

## Verified Anchors

<!-- grep before use -->

- src/models/qwen35.cpp graph_mtp + build_chain - the existing MTP graph path (ARC-LAB chain note at models.h ~2646)
- src/llama-model.cpp:~2870-2895 - MTP-on-hybrid cache filters (mtp_on_hybrid_qwen at :3150 region)
- nextn tensor creation: qwen35.cpp:116-119 (eh_proj, enorm, hnorm, embed_tokens)
- llama-context MTP chain entry: grep llama_set_mtp_chain
- tools/loopedqwen-convert/convert_looped_qwen35.py --mtp - sidecar tensor names (branch 02)

## Interface Contracts (From Parent)

### What This Leaf Exposes

- Looped MTP graph path: `graph_mtp` variant (or subclass `graph_mtp_looped`) inside qwen35-looped.cpp consuming the looped hidden. Exposed as: `llama_model_qwen35_looped::build_arch_graph` routing LLAMA_CONTEXT_TYPE_MTP to the looped MTP builder.
- Byte-equality test script: `tools/loopedqwen-convert/tests/test_mtp_byte_equality.sh` (llama-cli greedy runs, diff)

### What This Leaf Consumes

- C6 (master): MTP consumption of looped hidden
- Branch 03 outputs: looped graph builders + model class (protected access to its final-hidden computation is the seam - if the final hidden is not exposed, promote ONE accessor to protected, document the diff)
- Converter --mtp tensors: sidecar names recorded by branch 02's converter (read its mapping table; do not guess)

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Locate the hidden-state seam | analysis | n/a | n/a | seam documented: exact qwen35.cpp/models.h line where graph_mtp reads the trunk hidden; looped equivalent identified | Given graph_mtp source; When traced; Then the looped substitution point is stated with file:line |
| T2 | Looped MTP graph builder | Modify: src/models/qwen35-looped.h/.cpp (+ models.h if accessor shim needed) | `cmake --build build-looped --target llama-cli test-looped-config -j8` | n/a (compile) | compiles; MTP context type on looped arch routes to looped builder | Given C6; When LLAMA_CONTEXT_TYPE_MTP on qwen35_looped; Then builder consumes looped final hidden |
| T3 | MTP cache path on looped arch | Modify: factory/memory selection ONLY IF the existing mtp_on_hybrid_qwen filter already covers QWEN35_LOOPED | `grep -n "mtp_on_hybrid" src/llama-model.cpp` - extend the arch list ONLY if the looped arch is missing | load fails for MTP ctx | MTP context creates on a looped GGUF | Given looped GGUF; When MTP ctx requested; Then memory selected correctly (looped arch in the filter list) |
| T4 | Byte-equality harness | Create: tools/loopedqwen-convert/tests/test_mtp_byte_equality.sh | run script on tiny GGUF: T=1 and T=2, drafting on vs off | script absent | outputs byte-identical (diff empty) at both T | Given tiny-looped GGUF; When greedy decode with/without --mtp; Then identical bytes |
| T5 | Acceptance smoke | extend harness | harness prints draft acceptance stats | n/a | acceptance > 0 at T=2 (drafts occasionally accepted); report number | Given drafting on; When decode; Then accepted-draft count > 0 over >= 100 tokens |
| T6 | Sidecar tensor verification | extend harness or a pytest | assert GGUF carries the --mtp tensors with expected names | n/a | names match converter's mapping (read branch 02 converter source for the name list) | Given converted GGUF with --mtp; When header-checked; Then nextn + sidecar tensors present |

## Self-Verification Checklist

- [ ] Byte-equality verified by orchestrator-run diff, not trusted from report
- [ ] Branch 03 files modified ONLY at the documented seam (+ any accessor shim recorded)
- [ ] No calibration/retraining attempted (v1 = reuse sidecar)
- [ ] ASCII comments; LLAMA_LOG; no exceptions in graph code
- [ ] No line-number corruption

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format

1. **Files touched:** [paths]
2. **Verify command + output:** [byte-equality diff + acceptance numbers]
3. **Deviations:** [none / list incl. any shim]

## Review Checklist (For Review Agent)

- [ ] Byte-equality reproduced in-session at T=1 AND T=2
- [ ] MTP routing correct (looped arch never falls into stock graph_mtp with mismatched hidden)
- [ ] Seam diff minimal; qwen35.cpp untouched
- [ ] Acceptance smoke number reported honestly (0 acceptance = report 0 + investigate, do not fake)

Output: APPROVED or specific gaps.

## Notes

- If their sidecar tensor names do not match the GGUF nextn layout, the converter mapping (branch 02) is the adaptation point - record any mismatch; do NOT silently rename in the C++.
- The MTP head consumes hidden AFTER exit layers (spec + C6). If the spec's hidden-state tap point differs from graph_mtp's current tap (pre_norm L63 equivalent), the looped builder taps where the spec says; document the difference from stock in one comment.
- Acceptance on tiny random-weight models will be low; the bar is > 0, not the reference 71-79% (that needs real weights + hardware).
