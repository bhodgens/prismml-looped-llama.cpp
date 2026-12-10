# KVQ band gate + fidelity harness - Implementation Leaf (00T, Phase 0)

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Tests, harness, and measurements ONLY - no production logic. Do NOT commit.
> This leaf GATES the whole tree: it produces the C5b numeric thresholds.
> Report changed files, every measurement verbatim, and RED mode per assertion.

## Meta
- Parent: plans/kvq/master.md (C1-C7 normative; C5/C5b is yours to author)
- Scope: tests/ + scripts/ + tests/kvq-ref.h (CPU codec port). No src/ production edits.
- Dependencies: none (Phase 0)
- Estimated Context: 80K
- **Budget:** wall 70m | tool calls 140 | thinking full
- **Budget exceptions:** borg Strix measurement sweep (~20 min declared bounded run);
  WS50-drift-floor control cell (~10 min) - stall-watchdog exempt while driver logs.
- **Concurrency Group:** solo (Phase 0)
- **Audit references:** #9, link-assessment items 1/9

## Goal
Land the acceptance surface BEFORE any implementation:
1. Port the vendor CPU reference codec + attention (`/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-ref.h`, 317 lines) to
   `tests/kvq-ref.h` verbatim-MIT-attributed - this is the correctness oracle for every later leaf and the
   ONLY way to run vendor kvq math on our fleet (no sm_80+ GPU exists here).
2. Build the teacher-forcing fidelity harness `tests/test-kvq-fidelity.cpp` + `scripts/kvq-fidelity.sh`:
   dump per-position next-token distributions for a config, compute mean KLD + top-1 agreement + flip-margin
   report vs a reference dump. Methodology = link-assessment item 9. Must support: f16-KV (reference),
   q8-KV, and a third mode that runs the CPU codec fit->reconstruct pass over captured KV tensors (the
   "simulated kvq" mode - quantize K/V rows through C3 codec, dequantize, feed back as f16 - no kernels needed).
3. RUN the Phase-0 gate: on ship qwen35_looped weights at >=128K ctx (borg, Strix iGPU host build -
   llama.cpp build with GGML_CUDA off is fine if R9700 build is busy; capture KV at 16 attention layers),
   measure the simulated-kvq band at chunk=8192, K2V1, sinks=4, using the vendor default fitting
   (query-Gram metric). Also measure control cells: q8-KV vs f16-KV (the floor) and the WS50 MTP-drift
   reference if the number exists in prior tree records (else measure T=3-MTP vs T=1 greedy KLD).
4. Author the numeric band: append to master.md "## Contract Amendments" the line
   `C5b: KLD_MAX = <v>, TOP1_MIN = <v>, MARGIN_MAX = <v>` with the measurement table that justifies each
   (you do NOT edit master.md - leaves never edit tree docs; the block goes in your Completion Report's
   "Amendment block" section and the ORCHESTRATOR pastes it into master.md Contract Amendments - posmask
   C1b mechanism). If the band fails to author (our model diverges beyond any acceptable threshold on
   vendor stock), tree status = STOPPED-WITH-EVIDENCE (valid outcome per #9).
5. Gate tests: tests/test-kvq-codec.cpp table skeleton (cases F1-F3 of the Test Gate matrix) that is
   RED-BY-API against missing C1/C3 symbols via a `tests/kvq-stubs/kvq-stubs.h` mirror of master C1/C3
   signatures (flip macro KVQ_API_AVAILABLE when 01 lands real headers).
6. Coexistence check (CA-2): one cell with -fa on + posmask active + simulated kvq - does the f16 mask
   input of the kvq op conflict with posmask's mask==NULL rule? Record ruling into CA-2 block.

## Context
The vendor's CUDA kernels cannot run on socrates (sm_70) or borg (HIP) - their own gate is
`ampere_mma_available` (kvq-survey/kvq-attn.cu:2272). The CPU reference is exact for the codec math and is
what #9's "measure on the vendor branch stock first" reduces to on our hardware. Hadamard note: our K (and
V, qwen35.cpp:832-835) are already rotated in the prism.hadamard basis - measure OQ1 (does K whitening
collapse to near-identity?) with a diagnostic in the harness: report ||F_K - diag||_F / ||F_K||_F on real
captured chunks.

- /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-ref.h - the CPU reference to port (owner: tests/)
- /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/llama-kvq-codec.h - C3 signatures (47 lines)
- /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/theirs-ggml.h:2585-2700 - C1 op contract doc to mirror in stubs
- tests/CMakeLists.txt - exec_tests pattern; add targets here only.

## Verified Anchors
- [ggml/include/ggml.h:224] GGML_MAX_SRC = 10 - stub op uses all slots, no room for surprises
- [src/models/qwen35.cpp:832-835] Kcur/Vcur llama_mul_mat_hadamard - the rotation basis claim
- [src/models/qwen35.cpp:19-23] is_recr_impl / full_attn_interval=4 - the 16/64 attention-layer count
- [scripts/posmask-parity-gpu.sh] - activation-proof + paired-cell scripting pattern to copy
- [tests/test-flash-attn-posmask.cpp] - stub-header + RED-BY-API pattern to copy
- [common/arg.cpp:2464] -ctk block - CLI precedent for --kvq flags (03 builds them; you only note)
- /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/posmask-survey/kvq-algorithm.md (196 lines) - algorithm doc; chunk/prefetch numbers

## Interface Contracts (From Parent)
### What This Leaf Exposes
The fidelity harness CLI contract: `kvq-fidelity --dump <config> --out <ndjson>` and
`kvq-fidelity --compare <a.ndjson> <b.ndjson> [--max-kld V --min-top1 V]` -> exit 0/1 + table.
Consumed by 02a/02b/06 (correctness), 07 (band gates). Plus: frozen C5b numbers via orchestrator,
CA-2 ruling, OQ1/OQ2/OQ5 measurements.
### What This Leaf Consumes
C1/C3 as stubs (RED-BY-API allowed); C5/C5b mechanism; C6 (not yet - kernels absent).

## Tasks
| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---|---|---|---|---|---|---|
| T1 | Port CPU reference + fit math | Create: tests/kvq-ref.h; Modify: tests/CMakeLists.txt | `cmake --build build --target test-kvq-codec` | compiles | compiles | Given vendor kvq-ref.h; When ported with attribution header; Then it stands alone (no src/ deps) |
| T2 | test-kvq-codec table skeleton + stubs | Create: tests/test-kvq-codec.cpp, tests/kvq-stubs/kvq-stubs.h | `ctest -R kvq --build-and-test` (worktree) | RED-BY-API (record list) | green once 01 lands | Given stubs mirror C1/C3; When real headers absent; Then tests fail to compile/assert RED, never silently skip |
| T3 | Fidelity harness (dump/compare) | Create: tests/test-kvq-fidelity.cpp, scripts/kvq-fidelity.sh | `scripts/kvq-fidelity.sh --self-test` | - | self-test: identical dumps -> KLD 0, top1 1.0 | Given two dumps of same config; When compare; Then exit 0 with KLD~0 |
| T4 | Simulated-kvq mode (codec roundtrip in-graph) | Modify: tests/test-kvq-fidelity.cpp | part of T3 | - | band numbers print | Given captured KV; When fit K2V1 + reconstruct; Then attention runs on reconstructed f16 - deltas vs f16ref measurable |
| T5 | Phase-0 measurement sweep on borg | Create: scripts/kvq-band-sweep.sh; run remote | `scripts/kvq-band-sweep.sh` (borg, ~/git/kvq-eval, unique port) | - | C5b table with >=3 ctx depths (32K/128K/256K) x {q8 floor, simulated kvq} | Given ship weights; When sweep; Then evidence file kvq-band.json + summary in report |
| T6 | OQ1/OQ2/OQ5 + CA-2 diagnostics | Modify: scripts/kvq-fidelity.sh (+ notes in report) | included in T5 run | - | whitening-offdiag ratio printed; V-norm structure checked; their test logic vs CPU ref agreement stated | Given harness; When diagnostics on; Then each OQ gets a numeric or documented answer |

## Self-Verification Checklist
- [ ] All tasks done; harness self-test passes; sweep actually ran (paste real numbers, not placeholders)
- [ ] C5b proposed values justified by measured bands (never copy vendor 0.0082 blindly - justify vs our model)
- [ ] Stubs compile-isolated: `KVQ_API_AVAILABLE` path compiles against real headers when 01 lands
- [ ] No production src/ or ggml/ files touched
- [ ] MIT attribution kept in kvq-ref port; ASCII
- [ ] Cross-refs resolve: every contract ID cited exists in master.md

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format
1. **Files touched:** every created/modified path
2. **Verify command + output:** last 20 lines per command; the FULL C5b measurement table
3. **Deviations:** none / list with rationale
4. **Amendment block:** exact text for master.md Contract Amendments (C5b + CA-2 + OQ answers)

## Review Checklist (For Review Agent)
- [ ] Every task row implemented; measurements are from real runs (evidence files exist on borg)
- [ ] C5b numbers defensible: band sits between the q8-vs-f16 noise floor and the failure cliff
- [ ] Harness methodology = teacher-forcing KLD + top-1 (no LLM judges) per item 9
- [ ] No gate-test weakening; stubs match master signatures byte-for-byte
Output: APPROVED or specific gaps.

## Notes
- STOP branch: if even the most forgiving defensible band shows catastrophic divergence (top-1 < 0.90 at
  128K on our model), report STOP-RECOMMENDED with the table; the orchestrator files evidence on #9 and the
  tree closes as STOPPED-WITH-EVIDENCE - that is a VALID outcome, do not lower the bar to keep going.
- If the R9700 build is occupied on borg, the CPU-only (Strix/hip:1 or plain) build is acceptable for
  measurements; timing cells are NOT this leaf's job.
