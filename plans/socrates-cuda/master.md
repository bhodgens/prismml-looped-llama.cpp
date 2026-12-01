# LoopedQwen CUDA Deployment to socrates (V100 + 3060) — Implementation Orchestrator (ROOT)

> **For the executing agent:** You are the orchestrator for this tree node.
> Your job: (1) dispatch leaf agents, (2) review their work, (3) re-dispatch if
> incomplete, (4) track completion. Do NOT implement code yourself.
> Full operational detail: skill `hierarchical-plan-execution`.

## Meta

- **Role:** Root
- **Parent:** none
- **Children:** 6 branch/leaf documents
- **Scope:** Deploy the completed qwen35_looped port (branch `looped-qwen35` @ f503d8f2e on github.com/bhodgens/llama.cpp) to host `socrates` (V100 32GB + RTX 3060 12GB, CUDA 12.0), verify CUDA build + T=1 identity, smoke T=1/2/3 decode, wire MTP drafting end-to-end, run the first real quality spot check, and profile for Phase 4.

## Goal

The port compiles and runs on M2 Ultra (CPU/Metal) with a tiny fixture. It has never been compiled on CUDA, loaded real Bonsai 2.5 weights on NVIDIA hardware, or produced a quality number. This tree closes those gaps on socrates and produces the decision data for Phase 4 (fusion) and Phase 5 (MTP).

## Environment facts (recon verified 2026-11-30)

- `ssh socrates` works with BatchMode (no interaction).
- GPUs: Tesla V100 32GB (sm_70) + RTX 3060 12GB (sm_86). NOT a 3090.
- CUDA toolkit 12.0, 12 CPU cores, 46 GB RAM.
- Disk: /home 91 GB free - sufficient (clone 0.5 GB + build ~3 GB + GGUF 7.9 GB).
- SSH auth to github.com works as user `bhodgens` (repo is private, SSH required).
- Existing stale clone: `~/git/llama.cpp-prismml` (upstream prism, old). Clone fresh from `git@github.com:bhodgens/llama.cpp.git` branch `looped-qwen35`.
- House eval harness: `~/llm-benchmarks/` (has v100-2026-10 result dirs).
- Adapter artifacts NOT on socrates; looped GGUF NOT on socrates. Both must be scp'd from this Mac (paths below).
- **3060 constraint:** 12 GB VRAM cannot fit the 27B model at T>=2 (weights 7 GB + KV). V100 is the primary target; 3060 optional small-context only.

## Key artifacts on this Mac (source for scp)

- Looped GGUF (F32 overlay): `/Volumes/LLMs/prism-ml/Ternary-Bonsai-2.5-27B-PTQ1_0-looped-f32.gguf` (7.94 GB) - PREFERRED (F16 overlay causes a dtype abort in a binary op on CPU; f32 avoids it on any backend).
- Looped GGUF (F16 overlay): `/Volumes/LLMs/prism-ml/Ternary-Bonsai-2.5-27B-PTQ1_0-looped.gguf` (7.82 GB).
- Base GGUF: `/Volumes/LLMs/prism-ml/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (6.0 GB) - needed for the T=1 identity comparison (stock vs looped at T=1).
- Adapter ckpt: `/Volumes/LLMs/prism-ml/loopedqwen-adapter/v3.1__ckpt_200.safetensors` (251 MB).
- MTP sidecar: `/Volumes/LLMs/prism-ml/loopedqwen-adapter/model-mtp.safetensors` (849 MB).
- ckpt json: `/Volumes/LLMs/prism-ml/loopedqwen-adapter/v3.1__ckpt_200.json`.

## Verified working state (M2 Ultra, 2026-11-30)

- `LLAMA_LOOPED_PASSES={1,2,3,4} llama-cli -m <looped-f32.gguf> -ngl 99 -st` -> rc=0, generation runs (0.8 t/s gen at T=3, Metal).
- Stock qwen35 Bonsai GGUF loads + generates (T=1 reference).
- 46/46 C++ gate checks, 7/7 converter tests.

## Interface Contracts

### C1: socrates workspace layout

```
~/git/bhodgens-llama.cpp          # fresh clone of bhodgens/llama.cpp, branch looped-qwen35
~/git/bhodgens-llama.cpp/build-cuda   # CUDA build dir (GGML_CUDA=ON)
~/models/bonsai-looped-f32.gguf   # scp'd looped GGUF
~/models/Bonsai-PTQ1_0-stock.gguf # scp'd base GGUF (T=1 identity reference)
~/models/loopedqwen-adapter/      # ckpt_200.safetensors, model-mtp.safetensors, ckpt_200.json
```

### C2: runtime knob (frozen)

```
LLAMA_LOOPED_PASSES=<1|2|3|4>   env var; default = GGUF loop.count (4); ternary cap 3 recommended
-ngl 99                          full offload to V100
-st                              single-turn, exits after generation
```

### C3: success criteria

```
S1: CUDA build compiles clean (llama-cli + test-looped-config + llama-perplexity)
S2: test-looped-config passes on socrates (46 checks)
S3: looped GGUF loads on V100 at T=1..3 (rc=0)
S4: T=1 decode output == stock Bonsai decode output (byte-identical, -st, --no-display-prompt)
S5: t/s recorded for T=1/2/3 (prompt eval + generation)
S6: MTP: llama-cli with sidecar-enabled GGUF runs graph_mtp decode rc=0 (acceptance rate recorded if > 0)
S7: LCB spot check: 5 problems x T=1/2/3 scores recorded in ~/llm-benchmarks/results/
```

## Child Document Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 01 | 01-cuda-bringup/orchestrator.md | branch | none | — | A |
| 02 | 02-artifact-sync.md | leaf | none | 30K | A |
| 03 | 03-smoke-perf.md | leaf | 01 S1-S2, 02 | 45K | B |
| 04 | 04-mtp-drafting.md | leaf | 03 S3 | 60K | C |
| 05 | 05-quality-spotcheck.md | leaf | 03 S3 | 55K | C |
| 06 | 06-phase4-profile.md | leaf | 03 S5 | 50K | C |
| 07 | 07-closeout.md | leaf | 04,05,06 | 25K | D |

02-artifact-sync is a plain leaf (not a branch): one scp batch + checksum verify.
Leaves 04/05/06 are independent once 03 passes - dispatch together.

## Dispatch Protocol

1. **Wave A (parallel):** dispatch 01 (branch: CUDA bring-up) + 02 (artifact sync). These are independent: 01 clones/builds code, 02 transfers data.
2. **Wave B:** dispatch 03 (smoke + perf) when 01 reports S1+S2 and 02 completes.
3. **Wave C (parallel):** dispatch 04 + 05 + 06 together when 03 reports S3.
4. **Wave D:** dispatch 07 (closeout: push updated code from socrates if fixes were made, worktree removal on Mac).
5. Every leaf works ON socrates via `ssh socrates '<cmd>'` (BatchMode verified). Long builds may take 10-20 min - use generous timeouts, never kill mid-build.
6. Every leaf reports in its Completion Report: commands run, rc, key numbers, and a Discovered issues section (may be empty).

## Review Checklist

- [ ] Claims verified by orchestrator re-running the command or reading the log file (never trust report text alone)
- [ ] All numbers recorded in the results file specified by the leaf
- [ ] No source edits on socrates outside the leaf's declared paths
- [ ] Failures reported honestly (SKIP with reason is acceptable; fake PASS is not)

## Coding Conventions

- Remote commands: `ssh -o BatchMode=yes socrates '<cmd>'`
- Build: `cmake -B build-cuda -DGGML_CUDA=ON -DGGML_NATIVE=ON && cmake --build build-cuda --target llama-cli test-looped-config llama-perplexity -j12`
- Run: `-ngl 99 -st --no-display-prompt` for deterministic capture
- Results: append to `~/llm-benchmarks/results/looped-cuda-<date>.md` on socrates

## Requirement Traceability

| Req | Source | Plan element | Verified by |
|-----|--------|--------------|-------------|
| R1 | "run this on socrates on the V100 and 3060" | 01, 03 | S1-S5 |
| R2 | "MTP drafting end-to-end" | 04 | S6 |
| R3 | "quality spot check" (item 1) | 05 | S7 |
| R4 | "phase-4 profile" (item 2) | 06 | perf table |
| R5 | worktree closeout (item 4) | 07 | worktree gone |

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 01-cuda-bringup/ | PENDING | 0 | |
| 02-artifact-sync.md | PENDING | 0 | |
| 03-smoke-perf.md | PENDING | 0 | |
| 04-mtp-drafting.md | PENDING | 0 | |
| 05-quality-spotcheck.md | PENDING | 0 | |
| 06-phase4-profile.md | PENDING | 0 | |
| 07-closeout.md | PENDING | 0 | |

## Integration Test Plan

Final gate: 07-closeout runs the full sweep on socrates (S1-S7 all green or explicitly SKIPPED with reason), verifies bhodgens/llama.cpp remote tip includes any socrates-made fixes, and confirms local worktree removal.

## Test Gate

Ops/deployment tree (remote execution, no new source code except leaf-04 fixes): the Test Gate is the S1-S7 criteria in C3, verified per-leaf.

| # | Feature | Gate | Status |
|---|---------|------|--------|
| S1-S7 | see C3 | per-leaf | PENDING |

## Notes

- 3060 (12 GB) is secondary: T=1 only, 4k context, if it fits. Do not force it.
- If CUDA compile errors appear, fix them ON SOCRATES in the leaf, commit to bhodgens/llama.cpp from socrates, and record in the report.
- The F16-overlay GGUF has a known binary-op dtype abort (f32 x f16) on CPU; F32-overlay GGUF is the safe artifact. If F16 is tried on CUDA, expect the same abort -> use f32.
- known T=4 issue: slot-19 crop bug fixed on looped-qwen35 but T>=4 remains out of product scope (ternary cap T<=3).
