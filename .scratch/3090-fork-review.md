# 3090/Ampere fork-lineage deep-dive review

Date: 2026-12-15. Scope: maintained llama.cpp fork lineages with real SM_86 (RTX 3090) CUDA perf
work, inspected at the code/commit level via `gh api` and the local git mirror of ggml-org master.
Target: our fork `looped-qwen35` (HEAD `c4d940b39`), kvq 2-bit KV custom kernels
(`ggml/src/ggml-cuda/kvq-attn*.cuh`, `kvq-coarse-sm70.cu`), posmask FA dispatch hooks.

## 0. Our fork's position vs upstream (context for everything below)

- Merge-base with `ggml-org/llama.cpp` master: `d854d98bae` ("cuda : use std::string instead of VLA
  for archName", 2026-10-26).
- Since that base: upstream moved **1473 commits**; our fork added **766** (looped/MTP, kvq, posmask).
- We are therefore ~50 days / 1473 commits behind upstream CUDA perf work. A cherry-pick strategy
  alone will not converge; see the ranked list and the rebase recommendation in section 4.
- kvq does **not** replace the FA path wholesale: it is a separate op (`GGML_OP_KVQ_ATTN`) with its
  own kernels and per-cc gates. But it (and posmask) touch shared files upstream perf commits also
  touch:
  - `fattn.cu` lines ~691-710: posmask visibility/dispatch gating inside kernel selection
    (vec/tile/mma families).
  - `fattn-tile.cuh`: posmask predicate copy (tile family).
  - `fattn-posmask-{launch}.cuh`: custom instance family (dense f16 K/V only, ncols2==1).
  - `cp-async.cuh`: kvq SIMT staging shim.
  - `top-k.cu`: kvq score-topk path.
  - `ggml-cuda.cu`: op dispatch + supports_op wiring.
  - kvq total ~3.8k LOC; upstream has **zero** kvq files (no conflict at file level, only at hook
    points above).

## 1. ggml-org/llama.cpp master: upstream perf commits (2026-08 .. 2026-12) that apply to a 3090

332 commits touched `ggml/src/ggml-cuda` in the window; ~30 touch the FA/MMQ/MMVQ hot paths. Filtered
for SM_86 relevance (Blackwell-only, HIP-only, and RDNA-only items excluded):

### FA / flash-attention path (interacts with our posmask + kvq hooks)

| Commit | Date | What | 3090 value | Conflict risk with kvq/posmask |
|---|---|---|---|---|
| `fe1563f36b` | 12-14 | q4_0/q8_0 K/V in the **tile** kernel (+ new template instances) | High if we run FA-tile with quant KV; conceptually the same niche kvq occupies for 2-bit | Medium-high: fattn.cu dispatch + tile instances; our posmask gates sit in the same dispatch region |
| `499cfcc9db` | 12-13 | FA mask scan reads a mask shared by every sequence (correctness + OOB fix in `flash_attn_mask_to_KV_max`) | Correctness; fixes skipped keys / illegal access with shared masks | Low: small edit in `fattn-common.cuh`; our fork's copy already has the compact-mask infra region, manual review needed |
| `4a32c88fe9` | 12-13 | constant V load length when head dim unpadded (mma) | Small decode win | Low: kernel body only |
| `9b2d8001a3` | 12-07 | sparse FA decode for q8_0 K/V cache | Relevant if q8 KV + sparse mask used | Medium: edits fattn.cu + fattn-common.cuh where posmask gating lives |
| `786da85942` | 11-28 | consistent ncols2 selection for mma FA | Removes suboptimal tile picks; decode+prefill | Medium: fattn.cu selection logic near our gates |
| `054a1babf3` | 11-17 | rotate K/V read order for L2 hit rate (mma) | Direct 3090 decode win, L2-bound at large KV | Low: loader body inside fattn-mma-f16.cuh |
| `94a1e4b722` | 11-25 | refactor & dedupe FA data loading (75 files) | Enabler for several later FA commits | High as a cherry-pick; only sensible inside a full sync |
| `2a335259ca` | 11-26 | FA with indexed bias (new API) | Only if we need indexed bias | Medium |
| `5b1ba66b59` + `386e41466b` | 12-01 | read K/V through `kv_rows` in vec FA + faster f16 conversion under kv_rows | Large-context decode win for multi-seq unified KV | Depends on `1b6935b227` infra |
| `1b6935b227` | 11-03 | `flash_attn_ext_rows`: unified KV for multi-seq (49 files, +1205) | Major for multi-seq serving on 24 GB | Do NOT cherry-pick; fold into full rebase |
| `9e213cd933` | 12-02 | no `__restrict__` in FA vec helpers with PDL | Correctness under PDL | Low |

### Matmul path (MMQ/MMVQ/MMVF/MoE) - no kvq overlap, cleanest wins

| Commit | Date | What | 3090 value | Conflict risk |
|---|---|---|---|---|
| `7ec7912a93` | 12-08 | MMQ stream-k: walk column tiles outermost | Prefill win on 82 SMs | Medium: our `mmq.cuh` diverged (kvq does not touch it; churn only) |
| `4530d1c836` | 12-12 | keep MUL_MAT_ID tiles contiguous per expert | MoE decode/prefill win (Qwen MoE is our main model class) | Medium-low |
| `1e9833634c` | 12-08 | specialize mm_ids_helper for n_expert_used==1 | Small decode win | Low |
| `87fc32a540` | 12-12 | MMVF for F32 matrices of few rows at small batch | Decode win for f32 mat-vecs | Low |
| `1f073164f9` | 12-15 | one warp per row for BF16 mat-vecs with short rows | Decode win if BF16 resident tiles used | Low |
| `96ffc6887f` | 12-15 | fuse BF16 residual into MMVQ/MMVF | Decode win, removes a pass | Low-medium |
| `8d406b03ce` | 12-13 | write q8_1 rows of RMS_NORM*w for matmuls that read it | Removes redundant quantization per matmul | Medium (touches common helpers) |
| `d277087825` | 12-13 | faster BF16 RMS_NORM for 2049-4096 rows | Small | Low |
| `019951ec44` | 12-01 | one thread per row softmax/sum_rows on short rows | Decode latency | Low |
| `17580c6f2b` | 11-28 | fix dp4a MMQ compiler hint for CUDA 13 | Compile-correct perf on CUDA 13 | Trivial |
| `2cbfc3cf34` | 11-18 | SKU-aware FP16/BF16 accumulation gating | Allows F16 acc where safe on 3090 | Low-medium |
| `509468d5aa` | 12-02 | MMVQ nwarps for Pascal DP4A | **N/A**: sm_60 only | - |
| `622b721547`, `94f17f659f`, `8f50b1db9a` (F8/NVFP4) | Dec | NVFP4/F8 few-row MMQ | Blackwell-oriented; F8_E4M3 needs sm_89+ for TC benefit | Skip for now |

Not applicable to 3090: all RDNA2/3/4 MMVQ-MMQ crossover tuning (`0bc838c75c`, `10e2aca034`,
`e73bdeb343`, `fda623ac3b`, `0b5be7e4a2`), CDNA/GCN sparse fattn, Blackwell tile widening.

## 2. Fork lineages with real 3090/Ampere CUDA perf work

### 2.1 JakeATX/llamAmpere - the strongest sm_86-specific lineage

- **Recency:** very active; last commit 2026-12-15 (daily), v0.9.0.5 released 12-15. 588 stars.
- **License:** MIT (verified via license API).
- **Lineage:** NOT a GitHub fork (independent repo, re-homed from "mainline v1.0" per README).
  Cross-repo compare against ggml-org is a 404, so delta-vs-upstream had to be judged from commit
  content: it carries mainline feature flow (Inkling 2, Qwen4exp-style QSA, DSV4 HC, BF16 paths) at
  roughly upstream pace, plus a large proprietary-ish kernel stack on top.
- **The 3090 work is real code, not marketing:**
  - `fattn-sjkvarn-*` - about 40 files: 4-bit SJ-KVaRN KV-cache FA kernels (trellis formats,
    compact tiles, stream decode, direct verify, GQA-12 lowbits, swizzle, prefill512, QSA-fused).
    `fattn.cu` in their tree is 273 KB and routes through SJ-KVaRN everywhere (verified by reading
    the dispatch code: env-tunable route selection, in-kernel rotation, F16-mask requirement for
    direct/stream paths).
  - `ai4-ampere.cuh` / `ai4-kern.cuh`: INT8 IMMA (`16832.S8`) GEMM for their AI+ weight formats with
    prefill-decode-to-smem layout, `launch_bounds(256)`, per-N-tile config switching - genuine
    sm_86 tensor-core matmul work.
  - Ampere INT8 TC Q8_0 QSA indexer with WHT-128 rotation (`65c8721d`), cp.async IMMA Q4_0 + fused
    Q5_K SwiGLU draft kernels (`aa3ea907`), 15-bit 2-slice IMMA hyper-connections (`59609c05`),
    sm_86 MoE/BF16 GDN batch-row extension (`018b255d`).
  - Published 3090 numbers (README benchmark table, ~100K depth): Qwen4-35B-A3B 370 t/s decode 1x3090
    with DFlash2/MTP, 6,864 t/s prefill; 893 t/s on 2x3090 replica; Inkling 2 Mini 178 t/s vs
    claimed 33 t/s stock.
- **Delta vs upstream:** far ahead of upstream on sm_86-specific kernels, but *divergent*: they own
  their own FA dispatch, weight formats (AIF/AI4 types 125-130, SJ-KVaRN GGUF types), server tiering
  (kv-tier), and tests. Not a superset of upstream; behind on some mainline items that landed after
  their re-homing.
- **Conflict with our kvq:** severe at the FA path. Their SJ-KVaRN kernels *replace* large parts of
  the fattn.cu dispatch with their own route tree; our posmask gates and kvq op wiring would have to
  be re-merged into a 273 KB dispatch file that knows nothing about them. Their KV format is 4-bit
  trellis (SJ-KVaRN), ours is kvq 2-bit - different op plumbing end to end. Weight-format types are
  also disjoint (their GGUF types 125-130 vs our kvq types).
- **Verdict:** not a merge source. It is a *reference implementation* of exactly our target
  (sm_86 FA + quantized KV + MTP). Worth mining: their mask-row handling fix (`f12b8c71`: stream
  decode reads each q head's mask row, not the KV group's first - a bug class our posmask could
  share), and the FA stream-k fixup zero-write for invisible keys (`ce60fd71`, same class). Both are
  bug-pattern references, not patchable commits.

### 2.2 spiritbuun/buun-llama-cpp

- **Recency:** daily, last commit 2026-12-16. 920 stars. MIT. Independent lineage (not a GH fork).
- **3090 work, verified in code:**
  - `mmq-config-ampere.cuh`: a real per-type/per-J/per-batch MMQ tile config table for sm_86
    (verified content: Q1_0/Q2_0/Q2_0_G128 and packed-int cases, 256x1x128 tiles, Q8_0 SRAM layout,
    MMQ_ITER_K) - this is the "Ampere MMQ tuning" deliverable upstream has never shipped.
  - sm_86-specific perf commits: `0787f5c3` (12-09, sm_86 prefill & DFlash2 TTFT: THP, F16acc, FP16
    MoE, 2-CTA HC), `6229b52a` (sm_86 2:1 GDN FLA prefill, pp2k -> 7332 t/s), `b90eb368` (Ampere
    NVFP4 MoE Direct-FP16 MMA), `b9b2e1b1` (UD-IQ4_XS fusions + sm_86 dispatch), EXL3 GEMV/GEMM
    kernel family (`exl3-*.cuh`, tuned with measured +tok/s notes in commit messages).
  - `fattn-mma-turbo.cuh`, `turbo-*`: their own quant-KV FA/MMA path (turbo TCQ).
- **Delta vs upstream:** ahead of upstream on Ampere MMQ configs and EXL3; roughly current on
  mainline features (DSV4.1, GDN); behind on some FA reworks. They run their own MMQ SRAM-layout
  infrastructure (`GGML_CUDA_MMQ_SRAM_LAYOUT_*`) that upstream `mmq.cuh` does not have.
- **Conflict with kvq:** low at the op level (they do not have a kvq-analog *op*), but their
  `mmq-config-ampere.cuh` cannot be dropped into our tree: it plugs into their MMQ layout enum and
  dispatch. Their `fattn-mma-turbo.cuh` hooks the FA path like our posmask does - moderate conflict.
- **Verdict:** mine, don't merge. The *idea* to port is the per-cc MMQ config table (risk: needs our
  mmq.cuh first synced to upstream so the config seam exists - upstream has `mmq.cuh` template
  config selection where such a table could live). Their measured-numbers-in-commit-message
  discipline is also worth copying.

### 2.3 ikawrakow/ik_llama.cpp (+ Thireus release fork)

- **Recency:** ik upstream: daily (last 2026-12-16, 3598 stars, MIT). Thireus/ik_llama.cpp: daily
  sync, 192 stars, MIT; per compare API: **476 ahead / 7 behind** ikawrakow:main - but inspection
  of the 216 non-merge commits shows the delta is release engineering (CUDA 13.3 bump, CI, release
  workflows, Windows fixes), NOT kernels. Thireus is a *distribution* of ik, not a kernel lineage.
- **Lineage:** ik_llama.cpp is an independent repo (GitHub says "not a fork"); it diverged from
  llama.cpp long ago and has its own FA stack: `fattn-new-mma`, `fattn-tile-f16/f32`,
  `fattn-wmma-f16`, `iqk_mmvq`, IQK quant types.
- **3090-relevant kernel work (verified commit list, last 4 months):**
  - `26cbc59d` (12-03): CUDA FA in-place q8_0/q4_0 KV for speculative verify; `ac6b22ac` +
    `55f045c4` (11-19/20): stage q8_0/q4_0 KV tiles in MMA decode / expand in place; `63e7c70e`
    (11-30): 2-8 row MMA batches. This is the same concept upstream's `fe1563f36b` landed in the
    tile kernel - for us the upstream version is the better source (mainline-shaped).
  - `3073eeff` (12-05): MoE prefill speedups in MMQ; `7cfc9ed1` (11-04): one block per row tile and
    expert in MoE MMQ; `d4d74c52`/`ee39ad96`: warp-per-row short MMVQ rows (upstream `1f073164f9`
    is the equivalent); `c30b14e9`/`298505b2`: 2-rows-per-block MMVQ on sm_5x/60/75 - not 3090.
  - `fc2fda32` (12-13): BF16 cuBLAS matmul writes F32 directly; `02afd0d6` (12-13): shift-and-mask
    byte extraction in IQ1/IQ2/IQ3 kernels.
- **Delta vs upstream:** years-deep independent divergence: own quant type zoo (IQK, -RTR repacks,
  NT trellis), own FA files, own op set. Zero file-level compatibility with upstream `fattn*`/`mmq*`.
- **Conflict with kvq:** conceptually adjacent (they are the original quantized-KV FA lineage) but
  practically unmergeable: different FA file layout, different KV types (q8_0/q4_0/IQK vs our kvq
  2-bit), different graph conventions. Any port is an idea-port with rewrite.
- **Verdict:** do not merge; use as design reference for quant-KV MMA staging if kvq's mma path
  needs a second opinion. Prefer upstream `fe1563f36b`/`9b2d8001a3` for the same concepts.

### 2.4 PrismML-Eng/llama.cpp (our sibling lineage / `upstream` remote)

- Active (merged `codex/upstream-perf-cuda` 2026-12-14, qdc-upstream-consolidated 12-10, branch
  list shows rolling `codex/upstream-*` sync branches). MIT, fork of ggml-org. 1150 stars.
- Not a 3090-kernel producer per se; it is the consolidation point we share upstream deltas with.
  Relevant only as a sync partner: check whether their `codex/upstream-perf-cuda` merge already
  carries the section-1 cherry-picks before re-doing them.

### 2.5 Evaluated and rejected

| Lineage | Why rejected |
|---|---|
| `torad-labs/llama.cpp` | Live fork of ggml-org, but the kernel work is Blackwell sm_120a TMA MoE (`mmq-config-blackwell.cuh`, W3/W4 hot/cold expert banks) + TP allreduce-q8. Nothing for SM_86. `perf(cuda)` commits (12-03, `1010ea67` skip empty relative prefill tiles) are rel-bias-FA-specific; we don't run that path. |
| `biscet/ThunderLLM` | GPL-3.0 - license-incompatible with MIT llama.cpp lineage; Volta-focused anyway. |
| `carlosfundora/llama.cpp-1-bit-turbo` + clones | HIP/RDNA2 (gfx1030) - wrong ISA; interesting only because it consumes PrismML Q1_0_G128 (shows our own lineage's quant types propagating). |
| `stew675/llama-cpp-rdma-boosts` / `briansp2020` | RDNA/HIP patches - outside 3090 lane. |
| `Alperen012/TurboQuant` | MIT but dormant since April 2026; no `ggml/src/ggml-cuda` tree (CUDA kernel layer lives outside the llama.cpp layout); "custom CUDA kernels" are in a Python-packaged sidecar. Not a maintained llama.cpp lineage. |
| `agentionai/llama.cpp` | TQ2_T CUDA mat-vec for compute 6.1 (Pascal P106). Wrong arch. |
| **`turban/tullm`** | **Does not exist.** No such user repo (`gh api users/turban/repos` has no llama.cpp activity; search for tullm returns unrelated projects). The task premise is stale - noted honestly. |
| **`Nelbert/*` quant-kernel forks** | **Not found.** GitHub search for Nelbert + llama/quant returns nothing. No such lineage under that name. |

## 3. Per-lineage summary table

| Lineage | License | Last push | vs upstream | Custom sm_86 kernels | kvq conflict |
|---|---|---|---|---|---|
| ggml-org/llama.cpp | MIT | 12-16 | is upstream | mmq/FA/mmvf perf (332 CUDA commits/4mo, ~15 for sm_86) | hook-point only |
| JakeATX/llamAmpere | MIT | 12-15 | divergent, far ahead on sm_86 | yes: SJ-KVaRN FA family + AI4 IMMA GEMM | severe (owns FA dispatch) |
| spiritbuun/buun-llama-cpp | MIT | 12-16 | divergent, ahead on Ampere MMQ | yes: mmq-config-ampere + EXL3 + turbo FA | medium (MMQ seam absent in ours) |
| ikawrakow/ik_llama.cpp | MIT | 12-16 | independent since long ago | yes: quant-KV MMA FA staging | unmergeable (own FA stack) |
| Thireus/ik_llama.cpp | MIT | 12-15 | 476/7 vs ik; release-only | none (release eng) | none |
| PrismML-Eng/llama.cpp | MIT | 12-16 | rolling upstream syncs | upstream-perf-cuda consolidation | n/a (sync partner) |
| torad-labs/llama.cpp | MIT | 12-16 | current fork | Blackwell only | n/a |
| turban/tullm, Nelbert | - | - | - | do not exist | - |

## 4. Ranked integrate / cherry-pick list (3090, our fork, kvq preserved)

Strategy note: our base is 1473 upstream commits stale. Cherry-picks below are ordered by
(value / conflict-risk); items marked [sync] should instead be taken wholesale by rebasing our
looped-qwen35 work onto current master, because they are refactors that later commits build on.

1. **`499cfcc9db`** - FA mask scan shared-mask fix. Correctness class our posmask path can hit;
   tiny; resolve manually against our compact-mask region. Highest value/risk ratio.
2. **`054a1babf3`** - mma K/V read-order rotation for L2. Direct large-KV decode win on 3090;
   kernel-body only, away from our dispatch gates.
3. **`4a32c88fe9`** - constant V load length (mma). Tiny decode win.
4. **`87fc32a540` + `1f073164f9`** - MMVF few-row + warp-per-row BF16 mat-vec. mmvf.cu is not
   kvq-touched; clean applies.
5. **`7ec7912a93`** - MMQ stream-k column-tile order. Prefill win; medium churn conflicts.
6. **`4530d1c836` + `1e9833634c`** - MUL_MAT_ID contiguity + mm_ids specialize. Our main model
   class is Qwen MoE; decode+prefill win.
7. **`019951ec44`** - softmax one-thread-per-row short rows (decode latency).
8. **`17580c6f2b` + `2cbfc3cf34`** - CUDA 13 dp4a hint + SKU-aware F16/BF16 acc gating.
9. **`786da85942`** - consistent mma ncols2 selection. Manual merge: sits next to our posmask
   dispatch gates in fattn.cu.
10. **`96ffc6887f` + `8d406b03ce` + `d277087825`** - BF16 residual/q8_1/RMS cluster. Wins for
    BF16 resident-tile configs (our f16-tile work).
11. [sync] **`1b6935b227` + `5b1ba66b59` + `386e41466b`** - flash_attn_ext_rows infra + kv_rows
    vec FA. Too interlocked to cherry-pick; take in a rebase.
12. [sync] **`fe1563f36b` + `9b2d8001a3`** - tile-kernel q4_0/q8_0 KV + sparse q8 decode. These
    are the upstream-shaped versions of what kvq does at 2-bit; after a rebase they give a clean
    seam (template instances + compact-mask path) our kvq op can coexist with or borrow from.
13. [idea-port] **spiritbuun's per-cc MMQ config table** - implement as an `mmq-config-ampere`
    seam over upstream mmq.cuh after the sync; do not copy their SRAM-layout infrastructure.
14. [bug-pattern watch] **llamAmpere `f12b8c71`** (per-q-head mask row read) and **`ce60fd71`**
    (FA fixup zero-write for invisible keys) - audit our posmask + kvq kernels for these two
    failure classes instead of porting code.

## 5. Honest verdict

**Mostly "do nothing (as merges), sync upstream, and mine two forks for ideas."**

- No maintained lineage ships 3090 kernels that can merge onto our tree without re-plumbing the FA
  dispatch we have customized (posmask + kvq). llamAmpere is the most impressive sm_86 codebase but
  is structurally unmergeable (273 KB fattn.cu, own KV formats and weight types). ik_llama.cpp is a
  parallel universe. buun's best artifact (Ampere MMQ config table) needs our mmq.cuh synced first.
- The single highest-value action is **reconciling with current ggml-org master** (1473 commits),
  which delivers items 11-12 plus everything in section 1 through normal upstream flow - items our
  own `upstream` remote (PrismML-Eng) is already consolidating on `codex/upstream-perf-cuda`.
- The named forks in the task premise (`turban/tullm`, `Nelbert`) do not exist; if they referred to
  real repos, the names are wrong. The genuine 3090-tuned lineages found are llamAmpere,
  buun-llama-cpp, and ik_llama.cpp.

## Appendix: verification method

- Upstream commit lists: local git (`git fetch ggml master --unshallow`), `git log --since
  -- ggml/src/ggml-cuda`, `git show --stat` per candidate; merge-base computed locally
  (`d854d98bae`, 2026-10-26).
- Fork commits: `gh api repos/<owner>/<repo>/commits?path=ggml/src/ggml-cuda&since=...`, compare API
  for deltas, contents API to read kernel sources (ai4-ampere.cuh, mmq-config-ampere.cuh, fattn.cu
  dispatch regions) rather than READMEs.
- kvq touch-points: local grep over `ggml/src/ggml-cuda` for `kvq`/`posmask` in fattn.cu,
  fattn-tile.cuh, cp-async.cuh, top-k.cu, ggml-cuda.cu; kvq file LOC measured (~3.8k).
- Local clone of llamAmpere was not made (blocked); all llamAmpere evidence is via GitHub contents
  API file reads and commit listings.
