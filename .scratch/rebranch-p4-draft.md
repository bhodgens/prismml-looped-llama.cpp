# rebranch P4 DRAFT: gate-default decision + upstream-PR feasibility + owner report

DRAFT - prepared 2026-12-19 from existing P0-P3 evidence. Not final until the last P3 leg
lands (Debug CUDA build leg; perf legs #149/#150 owned by separate agents). The
orchestrator finalizes by replacing PENDING markers and committing. No commits, no GPU
work performed for this draft. ASCII only.

Branch rebranch/merge-1, HEAD 93839b177a at draft time. Merge commit e2dd959dea of
ggml/master into looped-qwen35 6f20a5451e (merge-base d854d98bae; drift at merge:
upstream +1520, fork +777); fork commit series 0e0f50bb9f..HEAD (P1 reconciliation,
#134/#135/#137/#138/#139/#146/#148 fixes, P2 seam port, P3 HIP build fixes).

## T4.1 Gate-default decisions (recommendations to owner)

Decision shape mirrors plans/kvq CA-72: option chosen, evidence pointer, revisit trigger.

### 1. kvq gate: default OFF, unchanged (opt-in --kvq)

- Decision: keep default OFF. The default-OFF doctrine (plans/kvq C4) is not changed by
  a rebranch; rebranch evidence does not argue otherwise.
- Evidence: C-R2 packed-route determinism PASS on the rebranch tree (3/3 reps, one
  normalized md5 1217f2226e4702fe9dcf968672c975fb; .scratch/rebranch-p3-gpu-session.md
  "Gate 2"); R9700 gfx1201 C-R2 tile-route behavior PASS (store engages, tile==packed
  stream md5 d5ded9c184ef7a3ecfe8fac4ca79e8af across all 4 reps, jobd 825). The route is
  healthy but opt-in; nothing in P3 requests a default flip.
- Revisit trigger: owner decision to promote kvq to default after sustained opt-in
  soak, or a perf win that changes the default-path calculus (currently perf A/B is
  FAIL at -16% cli pp pending #150 triage - the opposite direction).

### 2. posmask gate: default ON preserved post-#148

- Decision: keep current default (ON). Any behavior delta at default is a defect, not a
  decision (p4-gate-decision.md T4.1 rule); the default is preserved as-is.
- Evidence: the C-R1 drift root cause was the src[6]/src[7] slot collision (fork
  posmask kpos/qpos vs upstream bias/bias_idxs) reading posmask nodes as indexed-bias
  and silently falling back to dense-mask FA (triage section, .scratch/
  rebranch-p3-gpu-session.md). Fixed by #148 (ggml-impl.h: I32 src[6]/src[7] treated as
  posmask, not bias). Post-#148: C-R1 identity PASS, C-R2 packed determinism PASS 3/3,
  posmask spot check PASS (`posmask on` x26 at default, explicit by-design layer-3
  decline, rc=0 both trees).
- Revisit trigger: none expected; any posmask engagement or completion delta vs the
  pre-merge baseline at default is a P1-class defect to file, not a gate change.

### 3. f16-tiles gate: RECOMMEND default OFF on R9700 (gfx1201), pending WMMA port

- Note: p4-gate-decision.md T4.1 item 3 assumed tiles stay default ON per CA-72. That
  posture is STALE - superseded by the orchestrator input note (END of
  .scratch/rebranch-p3-gpu-session.md, 2026-12-18).
- Decision (recommendation): tiles default OFF on R9700/RDNA. Evidence: issue #136
  measured verdict (verdict comment on #67, corrected gh67 cell): tile path LOSES on
  gfx1201 at 0.735x (31K ctx) / 0.865x (127K ctx) vs packed. Confirmed directionally on
  the rebranch tree by the Leg 4 cell (tile 9.3 t/s vs packed 12.7-13.0 t/s decode,
  informational). Determinism of the tile path is proven (Leg 4 md5), so the path is
  PRESERVED, just not default.
- sm_86 posture: NOT separately measured - tiles were the R9700 track; no sm_86
  packed-vs-tiles cell exists in the P3 evidence. Recorded verbatim as an evidence gap,
  not a silent ON. On sm_86 the CA-72-era default-ON posture is therefore unmeasured on
  this tree; the honest ruling is "no default change asserted for sm_86; decide when a
  cell exists".
- Revisit trigger: the WMMA port (kvq-attn-wmma.cuh HIP tile scan maturing into a
  competitive RDNA tile kernel) - re-measure issue #136's cells post-port and re-open
  the default question. Secondary trigger: any sm_86 packed-vs-tiles cell showing a
  tile win.

## T4.2 Upstream-PR feasibility classification (RECOMMENDATION ONLY - no PR filed from this tree)

Basis: C-R3 resolution logs (.scratch/rebranch-p1-resolution-log.md, -p2-fix-log.md,
-p3-gpu-session.md) and .scratch/3090-fork-review.md sections 1/4/5. Per repo AGENTS.md
and p4 doc T4.2: output is a recommendation doc; issue-first; owner decides and drives
any upstream thread.

### Candidates (bug-pattern fixes with upstream-shaped equivalents)

- Class: review item 14 bug-pattern watch (llamAmpere f12b8c71 per-q-head mask-row
  read; ce60fd71 FA fixup zero-write for invisible keys) - audit-shaped, not port-shaped.
- Our merge produced genuinely merge-induced defect classes that upstream's own code
  does NOT have (they are fork-vs-upstream contract collisions), so the upstreamable
  residue is the pattern, not the patch: (a) the src[6]/src[7] slot collision class
  (#148): upstream's new indexed-bias helpers (ggml_flash_attn_ext_has_bias /
  bias_is_indexed, ggml-impl.h) silently misread any third-party extension that uses
  src[6]/src[7] with non-F16/F32 tensors; hardening those helpers by tensor-type check
  is upstream-shaped, small, and defensive. (b) The mmq_args ODR split (#146): two
  header-provided definitions of one struct linking silently into offset-mismatched
  reads - an upstream-shaped fix is a single canonical definition or a static_assert on
  layout in the TU that consumes it. (c) The nvcc 12.8 merge-residue classes found while
  repairing (orphan template decls, generic-lambda 'auto in own initializer', fused
  endif) are not upstreamable - they only exist where fork and upstream code were
  spliced.
- Rationale (2-3 sentences): these fixes carry no fork-only feature, no new op, and no
  template-axis growth; they defend upstream's own dispatch/ODR seams against extension
  collision, which upstream maintainers have shown appetite for (the fattn-vec-quant
  dispatcher seam, 6b6061a687, is exactly this shape). Each is a small diff reviewable
  on upstream master alone. They should go issue-first, one per thread, only after #150
  perf triage lands so the description can state the verified behavior.

### Possible-but-hard: kvq 2-bit op as an upstream contribution

- Upstream has zero kvq files (~3.8k LOC would land: GGML_OP_KVQ_ATTN/KVQ_FIT, op
  enum growth 101->103 in every backend port, kvq-attn*.cuh/cu, cp-async SIMT staging
  shim, score-topk in top-k.cu, PQ2_0M codec rows in the fattn dispatcher seam).
- Upstream's own 2-bit-class niche is now occupied by fe1563f36b (q4_0/q8_0 tile
  quant-KV on the type_K/type_V template axes) - our P2 seam map shows PQ2_0M riding
  that same seam for the FA-adjacent vec path, but the core packed two-tier path is a
  separate op with its own page-table/resident-slot machinery that has no upstream
  equivalent to attach to.
- Rationale: maintainer capacity bar (AGENTS.md) plus a complexity multiplier (op-count
  lockstep across CPU/Metal/SYCL/Vulkan/HIP backends, new GGUF type plumbing, ctest
  fixtures). Feasible only as an owner-driven, issue-first campaign with the determinism
  harness offered up front; realistic timeline is months, not weeks. Recommendation:
  defer until (a) perf triage shows a compelling win story at default-relevant shapes
  and (b) the WMMA/RDNA story stabilizes, so the pitch leads with measured value.

### Not-upstreamable

- posmask dispatch gates (fattn.cu posmask src[6] visibility gate + volta declines,
  fattn-tile.cuh use_posmask template flag, fattn-posmask-launch.cuh): PrismML-private
  positional-mask contract with its own src-slot map and N_WINDOW param index; upstream
  explicitly reshaped the same dispatch region for indexed bias. Two mutually exclusive
  contracts on one slot pair; not landable without upstream adopting the contract.
- looped/MTP engine (src/ llama-* engine line, common/speculative.cpp draft_mtp
  deferred-catchup design, delta-net replay machinery, GGML_OP_GATED_DELTA_NET_REPLAY):
  fork-only engine architecture over a model family upstream does not carry.
- PrismML-specific consolidation (PTQ1_0/PQ1_0/PQ2_0/PQ2_0M codec family, mmq-config
  rows for ternary types, fused-SWIGLU/moe fork branches, ARC-LAB sync-trace blocks):
  PerfML-private perf/codec surface with no upstream consumer; the P1 OURS-wholesale
  classes exist precisely because these are private.

## T4.3 Owner report skeleton (fill final numbers when last P3 leg lands)

### Final drift / gate numbers

| gate | verdict | evidence |
|---|---|---|
| C-R1 default-path identity | PASS post-#148 (contract fix 760e31a459; earlier BREACH root-caused to src[6]/src[7] collision, deterministic, same-device 3060 A/B) | .scratch/rebranch-p3-gpu-session.md "C-R1 drift triage"; master.md P3 row |
| C-R2 packed determinism | PASS - rebranch-internal 3/3 reps, one md5 1217f2226e4702fe9dcf968672c975fb; pre-merge full-log compare PARTIAL (merge-era log-structure changes; documented limitation, CA-41 recipe) | Gate 2 section, jobs 718-756 |
| posmask spot check | PASS (engagement + completion parity at default; `posmask on` x26 both trees; layer-3 decline by design, issue #16) | Gate 3 section |
| C-R2 tile route, R9700 gfx1201 | PASS - store engages on ROCm0, tile_rows=1049040 > 0, tile_stale=0, md5 d5ded9c184ef7a3ecfe8fac4ca79e8af identical across 4 reps (tile==packed stream) | Leg 4, borg, jobd 825 |
| perf A/B | FAIL - cli pp -16% / tg8 -17.5% at ~600-token depth (pp128 bench -2.6%, tg128 -1.1%); NOT re-baselined; triage recommendations recorded (fused-SWIGLU re-enable A/B + PTQ1_0 MMVQ bench crash), PENDING #149/#150 | Leg 1 section + p3-perf-ab/ logs |
| multi-seq unified KV (1b6935b227 scenario) | PASS as behavior leg (-kvu rc=0, 3.3x decode scaling pl=1->4, ~+20% vs split at pl=4; rows-node construction inferred at current verbosity, caveat recorded) | Leg 2 |
| build matrix | sm_86 CUDA Release green (llama-cli/bench/batched-bench, job 813); CPU-only green; HIP gfx1201 green (job 818, 3 HIP merge defects fixed); Debug CUDA PENDING (no Debug-configured CUDA dir on any lane) | Leg 3 |

### Merge / rebranch commit shas

- Merge commit: e2dd959dea (ggml/master e2dd959dea merged into looped-qwen35 6f20a5451e
  on rebranch/merge-1; orchestrator commit ecda97b88f records P1).
- Fork-side fix series on rebranch/merge-1: 0e0f50bb9f..HEAD (P1 reconciliation and
  #134/#135/#137/#138/#139/#146/#148 fixes, P2 seam port, P3 HIP fixes). Phase commits:
  P0 bff46e1438, P1 ecda97b88f, P2 0b29283b44, P3 760e31a459 (see master.md tracking
  table); HEAD 93839b177a at draft time.

### Evidence bundle paths

- socrates:~/rebranch-p3-evidence/ (14 cell logs + rm-p3.txt source manifest +
  MANIFEST.md; C-R1 triage evidence appended)
- borg:~/rebranch-p3-evidence/ (R9700 tile-route cell + MANIFEST-r9700.txt +
  rebranch-src-provenance.tgz)
- Local: .scratch/p3/ghcmp-manifest.txt; p3-perf-ab/ logs under socrates bundle;
  jobd ledgers per session log (718-756, 761-798, 813-826).

### Residual risks (carried, explicit)

1. V100 sm_70 packed refusal (issue #96 class) carried over from pre-merge; no sm_70
   cell run on the rebranch tree; kvq-coarse-sm70.cu is byte-identical to the fork tip
   but unverified post-merge at runtime.
2. Debug CUDA build leg PENDING (separate agent running it now): FA-region debug-assert
   compile check open. Release sm_86 is proven; Debug is not.
3. Perf legs #149/#150 PENDING (separate agent): the -16% cli pp regression and the
   llama-bench pp512 PTQ1_0 MMVQ crash are unfixed; revert is NOT recommended (C-R1/C-R2
   correctness depends on the current repairs), so this is a carry-forward triage item,
   not a blocker for the gate decision itself.
4. sm_86 f16-tiles posture unmeasured (see T4.1 item 3) - evidence gap, not a default.
5. Pre-merge tip was never CUDA-validated at 6f20a5451e as-committed (two value-preserving
   baseline repairs documented in the MANIFEST); C-R1 GPU-vs-GPU comparison is vs the
   repaired baseline build b620.
6. llama-bench pp>=512 n>=4 PTQ1_0 MMVQ crash (bench-harness-specific, ggml-cuda.cu:1020
   PDL check surfaces it) - own issue needed.

### Closeout actions (orchestrator, on sign-off)

1. Replace PENDING markers above with final leg results (Debug CUDA build; perf
   #149/#150 triage verdict).
2. Update master.md Completion Tracking Table: P3 COMPLETE (with noted exceptions), P4
   COMPLETE.
3. Merge rebranch/merge-1 into looped-qwen35 ONLY on explicit owner sign-off, then push
   looped-qwen35 to origin and delete the work branch. No sign-off: leave the work
   branch pushed and this report filed - looped-qwen35 untouched (master.md exit rule).
