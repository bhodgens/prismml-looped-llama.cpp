# P3: Verification battery on the merged tip

## Meta
- Parent: plans/upstream-rebranch/master.md
- Type: leaf (verification sweep). Deps: P2 COMPLETE. Est wall: 1-2 days calendar
  (host-parallel cells; long windows declared below). Tool calls: ~170. Thinking tier: full
  (triage) with scripted execution.
- Contracts verified: C-R1 (identity), C-R2 (kvq preservation), C-R4 (upstream perf inventory).

## Entry Criteria
- P2 exit green; merged tip (with P2 series) builds on all three lanes: Mac CUDA,
  socrates CUDA (3060 sm_86 + V100 sm_70), borg HIP (R9700 gfx1201; bundle transport per
  plans/kvq notes - no github access from borg, use push-to-origin + fetch or git bundle).

## Tasks
### T3.1 Full ctest + suite battery (fast, run first)
1. `ctest` full suite per lane; named minimums: kvq 10/10, posmask 4/4, looped-config 1/1
   (ctest registration) + looped 4/4, arg-parser, spec-sam/spec-hybrid, smallfit, tool-gpu.
2. Default-off identity FULL battery (C-R1): all 6 baseline prompts x {CPU, GPU} legs vs
   .scratch/rebranch-baseline/, per-backend comparison only. Zero drift allowed.
3. WS47-class combo: -fa on + GGML_CUDA_BATCH_INVARIANT=1 + MTP T=3, --kvq absent ->
   historical band (13/20 +-1 class, plans/kvq CA-31); fails must be an exact subset of the
   recorded baseline fail set.

### T3.2 Tile cells on both GPU vendors (C-R2)
1. 3090 / sm_86 CUDA (socrates 3060 serves sm_86 correctness; the owner 3090 when jobd-visible
   takes the bar cells per plans/kvq CA-51 Q3): f16-tiles ON smoke, publish boundary crossing,
   tile_rows > 0 in log (CA-72 round-8 proof shape), coherent generation, rc=0.
2. R9700 / gfx1201 ROCm (borg): same tile cell, plus tier-1 parity re-check (post-CA-55/CA-57
   posture: tg128 ~20.5 t/s class at 127K, tier-1 == q8 parity) as a regression tripwire -
   band absolutes may drift with upstream kernels; parity ratios are the gate.
3. llama-server tiles-ON cell on R9700 (post CA-72 round-9 fix d653e2438c): start, 4/4
   coherent generations, stays alive - confirms the merge did not regress the server path.
4. Declare the long windows as gate exceptions: each borg/socrates cell batch 30-90 min
   (fill-then-decode cells), one HIP process at a time (CA-12 rule), load-avg<1 before timing.

### T3.3 sm_86 MTP-batch protocol (issue #29935 class)
1. Exercise the upstream MTP/looped batch interaction on sm_86: MTP T=3 decode with the
   upstream batched-tensor-copy era changes in the tree; verify no silent dense fallback of
   kvq nodes (C6 probe discipline: probe the FINAL node, declines must be explicit in logs).
2. Protocol: capture per-step accept behavior + batch shapes; compare token stream vs pre-merge
   baseline MTP arm (same seed); drift here is a P1/P2 resolution defect, not a tuning item.
3. If #29935-specific reproduction steps exist on the upstream issue, run them verbatim on the
   merged tip and record pass/fail either way (this tree must not re-introduce the bug class
   upstream fixed).

### T3.4 Publish tile_rows proof + perf inventory (C-R2 + C-R4)
1. Tile_rows proof bundle: publish log lines + tile_rows counts from BOTH vendor cells
   (T3.2), archived to .scratch/rebranch-tile-proof/ with build shas.
2. C-R4 inventory: for each section-1 review commit of High/Medium value, verify presence on
   the merged tip (`git merge-base --is-ancestor <sha> HEAD`) and one functional spot check
   where cheap (e.g. flash_attn_ext_rows via a multi-seq unified-KV smoke; MMQ stream-k via
   prefill pp delta on 3060). Mark N/A items (sm_60-only, Blackwell-only, RDNA-only) with reason.
3. Paired perf delta, directional only: pp512/pp2048/tg128 on 3060, pre-merge binary vs merged
   binary, same session, medians of 3 (review section-1 items are the expected source of any
   gain; 3090-class absolute numbers wait for the owner's 3090 cells - P4 records that).

## Exit Criteria
- [ ] Full ctest green on all three lanes with named minimums
- [ ] Identity battery: zero default-path drift on every leg (C-R1 CLOSED)
- [ ] Tile cells green + tile_rows > 0 on 3090/CUDA and R9700/ROCm; server cell alive (C-R2 CLOSED)
- [ ] sm_86 MTP-batch protocol executed, no kvq silent fallback, token stream matches baseline
- [ ] C-R4 inventory complete: every section-1 item present-with-evidence or N/A-with-reason
- [ ] All cell logs + shas archived under .scratch/rebranch-*/

## Rollback
Verification only - no tree mutation except P2-series fixes. If a defect traces to a P2 hunk,
revert that hunk, re-run the affected cells. If it traces to P1 resolution, STOP and report:
owner decides between a targeted re-resolution and abandoning the rebranch branch.
