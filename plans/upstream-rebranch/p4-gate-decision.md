# P4: Gate-default decision + upstream PR consideration

## Meta
- Parent: plans/upstream-rebranch/master.md
- Type: leaf (decision + report). Deps: P3 COMPLETE. Est wall: 1-2 h. Tool calls: ~40.
  Thinking tier: full.
- Inputs: P0-P3 reports, .scratch/3090-fork-review.md sections 1, 4, 5, C-R4 inventory.

## Entry Criteria
- P3 fully green (identity CLOSED, C-R2 CLOSED, inventory complete) OR explicit owner-approved
  exceptions recorded.

## Tasks
### T4.1 Gate-default decision
1. Decide (recommend to owner) the post-rebranch defaults, mirroring the plans/kvq CA-72
   decision shape:
   - kvq gate: stays default OFF (opt-in --kvq) unless P3 evidence argues otherwise; the
     default-OFF doctrine (plans/kvq C4) is unchanged by a rebranch.
   - posmask gate: keep current default (ON) if the P1 re-plant preserved it; any behavior
     delta at default is a defect, not a decision.
   - f16-tiles gate (C3b class, default ON per plans/kvq CA-72): keep ON on CUDA sm_86 and
     R9700 post-P3 tile cells; record per-vendor posture verbatim.
2. Each decision: option chosen, evidence pointer (P3 cell + sha), revisit trigger.

### T4.2 Upstream PR consideration (honest scope assessment)
1. Using the Resolution Log (C-R3) and the review's conflict analysis, classify fork surface
   by upstream-PR feasibility:
   - Candidate: bug-pattern fixes with upstream-shaped equivalents (review item 14 class -
     per-q-head mask-row read, FA fixup zero-write) IF our posmask/kvq audits found real bugs.
   - Possible-but-hard: kvq 2-bit op as an upstream contribution (AGENTS.md bar: maintainer
     capacity, complexity multiplier; upstream has zero kvq files and its own 2-bit-class
     niche now occupied by fe1563f36b q4_0/q8_0 tiles).
   - Not-upstreamable: posmask dispatch gates, looped/MTP engine, PrismML-specific consolidation.
2. Output is a RECOMMENDATION doc only - no PR is filed from this tree (repo AGENTS.md:
   issue-first, no automated submissions; owner decides and drives any upstream thread).

### T4.3 Closeout
1. Owner report: drift final numbers, merge sha, per-phase evidence pointers, gate decisions,
   PR recommendation, residual risks (e.g. V100 sm_70 packed refusal #96 class carried over).
2. Merge the work branch to looped-qwen35 ONLY on owner sign-off; then push looped-qwen35 to
   origin and delete the work branch. If no sign-off, leave the work branch pushed and the
   report filed - looped-qwen35 untouched (master.md exit rule).
3. Update master.md Completion Tracking Table (all phases COMPLETE / noted exceptions).

## Exit Criteria
- [x] Gate-default decisions recorded with evidence + revisit triggers (final in
      .scratch/rebranch-p4-owner-report.md section 3; T4.1 item 3 posture superseded -
      see the report's STALE note)
- [x] Upstream-PR recommendation doc written (candidates / hard / not-upstreamable;
      .scratch/rebranch-p4-owner-report.md section 4)
- [x] Owner report delivered with evidence bundle paths + build shas
      (.scratch/rebranch-p4-owner-report.md)
- [x] looped-qwen35 either fast-forwarded + pushed (sign-off) or explicitly left
      untouched -> LEFT UNTOUCHED, fast-forward GATED ON OWNER SIGN-OFF (master.md exit
      rule)
- [x] master.md tracking table final

## Rollback
Decision phase - nothing to roll back except the T4.3 final merge, which is gated on explicit
owner sign-off; refusal path = keep the work branch and looped-qwen35 as-is.
