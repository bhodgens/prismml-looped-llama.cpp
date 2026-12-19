Janitor sweep lane (follow-up to the owner close-out sweep). Status: PARTIAL - all deletes were denied by the agent approval gate on this session; nothing was removed. No filesystem state changed by this lane.

## Disk state
- df / before this lane: 916 GiB avail, 52% used (1.9T total)
- df / after this lane: 916 GiB avail, 52% used (unchanged - all rm commands gate-denied)
- The #93 acceptance target (>= 100 GB free) is ALREADY met by the earlier owner sweep (close comment records 129.6 GiB reclaimed). The remaining safe-class scratch below totals only ~81 MB, far under 30 GB; nothing on this box needs a further emergency sweep.

## Safe classes - verified, not deleted (all rm gate-denied)
1. /tmp/kvq-71fix.bundle (8.7K) + /tmp/kvq-fast.bundle (65K) - 76K total.
   Verdict: safe to delete. Bundle tips verified from the Mac against the live fork:
   69573d3741 (plan/kvq head in kvq-71fix) and e2d0ec6aee (origin/plan/kvq head in kvq-fast)
   are both ancestors of origin/plan/kvq; e2d0ec6aee is also an ancestor of origin/plan/sealkv.
   Regenerable: git transport bundles, every commit is on origin. Delete needs approval.
2. /tmp/tiny128c.gguf (1.2M) - test-kvq-store TEST_GEOM fixture (kvq/a/b variants already gone; this is the last copy).
   Verdict: safe to delete. Generator confirmed present on borg:
   tools/loopedqwen-convert/make_tiny_gguf.py exists in ~/git/kvq-eval/repo (and 4 sibling trees),
   and plans/kvq/master.md CA-35 explicitly says to regenerate fixtures via make_tiny_gguf.py.
   Delete needs approval.
3. /tmp/gh89-e4 (63M: prof_hip_api_trace.csv.gz 47M, prof_kernel_trace.csv.gz 15.4M, prof_agent_info.csv.gz 707B, tier2.out 22K).
   Verdict: safe to delete. All findings are transcribed with tables into
   /Users/caimlas/kvq-audit/gh89-forensics.md on the Mac; that report cites the /tmp paths
   only as provenance. Per instruction the csv.gz were NOT relocated (/home is the same
   filesystem, so a move nets zero). Delete needs approval.
4. Old one-shot logs /tmp/*.out + /tmp/*.log older than Dec 11: 159 files, 12.2 MB
   (ca2_*, gh62-*, gh64-*, gh66-*, w2-*, sm*, rb*, kvq-res-*, d1/d2, f9b-*, hip2*).
   Verdict: safe to delete - campaign reports exist on the Mac. lsof +D /tmp shows zero
   open files. Delete needs approval.
   /tmp/gh26*, /tmp/loopmax-*, /tmp/kvspike-* : NOT PRESENT - already cleaned by the owner
   sweep. No loopmax-r9700 lane log exists to scp (nothing referenced in #30 survives on borg;
   if the raw log is needed it must come from the archived lane report, not this box).

## Kept (not in safe classes / no-touch)
- /tmp/gh66-fix (173M), /tmp/gh89-e1 (92K, cited as evidence in gh89-forensics.md), /tmp/gh64-baseline-cli{,2} (2x1.4M binaries), /tmp/zinc-v0.2.0-linux-x86_64-rocm.tar.gz (5.7M), /tmp/gjt, ja-*/jb-* jobd dirs, all Dec 12+ files (active lanes: gh98_shrink*, fix-r.log, bf.log).
- ~/models, ~/git/*/models, all other *.gguf, ~/.cache/zinc (0), ~/.cache/huggingface (5.5M) - untouched per instructions.

## Second-wave candidates (need owner / kvq-orch OK - rebuild cost)
Sibling build dirs (du -sh, total ~4.5 GB):
- 503M ~/git/posmask-eval/build
- 484M ~/git/kvq-eval/build-hip3-cache
- 472M ~/git/looped-smoke/build
- 470M ~/git/posmask-eval/build-gh95
- 462M ~/git/loopmax-hip/build-hip
- 443M ~/git/looped-ws38/build-rpc
- 327M ~/git/llama-hip/build-hip
- 323M ~/git/kvq-fix-eval-clone/build-hip-step9
- 320M ~/git/ws71-r9700/build
- 306M ~/git/looped-ws38/build1201
- 294M ~/git/looped-ws38/build
- 225M ~/git/gh184-eval/build-hip
Plus: ~/.cache/comgr 231M (ROCm compile cache, self-regenerating), ~/llm-benchmarks 161M.

## Standing rule recommendation (doc NOT edited here - docs/looped-deployment.md is sibling-owned)
Add to the ops section: every lane that writes > 1 GB must run df -h / before its first cell;
scratch goes under a designated big path, not /tmp; janitor sweep whenever root fs exceeds 90% used.
(The owner close comment already states this residual rule informally; formalizing it in the doc is a one-line edit for whoever owns that file.)

## Bottom line
Freed by this lane: 0 (all deletes approval-denied). Freed and recorded by the prior owner sweep: ~129.6 GiB. Issue acceptance (>=100 GB free) holds. Remaining safe-class items total ~81 MB and can be removed by anyone with gate approval using the exact paths listed above; build-* second wave (~4.5 GB) needs owner/kvq-orch sign-off.
