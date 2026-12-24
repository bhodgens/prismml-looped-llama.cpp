# Next steps — looped-qwen35 / rebranch (state as of 2026-12-20)

This session opened the rebranch verification and found that the merged tree was
shipping broken kernels. Eight merge-resolution defects were located and fixed.
This file records the state, the open decisions, and the order of work.

## 1. Where the code is

Gated lineage (the tree that would land): `rebranch/merge-1` = d3790a45b5.
It is NOT an ancestor of `looped-qwen35`; the two trees diverged 1601/1541 commits,
so a fast-forward is impossible.

Fix stack, all local, none pushed (origin rejects this lineage):

    fix/gh154-arch-warn       a6f83dc538   startup warning when a device has no kernels
    fix/gh128-perf            b5d52bc89d, e015a3390f   two cherry-pick repairs
    feat/gh59-samlookup       6 commits    suffix-automaton draft lookup prototype
    fix/gh156-tests-build     8803ebb949, cab69950c3, 6f6a7788d3   tests compile again
    fix/gh157-stack           b37c5a9c3b, 2d1c7526c9   FA stride units + FA running max
    fix/gh165-gpudecode       44ded17ac9   fwht duplicate stage pass + lost signs
    fix/gh166-mmvq-quantize   1d8de2f98c, 39b028f98e, 0018276f22   q8_1 AOS, bf16 guard, fused epilogue
    fix/gh169-mmvq-smallcol   86c6922cf7, 37999ac1f7   mmvq store + row bound  <- gate-green head

The authoritative branch to land is the head of that chain: 8 commits on d3790a45b5.

## 2. What the verification says

Gate (comment 7888643696 on issue #131), build 26d06d6b43, two sm_86 cards:

- 12/12 coherence cells coherent, one md5 across all of them and both devices,
  18 runs, determinism holds.
- MUL_MAT: 483/483 (5 types) on both cards, 364/364 (3 types) on the 3090,
  MUL_MAT_ID 400/400.
- FA hsk sweep: 3090 ~5162-5167/5266, 3060 ~4846-4857/5266. The device gap is
  #163 (fractional stream-K fixup).

Verdict recorded on #131: fit to land for GPU decode on sm_86. Not fit to make
`-fa` the default on sm_86.

## 3. Open decisions (owner)

1. Disk: socrates /home is at ~2.9 GB free. About 1.8 GB of dead build dirs can go
   (gh157c-build-91ad, gh157c-src-ce71, gh157c-build-probe, gh157c-build-d10f,
   gh157-fix-build, gh157-build-b). Cleanup needs explicit approval; every further
   GPU lane needs the room.
2. Landing shape: land the 8-commit stack onto looped-qwen35 (recommended), or
   re-cut looped-qwen35 onto the merged tree. A plain merge of the raw rebranch tip
   would re-import the eight defects fixed here, so the stack must be the thing that
   lands.
3. Issue #162: 3234 .scratch files (4.7 GB) are tracked in the rebranch tree. A re-cut
   can drop them; a merge cannot. If the disk pressure continues, this decides itself.

## 4. Open defects, ranked

1. #163 — fractional stream-K fixup selects `stream_k_fixup_general` and NaNs; the
   3090 fails too when its block count is fractional (nb=75, nb=1024). Fix in flight.
2. #161 — unfiltered FA sweep illegal-memory-accesses at the kv_rows n_slices=4 case.
3. #164 — posmask vec drops a KV row at the gridDim.y*nthreads boundary; 0.675 diff
   at n_q=1. Fix in flight.
4. #169 follow-up — the gate model (PTQ1_0) never exercises plain mul_mat_vec_q, so
   that kernel's e2e coverage is op-level only. A Q4_0/Q8_0 model cell is needed.
5. #170 — BF16 activations offered by predicates, accepted by no kernel. Decision in flight.
6. #160 — nvfp4 MUL_MAT wrong results plus mmq.cu:228 assert on n=9.
7. #156 — tests/ do not compile at the tip, so CI cannot see any of this class.
   Highest leverage of the remaining items; the gate run had to hand-carry the file.
8. #158, #159 — MMQ config duplicated with differing copies; kvq table packing
   assumes aux bits <= 8.

## 5. Order of work

1. #156 into the landing train, so the suite that would have caught all eight
   defects runs in CI again.
2. #163 and #161, so `-fa` can become a considered default instead of a hazard.
3. #164, then #170, then #160.
4. An AOS-quantized model e2e cell (Q4_0/Q8_0 GGUF) to exercise mul_mat_vec_q
   outside the op sweep.
5. Landing: the 8+ commit stack onto looped-qwen35, then push.

## 6. Update — landing stack is now 15 commits

Branch `fix/landing-2026-12-20` (sparse worktree /Users/caimlas/.hermes/worktrees/wt-landing)
= d3790a45b5 + 15 commits:

    b37c5a9c3b  FA quantized K/V stride units            (#157)
    2d1c7526c9  FA running max in the posmask vec branch  (#157)
    44ded17ac9  fwht duplicate stage pass + signs         (#165)
    1d8de2f98c  q8_1 AOS d*sum warp reduce                (#166)
    39eb0288ee  keep BF16 out of the mmvq launcher       (#167; was 39b028f98e, re-based)
    0018276f22  fused mmvq gate epilogue                  (#168)
    86c6922cf7  write mmvq result when no fusion          (#169)
    37999ac1f7  bound mmvq write-back by dst rows         (#169)
    a634511111  wrap the rotated K/V block order          (#163)
    afaf70d7d7  rotate gated on type-aware nstages        (#163)
    5b261df70f  posmask vec byte strides                  (#164)
    ebbb664a87  BF16 out of quantized matmul kernels      (#170)
    7f03b86c62  restore test structs/virtuals             (#156)
    2fcf351099  packed 2-bit tolerances                   (#156)
    acbb5dfb6a  filter probe ctx + test-kv-mean-center    (#156)

Verified on the landing tree: CPU build green with tests ON; test-backend-ops
FLASH_ATTN_EXT mask_shared 2/2 and SSM_CONV 2/2; test-quantize-fns OK.

Measured effect of the FA fixes: hsk sweep 3090 5186/80 -> 5231/35 FAIL,
3060 4860/403 -> 5224/42 FAIL, and the unfiltered sweep no longer aborts
(6441 cases, zero CUDA errors).

## 7. Blocked on approval

`/Volumes/tmp` is 100 percent full (0 bytes free) and socrates /home has 2.9 GB.
The final CUDA gate on the 15-commit stack cannot run reliably until space is freed.
Proposed: remove /Volumes/tmp/aptarget (80 GB, cargo targets of landed leaves);
second cut /Volumes/tmp/go-cache (21 GB).
