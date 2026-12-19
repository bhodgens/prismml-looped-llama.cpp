## Goal

Land .scratch/3090-fork-review.md section 4 cherry-pick items 2-10 (item 1, 499cfcc9db, is already landed as 94a6fe0b9f) onto the rebased base from the rebranch sub-issue. Order by value/conflict-risk as ranked in the review:

1. 054a1babf3 - mma K/V read-order rotation for L2 (direct large-KV decode win on 3090)
2. 4a32c88fe9 - constant V load length, mma (tiny decode win)
3. 87fc32a540 + 1f073164f9 - MMVF few-row + warp-per-row BF16 mat-vec (mmvf.cu is kvq-clean, applies clean)
4. 7ec7912a93 - MMQ stream-k column-tile order (prefill win; medium churn)
5. 4530d1c836 + 1e9833634c - MUL_MAT_ID contiguity + mm_ids specialize (Qwen MoE is our main model class)
6. 019951ec44 - one-thread-per-row softmax/sum_rows for short rows
7. 17580c6f2b + 2cbfc3cf34 - CUDA 13 dp4a hint + SKU-aware F16/BF16 acc gating
8. 786da85942 - consistent mma ncols2 selection (manual merge: sits next to posmask gates in fattn.cu)
9. 96ffc6887f + 8d406b03ce + d277087825 - BF16 residual / q8_1 RMS rows cluster (f16-tile configs)

Note: PrismML-Eng codex/upstream-perf-cuda already carries some of these under rewritten SHAs (see parent epic). Take their resolution instead of re-conflicting where equivalent.

Skip: NVFP4/F8 items (Blackwell-oriented, sm_89+), sm_60-only Pascal nwarps, RDNA/HIP tuning.

## Exit criteria

- all listed commits cherry-picked or consciously skipped with a note
- 3090 sm_86 build green
- decode/prefill tokens/s no regression on the standard fork workload

Parent epic: #<epic>
