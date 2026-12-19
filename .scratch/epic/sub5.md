## Goal

Verification battery for the completed rebranch, per .scratch/3090-fork-review.md and the #29935-style protocol, on the RTX 3090 (SM_86):

- correctness: kvq 2-bit op golden-output comparison pre/post rebranch; posmask dense f16 path bit-identical; FA mask scan shared-mask case (94a6fe0b9f) regression test; looped/MTP end-to-end decode sanity
- perf: decode + prefill tokens/s vs the pre-rebranch baseline on the standard fork workload; confirm upstream wins from the cherry-pick wave materialize (L2 rotation, stream-k, MoE contiguity)
- memory/serving: multi-seq unified KV via flash_attn_ext_rows on 24 GB (upstream 1b6935b227 scenario)
- build matrix: sm_86 CUDA, CUDA 13 toolchain (17580c6f2b dp4a hint), debug + release

Gates: any correctness regression blocks merge back to looped-qwen35; any perf regression >2% decode or >5% prefill on the reference workload needs a filed rationale or revert.

Parent epic: #<epic>
