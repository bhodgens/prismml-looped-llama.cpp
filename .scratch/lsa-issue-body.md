## Summary

Latent Sparse Attention (LSA) - Prefrontal AI + ETH Zurich, arXiv 2610.42147, code at github.com/Prefrontal-AI/latent-sparse-attention - clusters keys in a learned latent space and lets each query score cluster centroids instead of every key. Distilled (D-LSA) or natively-trained (N-LSA) variant. Reported at 10M tokens on Qwen-3.8-27B: 72.4x faster prefill attention per layer, 42.5x decode per layer, 5.7x end-to-end TTFT, 1.5x end-to-end decode on B300.

Filing as a deferred direction per convention, not as work in flight.

## Why it matters to kvq

Orthogonal and composable with the two-tier cache:

- LSA reduces HOW MANY tokens attention touches; kvq reduces HOW MUCH each cached token costs.
- If a query selects k keys instead of T, the exact-Q8_0 prefetch only needs rows for those k keys - LSA selection would cut host-to-device prefetch traffic in proportion to the selection ratio.
- LSA keeps the full KV cache (no eviction), so it does not compete with the 2-bit VRAM tier.

## Why NOT now (blocking facts)

1. Trained weights required. D-LSA needs per-layer projection matrices via distillation; N-LSA needs native training. The fork serves existing looped Qwen3.5 checkpoints as-is; no distilled checkpoint exists for them.
2. New subsystem in ggml. Paper ships H200/B300 kernels plus an SGLang fork, not ggml. Indexer kernels, bucket cache (~24.5 B/token/layer), cluster bookkeeping in the KV cache, graph restructuring - all new.
3. Precision conflict. kvq's correctness story pairs approximate 2-bit tiles with exact Q8_0 rows as ground truth. LSA is lossy by selection. Stacking two approximations requires re-running the Test Gate matrix (F1-F10) and the long-context quality cells under the combined mode.
4. Loop interaction unmeasured. Looped passes (T=3 default) issue queries per pass; the LSA indexer runs per query, multiplying indexer work. Paper covers single-pass graphs only.
5. Scale mismatch. LSA wins matter above ~1M tokens. Current kvq cells sit at the 8192-row publish boundary and 128K-class sims, where the binding constraint is bandwidth/VRAM, not indexer cost (kvq has no indexer today).

## Revisit conditions

Revisit when ANY of:

- Target serving contexts exceed ~1M tokens on this fork.
- A distilled (D-LSA) checkpoint for the looped Qwen3.5 family becomes available.
- The f16-tile e2e cell, the fix/gh67-tile-layout reconciliation, and sm_70 eligibility re-verification are all closed (no open kvq blockers outranking it).

If picked up: first artifact is a prefetch-volume analysis (selected-k-keys vs published-chunk traffic) and a loop-pass indexer-cost model, before any kernel work.

## Sources

- Paper: https://arxiv.org/abs/2610.42147 (v2, 2026-11-03)
- Code: https://github.com/Prefrontal-AI/latent-sparse-attention
- HF: https://huggingface.co/papers/2610.42147
