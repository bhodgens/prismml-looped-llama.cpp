# Research: porting "Photon prefill" enhancements into the kvq engine

Date: 2026-12-24. Scope: desk research only, no code changed.
Question: would porting "Photon prefill" techniques into this fork's kvq
tier-2 packed KV cache gain prefill performance?

## 1. What "Photon" actually refers to (four candidates)

The name is ambiguous in public sources. Four distinct things use it:

1. **PHOTON, the Fujitsu model architecture** (Ichikawa et al., Fujitsu /
   RIKEN, arXiv 2512.20687, Dec 2025). A hierarchical autoregressive MODEL
   that replaces token-by-token "horizontal" scanning with "vertical"
   multi-resolution latent streams. Its prefill never reads the full
   context. It is a training-time architecture change, not an inference
   engine drop-in. Source: https://arxiv.org/abs/2512.20687

2. **Photon, the Moondream inference engine** (M87 Labs). A closed-source
   serving engine that compiles each model into a single GPU "megakernel"
   program. Its published techniques are megakernel compilation (one GPU
   program for the whole model, removing CPU-GPU launch chatter) and
   "pipelined decoding" (overlap CPU housekeeping with GPU forwards so the
   GPU never idles between decode steps). Sources:
   https://moondream.ai/photon ,
   https://moondream.ai/blog/photon-2-launch ,
   https://moondream.ai/blog/popping-the-gpu-bubble

3. **Photon / cuPhoton, the Princeton-NVIDIA line of CUDA libraries** for
   sparse matrix / light-transport computation (cuSPARSE-style SpMM on
   tensor cores). This is scientific computing, not LLM inference; there is
   no "Photon prefill" pipeline here. Sources:
   https://docs.nvidia.com/cuda/cusparse/index.html ,
   https://www.nvidia.com/en-us/high-performance-computing/ai-for-science/cuphoton/

4. **Small third-party CUDA inference engines named photon** (e.g.
   https://github.com/lumia431/photon_infer : batched paged attention,
   vectorized loads). No published prefill-specific technique beyond
   standard paged-attention + FlashAttention design that llama.cpp already
   has (fattn). Source for llama.cpp FA:
   https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu

Which one does this fork most plausibly mean? The repo itself answers this:
`docs/attempt-blockprune.md` and the README status block record a completed
"PHOTON-derived prefill block pruning" attempt (branch `not-photon`, epic
#140, closed 2026-12-20 as MEASURED-NOT-WORTH-IT) derived from the **Fujitsu
PHOTON paper (candidate 1)**, applied at inference time as KV block pruning.
So the standing meaning of "Photon prefill" in this repo is candidate 1's
inference-time analogue. Candidate 2 (Moondream) is the only other one with
a real prefill-adjacent pipeline, and it is evaluated below for
completeness.

## 2. What concrete techniques each candidate uses for prefill speedup

### Fujitsu PHOTON (candidate 1)

- Trained hierarchy: a bottom-up encoder compresses tokens into low-rate
  contextual states; top-down decoders reconstruct fine-grained token
  representations in parallel; recursive generation updates only the
  coarsest latent stream.
- The inference-time portable analogue (what this fork already tried):
  block pruning - score 64-token KV blocks per query tile, keep top-R plus
  a small sink window, mask pruned tiles in FlashAttention. Third parties
  reported 1.5-2.2x prefill on Vulkan iGPU rigs (cited in
  docs/attempt-blockprune.md).
- Key point: it reduces ATTENTION COMPUTE and KV reads during prefill.

### Moondream Photon (candidate 2)

- Megakernels: the whole model becomes one GPU program; removes kernel
  launch and CPU-GPU synchronization overhead, and lets the compiler fuse
  across operator boundaries. Source:
  https://moondream.ai/blog/photon-2-launch
- Pipelined decoding: launch the next forward while the CPU commits the
  previous token; the sampled token never leaves the GPU; ping-pong buffers
  and CUDA-graph capture. Source:
  https://moondream.ai/blog/popping-the-gpu-bubble
- Prefill is launched "as just another kind of work in the same program"
  (third-party writeup: https://randomchaos.us/articles/security-teams-mislabeled-the-gpu-bubble/ ).
  There is no prefill-specific algorithm; the wins are launch-overhead and
  bubble-elimination wins that mostly show up in decode and in small-batch
  latency. Blackwell-specific flash-attention kernels for decode and prefill
  exist (https://moondream.ai/blog/photon-1-2-0-update), which is kernel
  tuning, not a new prefill algorithm.
- For contrast, the mainstream prefill techniques in vLLM / SGLang are
  chunked prefill and decode-piggybacking (Sarathi): https://arxiv.org/abs/2308.16369 .
  This fork already chunks prefill (8192-row chunks) and already pipelines
  publish work, so the generic chunked-prefill idea is present.

### Photon CUDA libraries (candidate 3)

No LLM prefill pipeline exists. Not applicable; excluded from further
analysis.

## 3. Applicability to THIS engine's prefill path

This fork's kvq prefill is not attention-bound. Measured decomposition
(docs/gh114-64-110-tier2-mechanism.md, all numbers traced to measured
artifacts):

- Prefill processes 8192-row chunks. Each chunk's publish = CPU codec fit
  (covariance + V-shape rotation + encode, three O(C*D^2) CPU passes,
  ~110 Gop per chunk) + H2D upload (~61 MB, ~8.5 ms at the 7.2 GB/s
  ceiling - minor).
- The fit is ~44 s/chunk on the 3060 host (28.6-45.3 s measured), already
  fanned 15x across 12 fit threads (146-166 s -> 10.7-13.1 s on R9700,
  commit d88e97a9b). KVQ_PREFILL_WINDOW=1 serializes publish with prefill.
- Result: kvq prefill 378 tok/s vs dense q8 1080-1428 tok/s. The gap is
  almost exactly the fit time (measured delta 30.6 s ~= one fit per
  8192-row chunk).
- The GPU-side packed coarse scan is a DECODE-time cost (132 ms/token at
  127.5K, ~260x above its bandwidth floor), not the prefill bottleneck.

Now map each Photon technique against that:

| Technique | Attacks | Present here? | Would it touch the fit bottleneck? |
| --- | --- | --- | --- |
| PHOTON block pruning (candidate 1) | attention compute + KV reads during prefill | tried, branch not-photon | No - the fit is CPU scalar work; pruning reduces GPU attention work that is already fast |
| Moondream megakernel (candidate 2) | kernel launch overhead, CPU-GPU chatter | no, but launch overhead measured < 0.3 ms/token | No - fit is on CPU, not a launch-bound GPU path |
| Moondream pipelined decode (candidate 2) | GPU idle bubbles between steps | already landed as async publish pipelining (the 108 -> 378 tok/s gain) | Partially - this is the ONE idea already harvested |
| Blackwell FA kernel tuning (candidate 2) | dense attention kernels | n/a (RDNA3/older NVDA targets) | No |
| Photon CUDA libs (candidate 3) | sparse linear algebra | n/a | No |

Direct evidence, not just reasoning: the closest candidate was already
ported and measured. docs/attempt-blockprune.md records prefill going DOWN
22-67% at every depth because the host-side scorer added CPU work linear in
context - exactly the resource (CPU, linear-in-context) the kvq fit already
consumes. The failure mechanism generalizes: any Photon-style technique
that adds host-side per-chunk work stacks onto the same CPU budget as the
fit and makes prefill worse, and any technique that speeds up GPU attention
attacks the part of the path that is already at 1080-1428 tok/s dense and
is not the bottleneck.

The one genuinely transferable idea - overlap CPU housekeeping with GPU
work (pipelined decoding) - is already in the engine as the async publish
pipelining that produced the measured 108 -> 378 tok/s improvement. The
remaining upside on that axis is making LLAMA_KVQ_ASYNC_PUBLISH default and
decoupling the join from the decode path (ranked fix #1 in
gh114-64-110-tier2-mechanism.md, ~150 LOC, no Photon provenance needed),
plus cutting fit work itself (fix #2: skip/downsample the V vshape pass =
62% of fit flops; GGML_KVQ_NO_VGAIN already exists; 3-4x fit reduction
projected). Those are native kvq levers, not Photon ports.

## 4. Expected gain estimate

- Fujitsu-PHOTON-style pruning: negative to zero for kvq prefill. Measured
  -22% to -67% on the dense path in this repo; under kvq the same host
  scoring would additionally collide with the fit. Expected delta on the
  378 tok/s number: none, or negative.
- Moondream-PHOTON-style megakernels: not portable at all (closed-source
  compiler producing per-chip programs; llama.cpp is graph-scheduled). Even
  if it were, the prefill bottleneck is CPU fit, not launch overhead.
  Expected delta: 0 on the bottleneck.
- Pipelining: already harvested (the 3x prefill gain 108 -> 378 tok/s).
  Residual upside belongs to the native async-publish-default and
  fit-cost-reduction work items above, estimated there at fit 11 s ->
  ~3 s/chunk, which is the credible path toward closing the 378 vs 1080
  gap - independent of anything named Photon.

## 5. Recommendation

### DO NOT PORT

Reasoning:

1. The bottleneck is CPU codec fit + publish scheduling, not attention
   compute. Every documented Photon technique targets GPU attention or
   launch overhead, i.e. the part that is already fast.
2. The nearest candidate (Fujitsu PHOTON inference-time block pruning) was
   already attempted in this repo and measured as a prefill regression
   (docs/attempt-blockprune.md, epic #140 closed MEASURED-NOT-WORTH-IT).
   Porting it into kvq would stack host work onto the same CPU budget as
   the 44 s/chunk fit.
3. The transferable concept (overlap CPU and GPU work) is already
   implemented as async publish pipelining; the remaining gains come from
   native kvq work items (make async publish default + decouple join;
   reduce fit flops via V-gain skip or covariance subsampling), not from
   any Photon port.
4. Moondream Photon is closed-source and architecturally incompatible
   (megakernel compilation vs ggml graph scheduling); its decode-side wins
   do not address a CPU-codec bottleneck anyway.

Revisit trigger (consistent with the one recorded on epic #140): if the
native fit-cost fixes land and prefill is still the charter bottleneck at
256K, device-side fitting (parked leaf-02a direction, ggml_kvq_fit
COV/ROT/GAIN modes) has a far larger ceiling than any Photon technique.

## Sources

- PHOTON: Hierarchical Autoregressive Modeling (Fujitsu) -
  https://arxiv.org/abs/2512.20687
- Moondream Photon engine page - https://moondream.ai/photon
- Photon 2.0 launch (megakernels) - https://moondream.ai/blog/photon-2-launch
- Popping the GPU Bubble (pipelined decoding) -
  https://moondream.ai/blog/popping-the-gpu-bubble
- Photon 1.2.0 (prefill/decode FA kernel tuning) -
  https://moondream.ai/blog/photon-1-2-0-update
- Third-party note on Photon prefill-as-work -
  https://randomchaos.us/articles/security-teams-mislabeled-the-gpu-bubble/
- NVIDIA cuSPARSE / cuPhoton (Photon CUDA library line) -
  https://docs.nvidia.com/cuda/cusparse/index.html ,
  https://www.nvidia.com/en-us/high-performance-computing/ai-for-science/cuphoton/
- photon_infer (third-party CUDA engine) - https://github.com/lumia431/photon_infer
- llama.cpp FlashAttention - https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu
- Sarathi chunked prefill - https://arxiv.org/abs/2308.16369
- Local measured evidence: docs/attempt-blockprune.md ,
  docs/gh114-64-110-tier2-mechanism.md , README.md status block
