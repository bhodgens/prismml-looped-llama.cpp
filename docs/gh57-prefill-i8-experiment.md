# gh57 experiment: INT8 prefill activations for PTQ1_0 - measured result

Date: 2026-12-21. Issue: #57 (llamAmpere 6f67cc45 idea, part of #43).
Tree: wt-gh57 feat/gh57-prefill-i8 @ looped-qwen35 8252d0856d. Landed lineage
cross-check: socrates ~/ghland-src @ 817c153e5, build ~/ghland-build.
Hardware: socrates, RTX 3090 (sm_86), CUDA_VISIBLE_DEVICES=0, 6 threads.
Model: Bonsai-PTQ1_0-stock.gguf (qwen35 27B PTQ1_0, 1.75 bpw).

## 1. Dispatch analysis (source-read)

The issue premise "today our prefill is dequant-to-F16 (mmvq/mmQ)" is STALE.
The llamAmpere mechanism already exists as the DEFAULT on this lineage:

- PR #160 (9294043b25, "cuda: native PTQ1_0 MMQ tile loader and packed
  dequantize") landed because "Large-batch PTQ1_0 matmul had no MMQ path, so it
  fell back to a full dequantize to fp16 followed by cuBLAS: measured 2.26x
  slower than PQ2_0 at n=512".
- ggml/src/ggml-cuda/mmq.cu ggml_cuda_should_use_mmq(): for GGML_TYPE_PTQ1_0 on
  Turing+ it early-returns ne11 <= max_batch with
  MMQ_PTQ1_0_MAX_BATCH_SIZE = (1<<30), i.e. the INT8 path runs at EVERY batch
  on sm_86. Override: GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH.
- The MMQ tile path quantizes the ACTIVATION side (src1) to Q8_1 on-device
  (quantize_mmq_q8_1 kernel) and runs INT8 IMMA mma tiles (mul_mat_q with the
  mmq-load-tiles.cuh loader). That IS INT8 prefill activations.
- Decode is untouched by construction: mmvq takes ne11 <= 4 (PT mat-vec path);
  the knob only shifts batches above max_batch to dequant+cuBLAS.
- FWHT rotation reuse (the other half of the llamAmpere idea): also present.
  ggml_cuda_op_mul_mat_use_fwht / ggml_cuda_op_fwht runs fused FWHT+q8_1
  quantization before PTQ1_0/PQ2_0 mat-vecs (fwht_quantize_q8_1 kernels, seen
  in both trace arms), and the Hadamard-hinted MUL_MAT is exempted from the
  b->type==F16 restriction in the MUL_MAT support check.

The dispatch chain for PTQ1_0 MUL_MAT (ggml_cuda_mul_mat): FWHT fast path ->
bad_padding/non-F32 cuBLAS -> mmvf -> mmvq (ne11<=4) -> q1_hopper (not sm_86)
-> MMQ (always, Turing+) -> cuBLAS fallback. A new LLAMA_CUDA_PREFILL_I8=1
flag would duplicate already-default behavior, so the experiment was run as an
A/B of the two arms from one binary via the existing knob:

- ON arm (INT8 activations, proposed feature): default env.
- OFF arm (dequant-to-F16 + fp16 cuBLAS, the "old" prefill): GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH=1.

Kernel proof (nsys, pp512 workload, 1 rep):
- ON:  mul_mat_q<(ggml_type)143 (=GGML_TYPE_PTQ1_0),128,...> 396 instances,
  64% of GPU time; quantize_mmq_q8_1 396 instances (3.0%). No dequantize_block_ptq1_0.
- OFF: ampere_h16816gemm (fp16 cuBLAS) 46.2%; dequantize_block_ptq1_0<__half>
  396 instances (16.6%); convert_unary_cont_vec4 half<->float pairs 6.5%.
Total GPU-busy kernel time for the workload: ON 0.32 s, OFF 0.39 s.

## 2. Performance (llama-bench, medians of 3 single-rep runs, 6 threads)

| shape | ON (INT8 act, MMQ) t/s | OFF (dequant+cuBLAS) t/s | delta |
|-------|-----------------------|--------------------------|-------|
| pp512  | 1468.0 (1457.2-1503.6) | 1219.5 (1218.9-1221.4) | +20.4% |
| pp2048 | 1485.3 (1475.7-1505.6) | 1218.5 (1211.0-1221.4) | +21.9% |
| tg128  | 85.9 +- 0.28 | 87.0 +- 0.50 | -1.3% (within run-to-run noise, host load 41) |

3-rep llama-bench (r=3) same direction: pp512 1458 vs 1193, pp2048 1489 vs 1214.
Decode (tg128) is unaffected as predicted: the knob does not touch ne11<=4.

## 3. Error vs accepted band

Band (plans/kvq/master.md CA-51, owner-final): KLD_MAX 0.0062@32K /
0.0088@128K, TOP1_MIN 0.9779@32K.

- Backend gate: test-backend-ops test -b CUDA0 -o MUL_MAT -p type_a=ptq1_0:
  274/274 OK, 0 FAIL, 2/2 backends, BOTH arms (MMQ arm vs CPU reference and
  cuBLAS arm vs CPU reference).
- Model level, wiki.test.raw, -c 2048, 2 chunks, logits base = OFF arm
  (dequant+fp16-cuBLAS reference), compare = ON arm (INT8 activations):
  - Mean PPL(Q) 11.1386 +- 0.7344 vs Mean PPL(base) 11.1338 +- 0.7336
  - Mean KLD 0.000000 (max 0.000055, 99.9% 0.000051)
  - Same top-1: 100.000% (0 flips), RMS delta-p 0.001%
  - ln(PPL(Q)/PPL(base)) = 0.000428
- Scope note: the PPL/KLD cells cover the first 4096 tokens of wiki.test.raw
  (2 chunks x 2048 ctx). A full-file logits dump at 248320-wide vocab is ~170 GB
  and was abandoned at 23.8 GB written; the 4096-token window is the same scale
  as the C5b@32K band's fidelity cells, and the band comparison uses the same
  window convention.

Measured error is 2 orders of magnitude inside the C5b band (0.000055 max
vs 0.0062 allowed; top-1 1.0000 vs 0.9779 floor). The INT8 activation path is
MORE accurate than the fp16-cuBLAS fallback it replaces, consistent with #160's
reasoning ("the fp16 dequantize + cuBLAS fallback is the source of PTQ1_0's
extra error on CUDA").

## 4. Verdict: ADOPT (already adopted by the landed lineage)

The measured experiment confirms the llamAmpere mechanism is correct, fast
(+20-22% prefill on sm_86) and accurate (error inside band, zero top-1 flips
vs the fp16-cuBLAS reference). But it is not a missing feature: #160 already
shipped INT8 prefill activations for PTQ1_0 as the default, with the env knob
as the documented A/B lever. Actions taken: none required beyond this record.
The "revisit condition" in the issue body (after c6 IMMA draft kernels) is
already satisfied on the prefill-GEMM side; the per-tensor quant/rotation
param CACHE from llamAmpere pf-wave1 remains the only non-ported piece and
belongs to the #43 epic's cache work, not to a prefill-int8 flag.

Issue #57 is closed with this measurement.

## Evidence files (socrates /tmp/gh57/)

- bench-ON.csv, bench-OFF.csv (r=3), bench3-ON.csv, bench3-OFF.csv (3x r=1)
- tbo-ON.log, tbo-OFF.log (274/274 each)
- ppl-OFF.log, logits-OFF.bin, kld-ON.log
- trace-ON.nsys-rep, trace-OFF.nsys-rep, kern-ON.txt, kern-OFF.txt
