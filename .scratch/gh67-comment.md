Design doc + decision ask for round 3 (pre-decoded f16 resident tiles):

- Design doc: `.scratch/predecode-design.md`
- Decision summary: `.scratch/predecode-decision-summary.md`

TL;DR of the ask:

**Decision requested:** approve round 3 = pre-decode the resident set to f16 fragment tiles at publish time, consumed by a tile-fed RDNA WMMA kernel, env-gated default-off.

**Cost:** engineering at the scale of the wmma-r2 port (tile store + publish hook + invalidation in llama-kvq-store, tile-fed kernel consumer + gate in kvq-attn.cu, probe extension, one R9700 e2e cell). Publish-time marginal cost is negligible: the fit pass already dequantizes every row, tiles are one extra 4.0 MiB write per unit, <25 ms against a measured 53.5-116 s page fit. Memory: 256 MiB constant across 16 layer slots (4101 resident rows, K+V), flat with context depth.

**Buys:** the identified 5x-enabler. wmma-r2 proved the packed kernel is fill-bound, not mma-bound (equivalence nmse 0.0; WMMA ~0.7x SIMT because both burn scalar 2-bit decode per lane). With pre-decoded f16 tiles stored in the validated fill map (fragment (L,f) = cell [8*(L/16)+f][L%16], A transposed, D=A*B), the per-lane decode loop collapses to f16 loads. Honest caveat: the measured ratio needs the e2e cell - probe timings were 95-100% GPU-contended upper bounds and no tile-fed timing exists yet; the fill-bound structure conclusion is stable, the 5x number is not yet demonstrated.

**Does NOT:** touch the K2V1 packed bulk tier (codes+tables remain source of truth, tiles are a derived cache), change capacity (resident cap stays 4096+4), tile whole chunks (2.50 GiB / 8.8x payload - rejected), or touch CUDA/sm_80 or sm_70 paths.

**Recommendation: GO, gated and staged.** `GGML_KVQ_PREDECODE_TILES` default off; dense-path identity verified with gate off; per-page generation counter falls back to packed decode on stale tiles (rollback = unset the env). Stage 1: probe-extension timing on idle gfx1201, gate >= 2x over the r2 WMMA number before integration. Stage 2: R9700 127K e2e cell for the honest measured ratio vs the 6.4 t/s packed baseline / 20.4 t/s q8 reference.

Note: this post is written ahead of the lane-1 f16-tiles implementation report; the engineering-size figure in the decision summary is an estimate and will be reconciled against the landed diff.
