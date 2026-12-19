# kvq tuning guide

Every kvq dial, sourced from `common/arg.cpp` (grep kvq), `src/llama-kvq-params.h`,
and the store env knobs in `src/llama-kvq-store.{cpp,h}`. Issue tracker: #79.
Deployment context: docs/looped-deployment.md section 7. Loopres (loop-residual
aliasing) context: docs/loopres-aliasing-design.md.

kvq is DEFAULT OFF. With no flag the graph builds zero kvq nodes and outputs are
byte-identical to the dense path (scripts/kvq-parity.sh cell P4).

## CLI dials

### --kvq
- what: enable the kvq two-tier KV cache for the full-attention layers.
- default: off.
- implies: `-ctk q8_0 -ctv q8_0` and `--flash-attn on` (common/arg.cpp:2498-2512,
  env mirror LLAMA_ARG_KVQ).
- when to change: deep-context runs where the f16/q8 KV no longer fits or the
  packed coarse path is wanted. Leave off otherwise; never combine with
  multi-sequence (-np > 1): the flag forces -np 1 (common/common.cpp:1462-1468,
  gh #73; LLAMA_KVQ_FORCE_NP keeps N but eligibility then refuses multi-seq and
  inference stays dense).
- evidence: #9 campaign; default-off identity gate kvq-parity.sh P4.

### --kvq-tier N
- what: residency tier. 1 = VRAM-only (stage-1 bring-up), 2 = host mirror
  (exact q8 rows in pinned host RAM + compressed codes resident in VRAM).
- default: 2 (host; src/llama-kvq-params.h:22).
- when to change: tier 1 when VRAM alone holds the working set and no host-ring
  PCIe traffic is wanted; tier 2 for deep contexts beyond VRAM.
- evidence: gh #89 (why tier-2 host path was 0.31x), post-#65/#71 parity:
  tg128 q8 56.02 t/s vs kvq tier-2 55.80 vs tier-1 55.68 (docs/looped-deployment.md 7.4).

### --kvq-resident-cap N
- what: VRAM resident LRU capacity in rows.
- default: 4096 (src/llama-kvq-params.h:26).
- when to change: more resident rows = less coarse-scan load = faster and closer
  to q8, trading VRAM linearly (#79 issue body). Constraint: the residency unit
  is ROWS not chunks; the only coupling is prefetch_n <= min(cap, n_crow - n_sink)
  (CA-16, plans/kvq/master.md:1107). A cap below one 8192-row chunk starves the
  packed path (gh #80).
- evidence: #79 (sweep {2/1, 2/4, 4/4} x {cap 8192, 16384} at 127K on R9700 was
  the planned bake-in), gh #80 e2e cells.

### --kvq-bits-k N / --kvq-bits-v N
- what: average bits per key / value component in the compressed codes.
- range: 0-8 each (common/arg.cpp:2531-2549; env LLAMA_ARG_KVQ_BITS_K/_V).
- default: 2 / 1 (src/llama-kvq-params.h:24).
- when to change: bits are THE quality lever at fixed kernels (#79). 2/1 fails
  the quality band and degenerates on adversarial text; 4/4 generates clean
  (sealkv A/B + #71 re-gate). Raise bits when band cells fail, lower only with a
  re-run band cell on the exact config.
- evidence: #79, gh #71 verdict (/Users/caimlas/kvq-audit/gh71-verdict.md),
  C5b bars top-1 0.9779@32K / 0.9686@128K (frozen; c5b-evidence.md).

### --kvq-lead N
- what: N-2 lookahead depth in chunks for the prefetch trigger.
- default: 2 (src/llama-kvq-params.h:28; env LLAMA_ARG_KVQ_LEAD).
- when to change: T=1-only ship mode assumes lead=2. Do not change without the
  leaf-05 recall instrument (docs/looped-deployment.md 7.6 trigger 4: lead-1
  variant clears the recall cliff -> re-price).
- evidence: plans/kvq/05-decision.md (leaf 05 CLOSED NOT-NOW).

### --kvq-loopres BK,BV
- what: loop-residual aliasing (gh #68 phase 4): code the later-pass planes as
  low-bit delta rows against the pass-0 anchor plane, aliasing them into the
  anchor chunk page. BK,BV = avg bits per K/V component, 1-4 each. Planes = T-1
  (2 today at T=3). Default OFF; without it T>=2 + --kvq refuses (gh #78 gate,
  src/llama-kvq-params.h:70-78).
- when to change: required for the looped T=3 ship tier at depth. BK,BV=1,2 is
  the measured config (criterion-4 A/B: decode -1.7 pct vs anchor-only, prefill
  wash, 3090 sm_86, /Users/caimlas/kvq-audit/loopres-phase4.md:279-291).
- evidence: #68, docs/loopres-aliasing-design.md (phase-2/3 sim: delta planes
  MORE depth-stable than full copies), loopres-phase4.md (engine A/B).

## cparams-only dials (no CLI flag; frozen by plan/kvq C2/C4)

| dial | default | what | evidence |
|---|---|---|---|
| chunk_rows (kvq_chunk_rows) | 8192 | rows per codec chunk; page/chunk geometry unit | frozen by leaf 01 from C2 (src/llama-kvq-params.h:25); LLAMA_KVQ_TEST_GEOM shrinks it in tests only |
| n_sink (kvq_n_sink) | 4 | pinned attention-sink rows, never evicted (store.cpp:453-488) | C4; sink rows bounded in the coarse mask (store.cpp:775) |
| prefetch_n (kvq_prefetch_n) | 1024 | prefetch selection readback budget; coupling prefetch_n <= min(resident_cap, chunk_rows - n_sink) (CA-16) | leaf 05 / gh #40 |
| max_batch (kvq_max_batch) | 8 | spec-verify ubatch width bound for the prefetch topk assert (store.cpp:1745, kvq_test_pf_bounds) | leaf 05 |

Changing these means editing src/llama-kvq-params.h and re-running the band
cells; there is no CLI surface by design (C2 froze the geometry).

## Env kill switches and knobs (all getenv-presence unless noted)

| env | default | effect | site |
|---|---|---|---|
| LLAMA_KVQ_DISABLE=<any> | unset | kill switch -> eligibility refused, full dense path, zero kvq nodes. Presence check: =0 STILL disables | src/llama-graph.cpp:93 |
| LLAMA_KVQ_LOOPRES=0 | unset | loopres kill: active planes forced 0, byte-identical to --kvq-loopres unset (src/llama-kvq-params.h:40-50) | inline |
| LLAMA_KVQ_DENSE_FALLBACK=<any> | unset | restores the dense q8-identical FA path in ring mode (else the store overrides the posmask gate so packed runs); escape hatch for invariance cells | src/llama-graph.cpp:3424-3427 |
| LLAMA_KVQ_FORCE_NP=<any> | unset | keep -np N with --kvq (else clamped to 1); inference then stays dense (multi-seq refusal) | common/common.cpp:1462 |
| LLAMA_KVQ_SYNC_PUBLISH=<any> | unset | restore the INLINE chunk fit on the poll/decode thread. Default is the async worker handoff (commit b2ff1a9e7b, gh #64) | src/llama-kvq-store.h:1031 |
| LLAMA_KVQ_ASYNC_PUBLISH | (legacy) | pre-b2ff1a9e7b opt-in for the async handoff; on the current tip async is already the default and this env is no longer read (gh #124 A/B below used it when it was live) | history |
| LLAMA_KVQ_FIT_THREADS=N | unset=auto | fit fan width; 0/auto = one thread per fit unit up to hw concurrency, 1 = old serial fit | src/llama-kvq-store.h:548-556 |
| LLAMA_KVQ_FIT_PROFILE=<any> | unset | print the per-phase fit histogram (gh #64) | src/llama-kvq-store.cpp:1925 |
| LLAMA_KVQ_UP_REPEAT=k | unset (=1) | test knob: repeat every base upload k times to emulate a slower bus | src/llama-kvq-store.cpp:593 |
| LLAMA_KVQ_TEST_GEOM=crow,pf,cap | unset | test knob: shrink coarse geometry for tiny fixtures; unit/e2e cells ONLY | src/llama-kvq-store.cpp:79 |

## Recommended starting config

Loopres ship config at depth (looped T=3 model, LLAMA_LOOPED_PASSES=3):

    LLAMA_LOOPED_PASSES=3 llama-cli -m <looped-model.gguf> \
      -sm none -ngl 999 -fa on \
      --kvq --kvq-loopres 1,2 \
      -c 32768 -n 64 --temp 0

- `-sm none -ngl 999` is REQUIRED for engagement: the f32 looped GGUF otherwise
  splits attention across GPUs and the store refuses (one-device contract,
  loopres-phase4.md:279-286).
- The kvq T>=2 gate needs loopres active with planes == T-1; plain `--kvq`
  without `--kvq-loopres` refuses at T=3 (gh #78).
- Measured: 3090 sm_86 criterion-4 A/B, packed anchor-only gen 34.7 t/s vs
  packed+loopres 34.1 t/s (-1.7 pct, prefill wash), pinned 1.09 GiB;
  V100 sm_70 numerics verified on the same build family (loopres-phase4.md
  wave-3, 2026-12-16). Band re-run at 128K vs 0.9762/3124 remains the open
  gate (leaf-04, #114).
- Sinks, chunk rows, lead, prefetch stay at defaults. Do not add --kvq-tier 1
  or higher bits without a fresh band cell (#79 sweep pending).
