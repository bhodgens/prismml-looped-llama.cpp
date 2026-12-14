# loopres 00: engine surface audit (W2/W3 briefs input)

Read-only audit of the engine code the loopres leaves touch. Tree: plan/loopres
worktree @ 9d5552f07; its src/, common/, tools/, ggml/ are byte-identical to
origin/plan/kvq @ ee3ca4b2a (the doc-only diff check: `git diff --stat
origin/plan/kvq plan/loopres -- src/ common/ tools/ ggml/` is empty). All
file:line cite that tree. Confidence tags: [H] = verified by reading the cited
code this session; [M] = inferred from code shape, not executed (no GPU, no
build run here).

Design contract: docs/loopres-aliasing-design.md sec 4.2/4.3 (L1 addressing
alias, +1-word decode fetch, MTP interaction), plans/loopres/master.md.

---

## 1. Call-graphs today, and where aliasing rides

### 1a. Decode-step row WRITE (one looped-pass K row, per token)

Today (T-slot layout, packed store engaged):

1. `llama_context::decode` -> memory prepare/poll:
   - `src/llama-context.cpp:2027-2030` - per-ubatch: `kvq_store->packable(ubatch)`
     then `kvq_store->poll(ubatch, *kv)`; poll is the single-seq,
     contiguous-position contract (`src/llama-kvq-store.cpp:1272-1337`; the
     pos contiguity test is at :1291-1293, reject -> graph stays dense).
   - `poll` sets `ub_lo/ub_hi` (one position range, NO pass dimension), bumps
     `epoch` (`src/llama-kvq-store.cpp:1329-1334`), and in ring mode calls
     `publish_chunks(seq_id)` (:1331).
2. Graph build (looped model): `src/models/qwen35-looped.cpp:494` `run_layer`
   -> `build_layer_attn` -> `llm_graph_context::build_attn`
   (`src/llama-graph.cpp:3566`) -> rope-fused store path
   (`src/llama-graph.cpp:3728-3733`: `mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il)`).
   The slot index `il` is the VIRTUAL slot: pass p layer i runs at slot
   `m_loop_n_phys + (p-1)*span + i` (`src/models/qwen35-looped.cpp:572`), pass 0
   at physical slots (:555).
3. Slot -> buffer: `llama_kv_cache_context::cpy_k`
   (`src/llama-kv-cache.cpp:3414-3416`) -> `llama_kv_cache::cpy_k`
   (`src/llama-kv-cache.cpp:1628-1672`): `ikv = map_layer_ids.at(il)` (:1631),
   final hop `ggml_set_rows(ctx, k, k_cur, k_idxs)` (:1672). k_idxs are CELL
   indices (same cell row for all T slot buffers of a position), set by
   `set_input_k_idxs` (`src/llama-kv-cache.cpp:1967`).
4. Ring mode (tier-2): the cache buffers were re-homed to pinned host
   (`src/llama-kv-cache.cpp:1495-1537 move_bufs`, "KV cells re-homed"), so step 3
   writes q8_0 rows straight into the ring. The page pipeline then copies:
   `publish_chunks` ring-cell -> page-rows memcpy loop
   (`src/llama-kvq-store.cpp:1856-1866`, per (chunk c, row r, group g), reads
   `l.k_cache->data + cell*nb1`), then fit+encode
   (`publish_fit_range` :1905-1948; word fill via `src/llama-kvq-store.h:385-391`).
5. Tail upload: the graph's KIND_JOIN trigger (`build_decode_graph`
   `src/llama-kvq-store.cpp:1990-2014`) fires the copy callback
   (`src/llama-context.cpp:798` -> `store::copy` `src/llama-kvq-store.cpp:1572`;
   ring branch :1580-1600 `issue_tail`).

WHERE A DELTA SUB-PLANE RIDES [H]:
- Write side: between step 4's memcpy and the fit. Per design doc 4.1 the delta
  planes append to the SAME pinned page buffer (`dkc[p]`/`dvc[p]` sections after
  the anchor kc/vc/tab); the ring source for pass p today is slot-group p's
  cache tensor (per-`l.il` layer entry, store ctor `src/llama-kvq-store.cpp:475-481`
  + `layer_ids()` :762). Under L1 the store's per-layer entry needs a
  per-pass SOURCE tensor list (slot 0..p share one group in the cache, but the
  pass-p K row is produced in the pass-p `run_layer` call, so the ring mirror
  needs a pass dimension in step 3/4 addressing: (cell, pass) ->
  (page, row, sub-plane)).
- Read side: 1b below.

### 1b. Fine-kernel row READ (packed coarse attention, resident row)

1. Node build: `llm_graph_context::build_attn_mha` gate
   `src/llama-graph.cpp:3362-3370` (packed branch: FA-only, single-stream,
   q8_0 k/v, no posmask unless ring override :3348-3349), calls
   `kvq_store->build_decode_graph` (`src/llama-kvq-store.cpp:1990`).
2. CUDA kernel: `ggml/src/ggml-cuda/kvq-attn.cu`
   - `kvq_coarse` kernel (:98). Packed-row fetch loop = the `stage` lambda:
     K words `kvq_cp4(sk + (i+1)*KVQ_LDR + r, src + r*a.kc_nb1 + 4*i)`
     (:149), loop body :143-152; V (+gain word) copy at :166, loop :160-172;
     row base addressing `src = a.kc + (tr - t*a.n_crow)*a.kc_nb1 + g*a.kc_nb2 +
     (int64_t) a.pt[t]*a.kc_nb3` (:147; `a.pt[t]` = logical chunk -> physical
     page, kvq-attn-launch.cuh:57).
   - Unpack: word-major staging `KVQ_LDR = KVQ_T + 8` = 72 words/column
     (kvq-attn-launch.cuh:23); mma operand build via `kvq_pair` from
     `s_kp`/`kpair` table (:313-331); V gain word read at :392-393
     (`sv[(a.nwv+1)*KVQ_LDR + la]`).
   - Precise/tail kernel `kvq_precise` (:493): reads RAW q8_0 rows
     (`fetch_q8` :545-565), row index either resident slot via
     `a.ridx[sr + g*a.ridx_nb1]` (:596) or tail row `a.ncs + sr` (:600).
     Under aliasing the tail window rows are still full per-pass q8_0 mirrors
     (the ring holds the graph's writes), so the delta sub-plane rides ONLY in
     the coarse packed path; the precise path is pass-blind [H].

### 1c. L1 ONE-slot vs today's T-slot layout - exact diff points [H]

- Slot expansion: `looped_n_slots(n_phys, start, end, T_max) =
  n_phys + (T_max-1)*span` (`src/models/qwen35-looped.cpp:18-23`); applied at
  load: `hparams.n_layer_all = n_slots (+nextn)` (:156-162); per-pass hparams
  mirror (:163-173); MTP block gets its own slot (:175-185).
- Weights ALREADY alias: `layers[il] = layers[looped_layer_phys(...)]`
  (`src/models/qwen35-looped.cpp:390-397`). Only the KV buffers are T-fold.
- Cache allocation is per virtual slot: `llama_kv_cache` loops
  `n_layer = hparams.n_layer_all` (`src/llama-kv-cache.cpp:105`), creates one
  k/v buffer per il (`:174-258`, `map_layer_ids[il] = layers.size()` :256).
  There is an existing per-slot buffer-sharing hook the L1 leaf can reuse:
  the `layer_reuse_cb` path (`src/llama-kv-cache.cpp:261-281`,
  `map_layer_ids[il] = map_layer_ids[il_reuse]` :279) - today set only for
  GEMMA3N/GEMMA4 (`src/llama-model.cpp:3281-3295`), never for qwen35_looped.
- kvq store registration: ctor builds one `layer` per cache layer id
  (`src/llama-kvq-store.cpp:475-481`, `kv.get_layer_ids()` via `layer_ids()`
  :762-766) - under T-slots that is n_phys + (T-1)*span store layers; under L1
  it collapses to n_phys entries with in-page delta appendices. The graph-side
  slot arg at `run_layer(il)` (qwen35-looped.cpp:572) must become
  (base_slot, pass) - the pass index is kernel-side per design L1, so the
  visible slot map collapses while the GRAPH keeps addressing passes.
- Build-time interaction today: the packed path is REFUSED for T != 1
  (`src/llama-graph.cpp:111-114`, `cparams.loop_passes != 1`; set live by the
  looped graph ctor `src/models/qwen35-looped.cpp:468-472`). So TODAY a looped
  run never touches the packed store at all (gh #78 gate). The loopres leaf
  lifts exactly this gate behind `--kvq-loopres`. [H]

---

## 2. Every (slot, pass) row-independence assumption

Count: 14 sites, 8 subsystems. What breaks under aliasing in one line each.

1. seq_rm (attn side): `src/llama-kv-cache.cpp:442-500` - frees CELL metadata
   once while T per-slot buffers hold T physical rows at the same cell index;
   per-slot data is never touched (safe today BECAUSE rows are independent).
   Under separate delta pages, a freed anchor row leaves orphaned delta rows
   that can never be reclaimed. (Safe iff deltas are co-resident in-page, L2.)
2. seq_rm (hybrid fan-out): `src/llama-memory-hybrid.cpp:143-149` - rm applied
   to mem_recr then mem_attn as one op; the attn side must perform the
   anchor+delta truncation atomically or the rollback pair desyncs.
3. prepare/restore (context-checkpoint of slot state): 
   `src/llama-kv-cache.cpp:822-890` - snapshots/restores `cells` + heads only
   (`state_t.v_cells`, :827-861, restore :866-879); assumes reverting cell
   layout reverts every buffer, true only while no per-(slot,pass) store state
   (delta rows, page n_rows) exists outside the cell array.
4. K-shift / can_shift: `get_can_shift` `src/llama-kv-cache.cpp:1380-1388`,
   abort gate `:932`, shift vector per-cell `set_input_k_shift :2016-2029`,
   applied by `build_graph_shift :2501+` looping ALL buffers (:2517). One cell
   shift value drives T buffers today - coherent only because each buffer row
   is an independent quantization of the same position. Under aliasing,
   re-rotating the anchor row WITHOUT re-rotating the delta sub-plane yields
   R(a)+d != R(a+d) [M] - the shift must apply to the reconstructed row or be
   refused for aliased pages (context-shift is already refused for the ship
   config via RS/RM seq_rm types, common/common.h:1092ff - mitigation, not fix).
5. Context checkpoints: `tools/server/server-context.cpp:2758
   create_checkpoint`, blob write `2977-2978` (`llama_state_seq_get_data_ext`)
   -> `src/llama-kv-cache.cpp:2736-2760 state_write_data` - schema is
   `n_layer = layers.size()` buffers x cell rows (:2740); an aliased cache's
   delta sub-planes have NO representation in the blob; restoring a pre-alias
   blob into an aliased cache (or vice versa) silently loses pass>0 coding.
   (Note: checkpoints are already force-disabled for qwen35_looped by WS40,
   `server-context.cpp:1471-1485` - but only for the recurrent side; the KV
   blob schema still matters when W2 re-enables or when ctx_tgt is checkpointed.)
6. Shared-prefix reuse (prompt cache): `server-context.cpp:345-365
   prompt_save` / `371-372 prompt_load`, and the truncate-and-continue path
   `:4329 slot.mem.seq_rm(slot.id, p0, -1)` - a cached prefix blob was written
   with the per-slot schema; reuse across an aliasing boundary (store enabled
   mid-life, flag flip) mixes two row-layouts for the same positions.
7. seq_cp (multi-stream / slot-share): `src/llama-kv-cache.cpp:514-573` -
   same-stream branch is metadata-only (`cells.seq_add` :548), cross-stream
   enqueues a whole-buffer copy (:573 comment; executed in `update`
   :919-927 `ggml_backend_tensor_copy(layer.k_stream[ssrc], ...)`). Both assume
   position->row identity spans all buffers; neither notifies the kvq store, so
   under aliasing a copy that includes aliased groups must carry pages (anchor
   + deltas), not cells.
8. MTP draft region purge (chain heads): `common/speculative.cpp:3173` and
   `:3359` `llama_memory_seq_rm(mem_dft, seq_id, pos0, -1)` then re-decode the
   whole prefix at the next head (`:3138-3176`, `:3455-3466` re-add loop) -
   repeated rm+rewrite of the same position rows is invisible to the store
   today (rows independent); under alias it re-writes anchors and must re-publish
   deltas in the same page or leave stale pass>0 rows behind [M - see 4. below:
   ctx_dft never carries trunk layers today, so the blast radius is the TARGET
   cache only].
9. MTP accept/reject row trims: `common/speculative.cpp:3507-3521 accept`
   (draft-mtp impl) trims only `pending_h`/`deferred.n_valid` - NO KV row moves;
   rejected target rows drop via the server-side truncation
   `server-context.cpp:4329` / `:4779`. Under alias: reject truncation is
   chunk-granular in the store (`release_from` `src/llama-kvq-store.cpp:1767`)
   while seq_rm is position-granular - a reject mid-chunk must not free the
   page holding still-live anchors; also a publish in flight over the rejected
   range must be joined/aborted (`set_n_coarse` join guard
   `src/llama-kvq-store.cpp:1059-1085`).
10. Pool eviction: `src/llama-kvq-pool.cpp:80 pick` / `:106 take`, store-side
    `acquire_pages` `src/llama-kvq-store.cpp:1703-1729`, `reserve` :1731-1765,
    `release_from` :1767. Eviction unit = whole page of C rows
    (rows section `pool.h:111 rows_ptr [G][rows][2*ROW]`). Anchor+delta are safe
    ONLY if they stay one page/one holder count; splitting delta planes to
    separate pages makes "delta whose anchor was evicted" reachable - the exact
    hazard class design doc 4.2 claims is structurally impossible under L1/L2.
11. publish_chunks row loop: `src/llama-kvq-store.cpp:1856-1866` - one ring
    tensor per store layer (`l.k_cache`), one copy pass. Under L1 this must
    gather (position, pass) from T ring mirrors into (page, row, sub-plane);
    the page-bytes contract `pool.row_b = 2*ROW` (:645) and the byte-layout
    pin `tests/test-kvq-store.cpp:66` both assume NO sub-planes - every
    off-path byte-identity check hangs on extending these additively.
12. poll single-range contract: `src/llama-kvq-store.cpp:1272-1337` -
    `ub_lo/ub_hi` is ONE position range per ubatch, no pass dim; the looped
    ubatch writes T rows per position today into T slot buffers - under L1 the
    range bookkeeping (and `sync_store/sync_ring` monotonic marks :1206-1217,
    pinned by `tests/test-kvq-store.cpp:316-340`) needs one n_host/n_coarse
    covering all sub-planes or it desyncs.
13. Graph-reuse epoch gate: `src/llama-graph.h:1065` (`kvq_store != other ||
    kvq_epoch != other.kvq_epoch` forces rebuild) - epoch bumps once per packed
    ubatch (`store.cpp:1334`); with per-pass writes the tail-window views bake
    ONE ubatch's rows; a pass-varying epoch model is needed or a reused graph
    reads pass 0's tail for pass 1 [M].
14. posmask input reuse: `src/llama-graph.cpp:164-177 can_reuse` - blind
    `static_cast` rebind of mctx, NO n_stream/cache-identity guard: the gh #92
    fix commit `fdc24a64c` is NOT an ancestor of plan/loopres
    (verified: `git merge-base --is-ancestor fdc24a64c plan/loopres` fails;
    it lives on looped-qwen35). The ring override `:3348-3349` enables the
    packed path while posmask inputs exist - the ws54-class reuse hole is open
    on this base.

---

## 3. Leaf-03 double-read cost model

Fetch loop (current, coarse path): `kvq-attn.cu:139-175` - per tile of
`KVQ_T=64` rows (kvq-attn-launch.cuh:19), 4-byte `kvq_cp4` copies of
`nwk` K-words + `nwv_row = nwv+1` V-words per row (:138, :149, :166), staged
word-major into `ld_st = (nrk + nrv)*KVQ_LDR` uint32 (:128), two staging
buffers (`KVQ_NBUF=2`, launch.cuh:24). Word widths at D=256 (from
`src/llama-kvq-store.cpp:462-464`, bits gate 1..4 at :446):

| plane        | bits | words/row | bytes/row |
|--------------|------|-----------|-----------|
| anchor K     | 2b   | 16        | 64        |
| anchor V+gain| 1b   | 8+1       | 36        |
| anchor row   |      | 25        | 100       |
| delta K      | 1b   | 8         | 32        |
| delta V+gain | 2b   | 16+1      | 68        |
| delta row    |      | 25        | 100       |

Pass p>0 fetch cost: anchor row + delta row = 2x today's per-row code traffic
for that pass (100 B -> 200 B/row/plane-pair at the R3 mix). NOTE [H]: design
doc 4.3's "+1 code-word fetch per row" understates the R3/G-mix arithmetic -
the honest figure is +nwk+nwv_row = +25 words (100 B) per row per later pass
(the "+1 word" is exact only for the V-gain word of a hypothetical 1b delta
reusing the anchor's K codes). Staging smem scales with
`KVQ_NBUF*ld_st*4 B` (~launch.cuh:988): doubling words/row either halves
resident rows per block or doubles the async-copy count per tile - gate leaf 03
with a fetch-bound op cell before any e2e t/s claim [M].

Read-floor evidence where this binds:
- #89 (gh89-forensics.md): "kvq_coarse_simt: 512 launches / 32 tokens =
  16/token (16 full-attn layers), mean 8.24 ms ... 16 x 8.24 = 132 ms
  kernel-only = 7.6 t/s floor"; final verdict "8.2 ms x 16 + 45 ms
  serialization ~= 160 ms/token = 6.2 t/s = 0.30x" (tier2 6.24 t/s vs q8
  20.5, 122880 coarse rows, H2 CONFIRMED: "it is the host-tier residency
  making every packed attention scan n_coarse=122880 rows"). Plus
  "Join fallback serializes ~45 ms/token when pf_placed=0 (store.cpp:1601-1610)".
- #80 (gh80-3060-e2e.md): first native-MMA e2e - "tier-2 = 0.37x q8 baseline
  (10.97 vs 29.32 t/s tg median)" @33K, tier-1 0.923x, prefetch FIRING
  (pf_placed=11520) yet "The packed tier-2 scheme does NOT recover on
  native-MMA hardware ... whatever the kernel path, the coarse-scan resident
  cost dominates at these shapes" (gh9-xref.md repeats 0.374x/0.92x).
- Cross-ref gh89 cell 3: op-bench ATTN@122880 rows = 9.235 ms/launch on the
  real shape.

Reading for leaf 03 [M]: the coarse scan already IS the decode floor at ship
depth on both measured GPUs; the double-read lands its extra 100 B/row exactly
on the path #89 proves binds (coarse scan of resident rows), so criterion 4 of
master.md (t/s A/B must not break the #9 envelope) fails by construction
unless the deltas ride a tier whose scan is not the floor (e.g. alias the
COARSE codes only, keep the precise tail full-row, and gate on a
fetch-bound op cell). The capacity case (116 GB ceiling, doc sec 1) stands
regardless.

## 3b. MTP draft-row verification (master.md gates this question)

Verified [H], two independent layers of insulation TODAY:
1. Eligibility: `src/llama-graph.cpp:111-114` refuses the packed store for
   `loop_passes != 1`, and `src/models/qwen35-looped.cpp:468-472` refuses
   kvq for passes != 1. So on any T=3 run, draft or target, no packed page
   exists yet - draft rows cannot "land in a delta page" until W2/W3 lift it.
2. Cache scoping: the MTP draft graph on the looped model delegates to the
   STOCK builder (`src/models/qwen35-looped.cpp:408-410`); the draft context's
   cache filters to the nextn slot only
   (`src/llama-model.cpp:3299-3306`, `filter = il >= hparams.n_layer()` for
   `ctx_type == LLAMA_CONTEXT_TYPE_MTP`), and the draft runs in `ctx_dft`
   (`common/speculative.cpp:2653` - separate ctx unless gemma4-style
   `is_mem_shared`, which qwen35 MTP is not).

Answer to "does the draft write pass 0 only?": NO - the question is malformed
for today's wiring (the draft writes ZERO looped-trunk rows; it writes nextn
head KV into ctx_dft). What touches trunk alias rows is the TARGET verify
batch (draft tokens are fed to ctx_tgt normally), which writes ALL T passes
per token, then reject truncation (`server-context.cpp:4329`, `:4779`) drops
those positions. Residual hazard for W3: re-verify of a rewritten position
range must atomically rewrite anchor+deltas of a page while a publish may be
in flight over it (`pub_state` join branch `src/llama-kvq-store.cpp:1830-1835`,
`set_n_coarse` :1059-1085) - make this a named unit cell (draft-verify reject
cycle at T=3, aliased, vs dense).

---

## 4. W2/W3 leaf-brief risk register (top 5, ranked)

R1 (HIGH). Gate-lift blast radius. Lifting the T!=1 refusal
    (llama-graph.cpp:111, qwen35-looped.cpp:470) is the ONE edit every other
    hazard passes through; if --kvq-loopres defaults off but the predicate
    flips eagerly, every looped run silently loses the gh #78 protection.
    Mitigation: new flag/env gates ONLY the passes!=1 branch
    (kill-switch doctrine docs/looped-deployment.md 7.2: getenv-PRESENCE, so
    `LLAMA_KVQ_LOOPRES=0` still kills, same trap as llama-graph.cpp:87-90);
    off-path byte-identity cell per master.md 42-43; activation proof per
    vacuity rule (master.md 44-45).
R2 (HIGH). Publish-vs-reject race on aliased pages (3b residual hazard +
    risk 9/10 above). MTP verify rewrites position ranges that
    publish_chunks (src/llama-kvq-store.cpp:1825-1866) may be mid-fit on; the
    ring-cell modulo wrap `cell = (p0 + r) % n_cell` (:1859) plus a shrinking
    seq makes the copy read post-rm cells [M]. Mitigation: W2 unit cells =
    draft-verify-reject cycle at T=3 aliased vs dense; join_publish before any
    n_coarse/seq trim (pattern already at :1061).
R3 (MED-HIGH). K-shift under alias (risk 4). RoPE re-rotation is linear on the
    reconstructed row, not on independently-coded planes; a shift applied to
    anchors only corrupts pass>0 reads [M]. Mitigation: refuse
    can_shift (llama-kv-cache.cpp:1380) or dense-fallback when
    --kvq-loopres && rope-replay configs coexist; document as unsupported in
    7.2 ship table.
R4 (MED). posmask reuse hole on this base (risk 14): the ring override
    (llama-graph.cpp:3348) enables packed graphs that carry posmask inputs
    whose can_reuse (llama-graph.cpp:164-177) lacks the #92 stream/identity
    guard - fdc24a64c is not an ancestor of plan/loopres. Mitigation:
    cherry-pick fdc24a64c (and check ws53 2afb5102a / cb4cf5ead lineage) into
    the W2 branch before any L1 graph-reuse cells; else add the n_stream
    check inline.
R5 (MED). Page-schema coupling (risks 5/6/10/11): test-kvq-store.cpp:66 pins
    bytes(page) = layers*(G*C*(row_b+kc_row+vc_row) + 2G*tab_slot); state
    blobs (llama-kv-cache.cpp:2736-2760) and prompt-cache reuse
    (server-context.cpp:345-372) encode "per-buffer rows" with no sub-plane
    concept. Mitigation: delta sections strictly APPENDED behind a
    loopres-page version tag; state_write_data emits an alias-schema section
    only when the store is enabled; refuse cross-schema restore (log + dense
    fallback, never silent row loss).

---

## 5. W4 parity test hook (engine rows == sim rows)

Fixtures (all verified present on disk this session):
- `/private/tmp/sealkv128k/cap128k.bin` (13,690,208,476 B) - the frozen 128K
  pass-1 capture, written by `scripts/kvq-fair128k.sh` (EXISTS on plan/sealkv
  only; `git show plan/sealkv:scripts/kvq-fair128k.sh`, usage at head:
  `--sim ... --savecap $CAP`, replay `--sim --loadcap $CAP --pass1 $P1`).
  The --savecap/--loadcap/--resid-tab harness flags are NOT on the loopres tip
  (grep of tests/test-kvq-fidelity.cpp @ HEAD finds none; the tip file is
  968 lines behind `git diff --stat HEAD plan/sealkv --
  tests/test-kvq-fidelity.cpp`). W4 must first land the sealkv fidelity
  harness onto plan/loopres (doc-only precedent exists: loopres @ 9d5552f07).
- F1 dumps: `F1_base_v1.ndjson` + `F1_base_v1.ndjson.pass1` (engine-vs-sim
  reference pair already proven differing, `gates.txt`:
  "differing-dump proof: pass-2 dump differs from pass-1 - rewrite reaches
  attention"; activation "12582912/12582912 coded rows differ"); F2 pair for
  the shaping tier.

Recommended hook shape [H on interfaces, M on glue]:
1. Row-byte parity (criterion 2, CPU oracle, Mac, no GPU): extend
   tests/test-kvq-store.cpp on the T-series pattern (:30 CHECK macro, :598
   publish-bit-identity cell) with: encode via the ENGINE store path
   (publish_chunks + fit, sub-planes on), reconstruct pass-p rows via
   dequant(anchor)+dequant(delta_p) using the store's own oracle word-fill
   (src/llama-kvq-store.h:385-391), assert BYTE-EQUAL against the sim's
   anchor_hat+delta_hat rows read from cap128k.bin at the same (chunk, tables,
   bits). The sim side of the pair runs from the merged fidelity harness
   (`--sim --loadcap /private/tmp/sealkv128k/cap128k.bin --resid-tab 1`
   semantics = anchor-BASIS reuse, the shipped option). Vacuity: the cell
   must fail loudly on a differing-dump control (perturb one delta word),
   per pitfall-44.
2. Logit-parity (criterion 3, engine path): reuse the existing
   `--compare` interface verbatim - `test-kvq-fidelity --compare <a.ndjson>
   <b.ndjson> [--max-kld V] [--min-top1 V]` (tests/test-kvq-fidelity.cpp:37,
   :236 run_compare streaming both dumps, :981-997 arg parse; header check
   n_vocab + positions, per-position KLD/top-1/flips). W4 emits
   `L1_engine.ndjson` (--dump against the aliased store, T=3) and gates it vs
   `F1_base_v1.ndjson.pass1` (exact reference) at the pre-registered bars
   (>= 0.9762-class top-1, flips under 3124, master.md:12-13, gates.txt F2
   row). The dump-key fix needed: the sim's capture slot map
   (`g_layer_slot`, tip :402/:780) records T slots per looped layer - alias
   mode must emit (slot, pass) as the dump key so engine rows and sim rows
   line up per position [M].
3. Fix the sim's per-slot accounting claim (doc sec 1: "later passes still
   live in separate physical slot groups ... capture slots 6-9 / 10-13 /
   14-17") in the same pass: the b/v capacity line must charge delta rows to
   the anchor page, else criterion 3's bits number lies.

---

## Appendix: line index used above (all plan/loopres tree)

- qwen35-looped.cpp: 18-23 n_slots, 156-162 expand, 163-185 hparams, 390-397
  weight alias, 408-410 MTP delegate, 468-472 loop_passes plumb/refuse,
  477 m_loop_n_phys, 549/555/572/591 run_layer slot args, 739+ core pass fn.
- llama-graph.cpp: 77-131 eligibility (111 T-gate, 87-90 KVQ_DISABLE),
  164-177 posmask can_reuse, 3348-3362 packed branch gate, 3370
  build_decode_graph call, 3728-3733 cpy_k, 3733 cpy_v.
- llama-kv-cache.cpp: 105 n_layer=n_layer_all, 174-258 per-slot buffers,
  261-281 reuse cb, 427 clear, 442-500 seq_rm, 514-573 seq_cp, 610/639/691
  seq_keep/seq_add/seq_div, 822-890 prepare, 891-965 update (919-927 stream
  copy, 932 shift abort), 975 find_slot, 1174 apply_ubatch (+1257 purge
  seq_rm), 1279 kpos_refresh, 1380 get_can_shift, 1434/1440
  get_k/v_storage, 1495-1537 move_bufs, 1540-1558 ring_add, 1628-1672 cpy_k,
  1675-1728 cpy_v, 1967-2029 set_input idxs/k_shift, 2235 set_input_kq_mask,
  2422/2501+ rope shift graphs, 2736-2760 state_write_data, 2837+ / 3025+
  state_read, 3195+ state_clear, 3352-3416 context cpy_k/get_k.
- llama-kvq-store.cpp: 436 ROW, 446 bits gate, 462-470 nwk/nwv, 475-481 layer
  ctor, 598 kc tensor, 762-766 layer_ids, 837+ enable, 1021-1044
  reset_resident, 1046-1085 set_n_host/coarse, 1116-1126 write_mirror,
  1166-1217 read_ring/sync, 1272-1337 poll, 1520+ upload, 1572+ copy cb
  (1601-1610 join fallback, 1663 pending assert), 1703-1790 acquire/reserve/
  release_from, 1825-1948 publish, 1990+ build_decode_graph.
- kvq-attn: launch.cuh 19 KVQ_T, 23 KVQ_LDR, 24 KVQ_NBUF, 25 KVQ_PROWS,
  37-79 kvq_args (52 kc strides, 57 pt), 1199-1203 kc/vc binding,
  988 smem size; attn.cu 98 coarse, 128 ld_st, 139-175 stage loop
  (149/166 cp4), 147/164 pt addressing, 313-331 unpack, 392-393 vgain,
  493 precise, 596/600 ridx/tail rows.
- speculative.cpp: 3173/3359 draft seq_rm, 2653 is_mem_shared, 2457 impl,
  3455-3466 chain re-add, 3507-3521 accept, 4763-4794 accept dispatch.
- server-context.cpp: 345-372 prompt cache, 1471-1485 ws40 checkpoints off,
  2758+ create_checkpoint, 2977-2978 draft state grab, 3908 ckpt seq_rm,
  4329 truncation, 4779 rm, 5028 common_speculative_accept.
- kvq-pool.cpp/h: 80 pick, 106 take, 111 rows_ptr; test-kvq-store.cpp: 30,
  64-68, 316-340, 598; test-kvq-fidelity.cpp: 37, 236, 981-997.
- docs/looped-deployment.md 7.2 kill-switch table (502-531).
- Evidence: /Users/caimlas/kvq-audit/gh80-3060-e2e.md, gh89-forensics.md,
  gh9-xref.md, /private/tmp/sealkv128k/{gates.txt,launch.sh,STATUS128K}.
