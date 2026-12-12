# #74 Phase 3 design: recurrent-state retention for same-seq re-send prefix reuse (qwen35_looped)

Status: DESIGN ONLY. No engine code changes in this doc.
Repo: /Users/caimlas/git/prismml-looped-llama.cpp, branch looped-qwen35.
Issue: bhodgens/prismml-looped-llama.cpp#74 (phases 0-2 done, phase 3 = this design, phase 4 = impl).

Inputs (read before writing; all cited below):
- plans/shared-prefix status-quo data: /Users/caimlas/sharedprefix-phase0.md (socrates V100 runs
  sharedprefix-1211b / 1211c, build 0a47e7318, looped-omega0-vendorhead.gguf, T=2, draft-mtp).
- #90 disproval + handoff: /Users/caimlas/sharedprefix-gh90-fix.md (branch fix/shared-prefix-reprime
  @ 0d37df5e8, verify package @ f36d1be2b).
- ws40 contamination fix: 509a71773 (rs memset, checkpoint-disable), restore scrub 6451b8ce2,
  host-io scrub flush 5f9bcb3df.
- Charter axes (README.md, 421219ea8): fastest Bonsai 2.5, max KV capacity, no unacceptable
  quality loss. Every alternative below is scored on all three.

## 0. The problem, in numbers

Phase 0 measured that prefix reuse is INERT on qwen35_looped: a repeated 16K-prefix request
pays the full ~28.4 s prefill EVERY time (C2 re-send: prompt_n=16069, cache_n=0, log line
"forcing full prompt re-processing due to lack of cache data"). The C4 session-file workaround
saves 2.1 GiB in 7.3 s and restores in 1.87 s with byte-identical output, but the post-restore
call STILL re-prefills 27.5 s (same gate, cross-request tail). Net: three mechanisms, zero savings.

The #90 experiment (gate bypass, LLAMA_HYBRID_REUSE_BYPASS=1) proved statically and by design of
the V100 cell that the naive fix is unsound:
- Skipping the gate reaches server-context.cpp:4331 `slot.mem.seq_rm(slot.id, pos_next(n_past), -1)`
  = a PARTIAL recurrent removal = state rewind to the cut. llama-memory-recurrent.cpp:300-326
  accepts it only when `cell.pos - (p0-1) <= n_rs_seq`; the C2 cut is ~33 tokens behind the tail
  (NGEN 32 + the [TAG_PROMPT_LOGITS] logits-drop) and ship n_rs_seq = 2 (MTP n_max,
  common/common.h:427 need_n_rs_seq). 33 > 2 -> GGML_ABORT via common_memory::seq_rm
  (common/common.cpp:1691).
- Even inside the ring, the rewound state is STALE (section 1).

So the fix is not a gate edit. It is RETENTION: keep a valid rs state at prefix boundaries so the
C2 cut lands on a real snapshot instead of a rewind. That is #74 phase 3, and this doc is its design.

## 1. (a) Why snapshot slot 0 is stale, and the fix pattern

### 1.1 Staleness mechanism

The rs snapshot planes are per-ubatch, most-recent-first, NOT per-position history:
- kernel: snapshot slot mapping "slot 0 = most recent state, slot s = s tokens back [within the
  current ubatch]; when n_tokens < K only slots 0..n_tokens-1 are written; older slots are
  caller-owned" - ggml/src/ggml-cuda/gated_delta_net.cu:238-242.
- graph: build_rs_write_rows writes n_write = min(n_seq_tokens, K) rows - src/llama-graph.cpp:4768-4783.
- split contract: TAG_RECURRENT_ROLLBACK_SPLITS keeps the trailing 1+n_rs_seq tokens in one ubatch
  (src/llama-memory-recurrent.cpp:589-592; common/common.cpp:1769-1778).

Spec accept/reject is sound because the whole draft window is ONE ubatch. Server decode is not:
after the prefill, each autoregressive step is a single-token ubatch that writes ONLY slot 0.
During the C2 pattern (prompt 16069 + 32 decode steps), planes 1..K stay frozen at their
prefill-time values. A "rewind to p0-k" therefore reads a state from the final prefill ubatch,
not the state at position p0-k. Two independent failure modes:
1. depth 33 > ring 2 -> the partial seq_rm aborts (section 0);
2. enlarging the ring blindly -> no abort, but the state at the cut position is the WRONG state
   (prefill-frozen planes) -> byte-identity vs cold silently diverges (worse than a crash).

Slot 0 is "most recent" only: at re-send cut time it sits at the tail (post-generation), not at
the cut (~33 tokens behind), and the slots that nominally reach behind the tail belong to the
last multi-token ubatch, not to the last 33 single-token steps.

### 1.2 Fix pattern: per-boundary rs snapshot ring

Keep dedicated, refcounted rs records at BOUNDARY positions - snapshots that are never shifted by
subsequent per-ubatch writes. Ring size rule:

    n_rs_boundary >= ceil(D_max / G)

where G = boundary spacing (a new boundary is taken every >= G cached tokens, plus always at the
two capture points of section 2.1) and D_max = max cut depth behind the newest boundary we
support. A cut at position p0 restores the newest boundary B with B < p0 <= B + G_effective and
re-evaluates the (few, <= G) tokens (B, p0) from the restored row; cuts older than the whole ring
fall through to do_reset (today's behavior). For the pure C2 re-send (byte-identical prompt) the
request-end / first-generated-token boundary lands exactly under the cut, so the reprocess tail
is the 1-token logits step only.

This is a DIFFERENT quantity from n_rs_seq (the per-ubatch rollback ring sized by MTP n_max);
n_rs_seq stays untouched. The boundary ring lives host-side, reusing the existing
state_write/state_read row machinery (section 2.2), so it costs VRAM = 0.

### 1.3 Memory cost, computed from ship-model hparams

Ship model: looped-omega0-vendorhead.gguf, arch qwen35_looped, n_layer=64, hidden 5120,
full_attention_interval=4 (src/models/qwen35.cpp:17-25 marks is_recr = every layer except every
4th). Note a correction to the dispatch brief's "16 GDN layers": per docs/looped-deployment.md
section 7.1 the split is 16 FULL-ATTENTION layers and 48 Gated DeltaNet layers; the GDN count
drives rs cost. Head dims (docs/looped-qwen35-spec.md:270-282, conversion/qwen.py:387-391):
key_dim 2048 = 16 k-heads x 128, val_dim 6144 = 48 v-heads x 128 ->
ssm_d_state=128, ssm_n_group=16, ssm_dt_rank(num_v_heads)=48, ssm_d_inner=6144, ssm_d_conv=4.

Per recurrent layer, one row (llama-hparams.cpp:208-260 formulas; rs rows are f32):
- S: n_embd_s = ssm_d_state x ssm_d_inner = 128 x 6144 = 786432 floats = 3.000 MiB
- R: n_embd_r = (ssm_d_conv-1) x (ssm_d_inner + 2 x ssm_n_group x ssm_d_state)
           = 3 x (6144 + 4096) = 30720 floats = 0.117 MiB
- PLE p_l: 0 on this arch (hparams.ple_n_heads = 0; llama-hparams.cpp:268).
- per row total: 3.117 MiB. The "x heads" factor is inside d_inner (48 v-heads folded);
  one rs row serves all passes within a ubatch (qwen35-looped.cpp:731-733 per-pass aliasing).

Layer count on the expanded slot space (docs/looped-deployment.md 0.1: 113 cache slots = 112 +
MTP; loop expansion src/models/qwen35-looped.cpp:175-219 replicates core span [24,40) which holds
12 GDN + 4 attn layers per extra pass):
- full expansion basis (T_max=4): 48 + 3 x 12 = 84 recurrent rows
- runtime T=2 (ship): the aliased pass-0 + pass-1 rows = 48 + 12 = 60 live rows
- MTP slot is attention-only (is_recr=0, qwen35-looped.cpp:212-219): no rs rows.

One boundary record (whole-model copy of the live rs rows, f32, host RAM):

| basis                  | rows | S+R bytes      |
|------------------------|------|----------------|
| runtime T=2 (60 rows)  |   60 | 187.0 MiB      |
| expanded bound (84)    |   84 | 261.8 MiB      |
| C4 blob cross-check    |    - | ~266 MiB (see below) |

Cross-check against measured data: the C4 /slots save was 2,253,762,896 B = 2149.4 MiB for
16069+32 tokens; attn rows = 0.113 MiB/token (gh26 D3) x ~16101 = ~1820 MiB, draft state =
63.251 MiB -> residual rs+meta = ~266 MiB. Matches the 252-262 MiB formula output. Good.

Ring budget (host RAM, per slot):

| ring n_rs_boundary | host/slot | vs the 1.86 GiB/slot attn saving it unlocks |
|--------------------|-----------|---------------------------------------------|
| 2 (C2-only)        | 0.37-0.51 GiB | 20-27 pct, and it is HOST bytes, not VRAM |
| 4                  | 0.73-1.02 GiB | 39-55 pct |
| 8                  | 1.46-2.04 GiB | ~78-110 pct (host side; VRAM delta = 0)   |

Comparison vs the attn saving: the prize per reused 16K request is 1.86 GiB of NOT re-writting
+ ~28 s of V100 time; the boundary ring costs up to ~2 GiB of cheap host RAM per slot and zero
VRAM. V100 host RAM is not the binding constraint (weights 6.0 GiB + 17 GiB self at p1 leaves
headroom); the p8x16k boot fail (34499 vs 32208 MiB VRAM) is a VRAM event - the ring design does
not deepen it. If a device-resident tier is ever wanted (faster restore), 8 x 262 MiB = 2.0 GiB
VRAM/slot is NOT affordable at p8 - keep the ring host-side.

## 2. (b) Integration: boundary record, capture, gate case

### 2.1 Data structure

Per slot, a small refcounted ring `rs_boundaries` of records:

    (seq, pos B, rs row snapshot (host blob, all is_recr rows incl per-pass slots),
     attn pos watermark (llama_memory seq_pos_max(attn-plane) at capture), refcount)

Keyed (seq, pos). Refcount semantics: an in-flight task that is restoring a record pins it
(eviction skips pinned records); seq free / rm_all drops the seq's records (section 3).

Capture points (both are sanitized points, section 3):
1. FIRST GENERATED TOKEN (post-prefill, after the step that emits token 1): the state at
   pos = prompt_end, the exact landing point for a pure C2 re-send cut.
2. REQUEST END (post_decode, generation finished, before the slot goes idle): covers the
   "re-send a slightly older conversation state" cuts and the agent-fork shape.
Plus (optional knob, default off): every G cached tokens during long prefills, for mid-prompt
cut reuse. G and ring size come from the env kill-switch value (section 6).

### 2.2 Reuse of existing machinery (no new subsystem)

The record payload is exactly what `llama_memory_recurrent::state_write` already emits for one
seq: the logical row (cell.src-selected, rs_idx applied) + pending rpl count
(src/llama-memory-recurrent.cpp:919-1060) - the #90 handoff named this "the minimal unit:
checkpointed (attn KV, rs row, pos) tuples". We take only the rs-row part; the attn plane needs
no tuple (section 4). Transport reuses llama_state_seq_get_data_ext /
llama_state_seq_set_data_ext (host blobs, same path the RAM prompt-cache blob already uses per
phase-0 mechanism note 3). Restore rides state_read_data, whose WS40 scrub is on by construction
(section 3).

### 2.3 Gate integration (server-context.cpp)

Today, in the reuse block after the checkpoint-vector search (the vector is empty on this arch -
n_ctx_checkpoints forced 0 at boot, server-context.cpp:1471-1485), `do_reset` becomes true and the
`if (do_reset)` arm at ~4267 zeroes n_past and logs "forcing full prompt re-processing...".

New case, inserted after the checkpoint search and before do_reset is honored, hybrid/rs-arch
gated + env gated:

    if (do_reset && rs_boundary_enabled && slot has boundary record for seq with
        record.pos < pos_next(n_past)   // cut strictly after the snapshot position
        && cut seq == slot.id           // same-seq only, section 5
        && attn watermark >= record.pos // attn rows still resident at the boundary
        && n_past - (record.pos + 1) <= ring coverage) {
        restore record -> mem_recr row + position (state_read path, scrubbed);
        n_past = record.pos + 1 + already-cached run beyond it (0 for pure C2);
        keep the existing keep_first(n_past) / seq_rm(p0, end) flow - after the restore the
        cut equals a fresh tail, so seq_rm at 4331 sees p0 > cell.pos = NO-OP on the rs plane,
        never the partial-rewind abort.
    }

The 4331 line itself is NOT edited: the restore makes the removal a tail-append (no rewind needed,
the same condition phase-0 finding 4 already proved works for C6 append). The max() gate at
src/llama-memory-hybrid.cpp:172-174 stays semantically intact - we satisfy it instead of bypassing
it (post-restore recr seq_pos_min/pos_max bracket the boundary exactly, so max(attn, recr) <
pos_min_thold holds).

Draft interaction: the boundary record captures tgt rs rows only. The draft ctx (ctx_dft, MTP,
attention-only + its own n_rs_seq rows) keeps today's behavior: after a boundary restore the
server falls back to a cold draft (empty spec state) for the resumed request. The #74 trap "ctx_dft
rows are NOT prefix-pure" (kvcond class check, #30) is why the draft is deliberately not carried.
Record and note the TTFT cost (MTP warm-up) in phase 4 acceptance telemetry.

## 3. (c) Contamination safety (ws40 contract)

The ws40 lesson (server-context.cpp:1471-1485 comment; 509a71773): planes carry NaN forward; a
PARTIAL_ONLY checkpoint blob from a walled generation re-seeded the next request's pos-0 state.
Rules for this design:

1. Capture only at sanitized points. Both capture points (first generated token, request end) sit
   after the state_sanitize_nonfinite flush of the previous host-io restore
   (src/llama-memory-recurrent.cpp:1320, :1392/:1406/:1438; ctx-level flush 5f9bcb3df,
   src/llama-context.cpp:3706) and after the GDN kernel's gdn_guard_state write guard
   (gated_delta_net.cu WS45 guard). A record is therefore never captured from a row containing
   non-finite lanes; if a request walled mid-generation, the request-end capture point is SKIPPED
   for it (no record from an unhealthy tail) and the first-generated-token record of that request
   stays valid only if the row scrub-checks clean at capture (cheap nonfinite scan over the
   already-materialized host copy).
2. Restore through the existing scrub, unmodified. The restore is a state_read_data path
   (6451b8ce2 + WS40 memset of un-restored planes; the read-side zeroing of planes 1..n_rs_seq
   after restore, llama-memory-recurrent.cpp ~1050-1070, stays). Records travel as full logical
   rows, never plane-slices.
3. rm_all memset (llama-memory-recurrent.cpp seq_rm, WS40 block ~233-286) keeps row DATA zeroing
   on slot free; boundary records are dropped with the seq so a slot re-key cannot find a dead
   seq's record.
4. The 8-request interleave probe (gh90-cells.py IL section, ws40-class) is a hard gate (section 6).

## 4. (d) Attn plane: no extra retention needed for T >= 2

Per #90 finding 4: looped per-pass attn slots are ALIASED at load (src/models/qwen35-looped.cpp:
185-219), one rs row serves all passes within a ubatch (:731-733), and attn seq_add/seq_rm are
per-seq and position-stable. The attn plane already keeps its [0, tail) rows in VRAM across the
C2 cut (it is the RECURRENT plane that pins seq_pos_min to the tail via the max()). So the
boundary record carries the attn pos WATERMARK only (an integer, for the residency check in 2.3),
not attn bytes. No per-pass plane fan-out in the record format. (Trap noted from #74: the
"~24 attn slots + fixed GDN state per pass" phrasing counts attn slots; the rs side is exactly the
fixed rows of section 1.3.) The forensics trap ("/slots dumps are blind to the planes dedup would
touch", state_write early-return on shared cells) does not apply: we snapshot via the same
per-seq state_write that the C4 file path proved byte-identical in 1211c.

## 5. (e) Why this is NOT a re-enable of generic context checkpoints

The generic upstream ctxcp path (PR #15293 lineage; slot.prompt.checkpoints,
save_tgt/save_dft with LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, min-spacing ring, n_ctx_checkpoints=32
default) stays DISABLED for qwen35_looped: server-context.cpp:1471-1485 is not touched, and the
checkpoint restore arm (~4240-4265) is not reachable on this arch. The boundary ring is a
different, strictly narrower mechanism:

- Same-seq only: records are keyed (seq, pos) and the gate case matches slot.id == record.seq.
  There is no cross-seq/cross-request carrier - the ws40 PARTIAL_ONLY class (checkpoint restored
  into a FRESH request whose pos-0 gets re-seeded from a foreign tail's stale rollback planes)
  cannot be constructed, because a record can only ever be restored into the sequence that
  captured it, while it is still live.
- Full-record restore: a record is the complete logical rs row set + pos. The PARTIAL_ONLY flag
  semantics (partial range into a live seq) are never used on this path; no partial plane merges
  can desync r vs s rows.
- No draft coupling: the generic path pairs tgt+dft+spec blobs; the boundary record is tgt-rs-only
  (section 2.3), so the #30 draft-vs-target row-confusion vector is out of scope by construction.
- When the seq dies (rm_all, context shift, slot free), records die with it. Generic checkpoints
  survive slot-file reloads; boundary records never serialize to disk in phase 3 (a later, optional
  export can reuse the C4 file format, which is already byte-identity-verified).

Record in the #32 ledger (per #74's attribution rule): this is a fork delta, not an upstream
checkpoint re-enable; the ws40 disable line and its comment stay in place.

## 6. (f) Kill-switch, gates, acceptance

Kill-switch: env `LLAMA_LOOPED_RS_BOUNDARY`, DEFAULT OFF (0 = feature absent, zero behavior
change, byte-identity by non-execution). Value 1 = on with defaults (ring 8, capture points 1+2,
mid-prompt capture off); value N>1 = ring size N. Boot log line (activation proof, mirrors the
`looped graph passes = N` grep convention of docs/looped-deployment.md 0.2):
`rs-boundary retention: on (ring=N, G=..., ship config T=2, records host f32)`.

Unit gates (no GPU):
- tests/test-looped-config.cpp: extend the way fix/shared-prefix-reprime did (that branch's
  commit 0d37df5e8 added test_recr_rollback_fits with 8 CHECK_* macros; the file stays standalone-
  runnable, historically unwired from ctest - keep that status, do not "fix" the wiring here).
  New checks >= 8: ring insert/select (newest B < cut wins), coverage bound (cut older than ring
  -> no match), eviction order, refcount pin vs evict, key collision at same (seq, pos) updates
  in place, env-off => size 0, watermark residency reject.
- common/common.h: pure helper (boundary select + rollback-fit predicate, sibling of
  common_recr_rollback_fits) so the test does not need a context.

Empirical gates (socrates V100, ship flags incl --spec-type draft-mtp, temp 0 seed 42):
- scripts/gh90-verify.sh + scripts/gh90-cells.py as they exist on branch fix/shared-prefix-reprime
  @ f36d1be2b (currently unmerged; the phase-4 leaf rebases them onto looped-qwen35).
- NEW C7 boundary arm (the #90 package lacked it): boot with LLAMA_LOOPED_RS_BOUNDARY=1, run
  IL interleave -> C2 re-send x3 -> C6 append. C7 asserts: r2/r3 log shows
  `restored rs boundary (pos=..., size=...MiB)` instead of the forcing-full-reprocessing line;
  cache_n = boundary pos (not 0); TTFT ratio cold/warm; byte-identity rows vs cold ref; IL
  contamination row.
- Regression set: T=1 identity gate green (the 64/64 token-identity harness from
  docs/looped-deployment.md 0.3-era runs) with the env ON - env-off must be byte-identical to
  today's ship build (P4-style parity cell).

Acceptance bar (phase 3 -> phase 4 exit):
- C2 TTFT >= 5x drop (28.4 s -> <= 5.7 s; expected ~0.5-2 s since only the 1-token logits step
  and a cold draft warm-up remain).
- C2 r2/r3 output byte-identical vs cold reference (the strong bar; the restore path is the one
  C4 already proved byte-identical).
- IL interleave contamination: PASS (8-request ws40-class probe).
- T=1 identity: green, env on and env off.
- Charter check: quality axis = byte-identity by construction (exact rows, no approximation);
  if a cell ever fails byte-identity, that is a bug, not a trade - the feature ships off.

## 7. Alternatives, scored on charter axes (fast / KV capacity / quality)

### A. Boundary-ring retention (this design) - RECOMMENDED

Reuse the rs state_write/read host-blob path; gate gains a same-seq full-record restore case.
- Files touched: tools/server/server-context.cpp (gate case ~4240-4272 + capture hooks in
  post_decode/first-token + record container on server_slot), src/llama-memory-recurrent.{h,cpp}
  (record capture/select API over existing state_write_data/state_read_data), common/common.h +
  common/arg.cpp (env parse, helper), tests/test-looped-config.cpp, scripts/gh90-cells.py +
  gh90-verify.sh (C7 arm).
- LOC estimate: 450-700 (plus ~120 test/script).
- Memory: host 187-262 MiB per boundary record; ring 8 -> ~1.5-2.0 GiB host per slot; VRAM +0.
- Risk: LOW-MED. New capture timing + record lifetime; restore machinery is existing and
  C4-proven; kill-switch default-off; failure mode is "gate falls through to do_reset" (= today).
- Axes: fast + (+28 s -> ~1 s per re-send, prefill elimination), KV ~ (no VRAM change; host +,
  no dedup), quality = (byte-identical by construction). Ships phase-3 intent; the #74 capacity
  prize (1.86 GiB/slot VRAM) is still phase-2/3-of-the-issue territory (see B).

### B. Refcounted shared attn cells + rs snapshot (full dedup)

The #74 phase-3 "refcounted shared cells" ruling: cross-seq attn rows shared by refcount, plus
the A-side rs retention so the hybrid max() gate can pass at all (B without A does NOT fix C2 -
pos_min stays at the recr tail).
- Files touched: all of A, plus src/llama-kv-cache.cpp find_slot (:975, the cell-pool chooser),
  seq_rm/seq_cp lifetime (the TAG_KV_CACHE_SHARE_CELLS TODO cluster :316/:443/:514-518/:611/:640/
  :692/:733/:746/:892), llama-kv-cache.h cell-ext lifetime (:23-33 stored exts survive restore;
  has_cell_ext :324-325), plus the #6 rm_all trap handling (metadata clear does NOT zero row data)
  and the llama-kv-cache.cpp:514-518 silent seq_cp no-op on shared cells.
- LOC estimate: 1500-2500.
- Memory: host ring as A, VRAM -1.86 GiB per reused 16K slot (the real capacity prize; unblocks
  the p8x16k boot that failed 34499 vs 32208 MiB).
- Risk: HIGH. Cell-lifetime bugs are the #40/#6 contamination class exactly; touches the unified
  cache used by every arch; upstream divergence grows.
- Axes: fast +, KV ++ (only option that moves the capacity axis), quality -risk (dedup is
  lossless in theory, but shared-cell lifetime errors are silent).
- Verdict: the correct END-state for the capacity program, wrong VEHICLE for phase 3. Sequence it
  after A lands (A's record format and gate case survive into B unchanged; B adds the attn side).

### C. Session-file restore fast-path only

Fix the C4 gap (restore buys nothing because the post-restore request still full-pPs) without a
live boundary ring: at /slots load, trim the restored slot so the new request is an APPEND, or
persist a boundary record (prefill-end rs rows + pos) alongside the file and hand it to the same
gate case as A.
- Why C4 still re-prefilled (phase 0 mechanism note 3 + section 1): the restored blob's recr tail
  row sits at the END of the old request's generation (pos ~16101); the new request's cut
  (p0=16069) is 33 behind it; the hybrid max() gate (llama-memory-hybrid.cpp:172-174) puts
  pos_min at 16101 > pos_min_thold -> do_reset. Restore lands in the SAME gate. A pure file
  restore with no boundary record can only ever serve appends, never C2 cuts.
- Minimal change: the trim-at-load variant is ~150-250 LOC (server.cpp /slots handler + one gate
  condition); but for C2 it degenerates into A (boundary snapshot + gate case) with disk as the
  transport - strictly slower (1.87 s restore per hit, 2.1 GiB disk/session) and no in-slot
  freshness (a file saved before a slot keeps generating is a stale boundary).
- Files touched: tools/server/server.cpp (slots endpoints), server-context.cpp (gate case shared
  with A), maybe src/llama-context.cpp (state load flags).
- Memory: disk 2.1 GiB/session; host/VRAM +0.
- Risk: MED - cross-request-shaped restore is exactly the shape ws40 was burned by; safe only
  because the file path is same-slot and already scrubbed + byte-identity proven (1211c).
- Axes: fast + (28.4 s -> ~2 s on re-hit, worse than A), KV ~, quality = (proven byte-identity).
- Verdict: useful as C7's transport-validation arm and as the operator workaround today; cannot
  subsume A for the live-server case.

### D. Do-nothing

Append reuse already works today (phase 0 mechanism / #90 finding 4: C6-style continuation past
the tail passes the gate and reuses KV; C4 file restore is the manual cross-session workaround at
1.87 s + re-prefill penalty).
- Files touched: none. LOC: 0. Memory: 0. Risk: 0.
- Axes: fast - (the 28.4 s/16K re-prime tax persists on every re-send; owner scenario - forked
  agent trees, RAG docs, multi-session shared prefixes - keeps paying it), KV -, quality =.
- Verdict: rejected; #74 exists because this tax is the measured status quo, and #90 closed by
  redirecting here.

## 8. Recommendation + phase-4 implementation leaf outline

Recommended path: A (boundary-ring retention) as #74 phase 4, with C7 (A + disk transport) as one
verification arm inside it, and B sequenced as the follow-on capacity phase (only after A's gate
case + record lifetime are green under the ws40 interleave suite).

Phase-4 leaves (file:level diffs, no code here):
- L0 (prep, 0.5d): rebase scripts/gh90-verify.sh + scripts/gh90-cells.py from
  fix/shared-prefix-reprime @ f36d1be2b onto looped-qwen35; add C7 arm skeleton + env plumbing
  stubs. Diff: scripts/gh90-verify.sh (+arms), scripts/gh90-cells.py (+C7 fn).
- L1 (pure layer, 0.5d): common/common.h + common/arg.cpp - LLAMA_LOOPED_RS_BOUNDARY parse
  (default off, N=ring size), boundary-select helper (pure fn: newest B < cut within coverage).
  Diff: +~60 LOC, no behavior change when unset. Testable on mac.
- L2 (engine, 1-2d): src/llama-memory-recurrent.{h,cpp} - per-seq host record ring:
  capture(seq) via the existing state_write_data row extraction (:919-1060 path, into a
  std::vector<float> ring slot, skip nonfinite lanes check on the host copy), restore(seq, rec)
  via state_read_data (scrub untouched), refcount + LRU evict, drop on seq_rm rm_all (:233-286
  block gains the record drop). Diff: +~250-350 LOC, gated by a new memory-level flag the ctx
  sets only when env on && arch==QWEN35_LOOPED && llm_arch_supports_rs_rollback
  (src/llama-arch.cpp ~1423-1441 already whitelists it).
- L3 (server, 1d): tools/server/server-context.cpp - rs_boundary container on server_slot;
  capture hook at first-generated-token and in post_decode at request end (both post-sanitize);
  gate case before the do_reset arm ~4240-4272 (section 2.3 conditions incl attn watermark via
  llama_memory_seq_pos_max on the attn plane); restore sets n_past/pos_next; new SLT_TRC lines
  (`restored rs boundary ...`, `rs boundary captured ...`) as the activation proof.
  Diff: +~120-180 LOC. Boot warning line when enabled.
- L4 (unit, 0.5d): tests/test-looped-config.cpp - >=8 CHECK_* cases per section 6; keep the
  file standalone-built (historically link-RED in ctest; do not re-wire).
- L5 (empirical, 1d on socrates): full gh90-verify matrix base/bypass/base1/bypass1 + C7; T=1
  identity re-run; env-off byte-identity vs ship binary; LCB spotcheck untouched (quality axis:
  byte-identity means no LCB delta expected, run one cell to confirm).
- L6 (docs/ledger, 0.5d): #74 + #32 ledger comments (fork-delta, not upstream ctxcp re-enable);
  docs/looped-deployment.md new 0.x line: env knob + activation log grep; plans/shared-prefix/
  master note that phase 4 gate = C7 rows.
Total: ~4-6 agent-days, no GPU until L5.

Open risks to carry into phase 4 (tracked, not blockers):
- Draft-side TTFT tax after restore (cold MTP state) may eat part of the 5x bar at short gens -
  measure in C7, note in the deck line.
- Record-vs-shift interaction: context_shift / n_keep paths that rm_all the seq silently drop
  records (correct, but C7 should log the drop so operators see why reuse stopped).
- rpl (ARC-LAB replay) mode: capture uses the rpl-mode state_write variant (base plane + record
  bank, :1184-1206); if rpl is on, ring 1 record ~ +rpl bank bytes - L2 sizes it, phase-4 gate
  runs ship config (rpl off) first.
