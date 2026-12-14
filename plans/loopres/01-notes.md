# Leaf 01-store-page-format: notes

## What landed

- `src/llama-kvq-pool.{h,cpp}`: page layout extended with optional loopres delta
  sections appended AFTER the anchor sections (anchor bytes keep their exact
  offsets; `n_delta = 0` reproduces the pre-loopres byte layout). New sections
  per layer block: `dk[p]` ([G][C][dk_row]), `dv[p]` ([G][C][dv_row], V rows
  carry the f16 gain in the last word like vc), `dtab` ([2G][n_delta] refit rows
  = step f32[D] + bits byte[D]; the fit basis + mu ride the anchor tab - the
  #68 phase 4 anchor-BASIS reuse charge, ~0.005 b/v, not a full table block).
  `offs[]` widened 5 -> 8; `sec()` / `bytes()` use the new block-size slot.
- `src/llama-kvq-codec.{h,cpp}`: `llama_kvq_fit_reuse(t, base, x, n_tok, avg_bits,
  is_v)` - anchor-BASIS reuse refit (mu/fwd/inv from the anchor, bits/step
  refit at the delta rows' variances, V gain split on the reused basis). Mirrors
  the sim `kvq_ref_fit_reuse` (sealkv tests/kvq-ref.h).
- `src/llama-kvq-store.{h,cpp}`:
  - `kvq_test_fit_unit(..., llama_kvq_table * out_t)` - optional raw-anchor-table
    output for the delta refit (default nullptr: existing call sites unchanged).
  - `kvq_test_decode_row(t, words, n_words, x)` - L3 decode of one packed row
    (offset-binary unpack -> (code+0.5)*step*gain -> inv + mu, float accumulation
    order = tests/kvq-ref.h, so engine == oracle bit-for-bit).
  - `kvq_test_fit_delta_plane(anchor_t, x, anchor_hat, ...)` - publish-side fit
    path for one delta plane: rows `x - f16(anchor_hat)` (L3), coded on the
    anchor basis refit, words at (anchor row i + delta words at i), refit row
    written beside them.
  - `alias_page` + `kvq_test_build_alias_page(...)` - whole-page builder used by
    the CPU cells and the parity dump (same inline code as the publish path).
  - `publish_loopres_plane(seq, il, g, is_v, p, c, x, anchor_t)` - the store-side
    entry: decodes the page's anchor rows through the anchor table (anchor_hat),
    fits the delta into the page's dk/dv/dtab sections. Consumed by leaf 02's
    cache surface once alias rows feed it; kept independent of the CUDA path
    (leaf 03's surface untouched).
  - Row addressing: `dcode_ptr` / `dtab_ptr` (page struct, mirror of
    `hcode_ptr`/`htab_ptr`). Deltas share the anchor row index space, so
    seq_rm/truncate is one row-range op on all sub-planes (delta orphan
    structurally impossible - unit cell T22).
- `src/llama-kvq-params.h`: `loopres_planes/loopres_bits_k/loopres_bits_v` +
  `llama_kvq_loopres_active(p)` (LLAMA_KVQ_LOOPRES=0 kill switch, exact "0"
  match; flag default OFF).
- `include/llama.h` + `src/llama-context.cpp` + `common/{arg,common}.cpp`:
  `--kvq-loopres <bk>,<bv>` (1-4 each, sets planes = T-1 = 2 for today's T=3),
  env `LLAMA_ARG_KVQ_LOOPRES`, scalars mirrored into cparams, store ctor takes
  the resolved geometry.

## Parity harness invocation (W3 band re-run)

The parity cell is `T23` in `tests/test-kvq-store`. It encodes 64 synthetic rows
plus the frozen cap128k.bin planes (K, head 0, slots 6/10/14 = pass0/1/2; the F1
pass-1 rows are the input planes) through the new codec and writes the
reconstructed f16 planes (engine rows = anchor_hat + delta_hat) to a dump the
compare machinery / W3 band diff can consume.

```sh
# build
cmake --build build --target test-kvq-store
# run the parity dump (cap128k from the frozen smoke dir, override with KVQ_LOOPRES_CAP)
KVQ_LOOPRES_DUMP=/tmp/kvq-loopres-alias.bin \
KVQ_LOOPRES_CAP=/Volumes/tmp/sealkv-smoke128c/cap128k.bin \
./build/tests/test-kvq-store
```

Dump format (`KVQLR1  ` magic, 8 bytes): a sequence of records, each
`{ int32 D; int32 C; int32 n_planes; n_planes x C*D f16 rows }` - record 0 is the
synthetic leg (D=64, C=64), record 1 the real cap128k leg (D=256, C=2048, 1b/2b
G4b-class bits, basis reuse). W3 diffs the engine records against the sim's
`--resid-tab 1` rows by walking the same (chunk, head, row) index.

The cell SKIPS the real leg (prints SKIP, never fails) when the capture is not
mounted, so ctest stays green on hosts without /Volumes/tmp.

## Off-path identity (T21)

The frozen reference blob is generated IN-TEST from today's anchor serializer
(anchor-only pool layout, no loopres arguments), captured to a byte blob, then
the same anchor fit re-run on an alias layout page must reproduce it
bit-for-bit, including AFTER the delta sections are written (pitfall-44
activation + vacuity asserted in the same cell). Kill-switch table
(flag off / on / env=0 / incomplete bits / env=1) is pinned there too.

## Notes / follow-ups

- publish_chunks currently uploads only the anchor sections to the device kc/vc/
  tab tensors; the delta sub-planes get their device tensors + double-read with
  leaf 03's kernel work (design 4.4: the page rides 04's pinned layout, device
  side is 02a/02b territory). Until then loopres pages are host-side complete.
- `--kvq-loopres` hardcodes planes = 2 (T=3). Leaf 02 should source it from
  cparams.loop_passes - 1 when the cache surface collapses the slot groups.
- bms-basis deltas (G4-shape cell) are codec-question territory, not this page
  format (design 4.1: sink/window are row bypasses; bms cancels anchor-side).
