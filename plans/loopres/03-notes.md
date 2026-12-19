# plans/loopres/03-notes.md - leaf 03 kernel double-read (salvage completion)

Leaf 03 scope: the decode double-read (docs/loopres-aliasing-design.md sec 4.3).
Mac-verifiable parts are DONE in worktree (uncommitted - orchestrator commits);
the sm_70 verify + t/s A/B are STAGED TO PARENT (jobd lease 36, socrates:0,
held by loopmax-orch-loopres-w3). GPU scheduling goes through jobd - no raw ssh.

## What landed (source)

- ggml/include/ggml.h: GGML_MAX_SRC 10 -> 13; GGML_KVQ_LOOPRES = 0x200 mode flag
  (plane = op_params[15], 0-based, bits 10-11 of mode); ggml_kvq_attn gains the
  3 delta operands (src[10..12]: dkc[p], dvc[p], dtab).
- ggml/src/ggml.c: ctor writes op_params[15] = plane, wires src[10..12];
  ggml_kvq_attn_validate checks the alias set all-or-nothing + shapes
  (dkc [nwdk,C,G,pages] i32, dvc [nwvd+1,...] i32 gain last, dtab
  [refit_slot, 2G*planes, pages] i8, plane < planes), and the reserved-slot
  scan no longer collides with params[15].
- ggml/src/ggml-cuda/kvq-attn-launch.cuh: kvq_args gains loopres/lr_plane/
  nwdk/nwvd/n_planes; the shared op body reads src[10..12] + params[15] and
  binds the delta pointers.
- ggml/src/ggml-cuda/kvq-attn.cu (sm_80+ mma path): stage() fetches the pass-p
  delta K/V rows of the SAME page/row index space (audit sec 3 cost model: this
  is the honest +25 words/row at D=256, not +1); the tile loop adds the delta K
  dot (mma into the same fragments) and delta V dot (same o accumulator), with
  the delta mu term (kdmu) folded once in the logit. Delta unpack fields are
  rebuilt per block from the dtab plane (kvq_prep slice-1 shape + the
  kvq_permute_tab counting sort; thread 0 builds, one barrier). smem grows by
  the staging delta words + the two LUTs (kvq_coarse_smem loopres arg).
- ggml/src/ggml-cuda/kvq-coarse-sm70.cu (sm_70 SIMT path): same double-read in
  the SIMT body - kvq_stage_tile stages the delta rows (nwdk+1 / nwvd+1 wide,
  f16 scale/gain word last), phase L adds the delta K dot + kdmu, phase V adds
  the delta V dot with the same P weights; kvq_coarse_simt_smem widened.
- ggml/src/ggml-cpu/ops.cpp: the CPU reference forward mirrors the double-read
  in the T19 order (anchor dot then delta dot, one mu per decode) - this is the
  oracle the kernels must match on the GPU cell.
- src/llama-kvq-store.{h,cpp}: loopres_start recorded at ctor; build_decode_graph
  maps a virtual pass slot il in [n_phys, n_phys + span*planes) to
  (anchor layer at start + (il-n_phys)%span, delta plane (il-n_phys)/span) and
  emits the GGML_KVQ_LOOPRES node over that anchor's tensors + dkc[p]/dvc[p]/dtab;
  publish_fit_range uploads dkc/dvc/dtab pages after the anchor sections
  (n_coarse still moves only in finish_publish - no half-published reads).

## Host verification (DONE on Mac, this worktree)

- cmake --build build -j8: green (GGML_CUDA=OFF - the .cu files compile only
  under GGML_CUDA; the CUDA edits are syntax-mirrored by T24 below).
- test-kvq-store: 295/295 (T19-T23 unchanged green, T24 new).
- ctest -L 'kvq|posmask|looped': 10/10.

T24 (new, tests/test-kvq-store.cpp): the CUDA double-read arithmetic mirror at
D=256 2bK/1bV. It runs the kernels' dequant+accumulate ORDER (code+0.5 exact
lane values, components in pack-perm field order, f32 sums, one mu add, then the
L3 f16 add) against the T19 oracle bytes and vacuity-proofs the page (delta rows
differ from anchor-only on the same rows; caught live: a first draft with a
wrong plane stride passed row 0 and failed rows 1.. - the vacuity/row-exactness
gates caught it).

## sm_70 verify (STAGED TO PARENT - jobd, queue 'gpu', device socrates:0)

Build (one job, jobd command array; use absolute paths - jobd cwd is not the
clone root; the clone on socrates must carry the leaf-03 commit):

  job_submit:
    queue: gpu
    requirements: { host: socrates, device: socrates:0 }
    idempotency_key: loopres-03-sm70-build-<sha>
    command:
      - bash
      - -lc
      - |
        set -euo pipefail
        cd /home/caimlas/git/prismml-looped-llama.cpp
        git log --oneline -1   # MUST be the leaf-03 sha; a stale clone voids the cell
        cmake -B build-sm70 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
              -DCMAKE_BUILD_TYPE=Release
        cmake --build build-sm70 -j16
        strings build-sm70/ggml/src/libggml.so | grep -c kvq_coarse_simt

Expected: build exits 0; the strings count >= 1 (the SIMT kernels are in the
cubin). If the count is 0 the build silently fell back - VOID cell, do not
proceed (the CA-27/C3b silent-dense trap).

Functional parity cell (same lease, after the build job):

  job_submit:
    queue: gpu
    requirements: { host: socrates, device: socrates:0 }
    idempotency_key: loopres-03-sm70-parity-<sha>
    command:
      - bash
      - -lc
      - |
        set -euo pipefail
        cd /home/caimlas/git/prismml-looped-llama.cpp
        ./build-sm70/bin/test-kvq-store 2>&1 | tail -5
        # expected: '== 295 passed, 0 failed ==' (T9-T13 still SKIP: they need
        # the ring e2e harness, not a bare device)

t/s A/B (criterion 4, master.md; capacity-only ship is a VALID outcome - audit
sec 3: R3 = +25 words/row at D=256 on the #89-proven read floor, #89 coarse
floor 16 x 8.24 ms, #80 0.37x sm_86 - so the A/B must be honest):

  # arm A (alias ON): --kvq-loopres 1,2 with the T=3 looped model
  # arm B (alias OFF): same model, LLAMA_LOOPED_PASSES=1 (the kvq T=1 tier)
  # both arms: LLAMA_KVQ_DENSE_FALLBACK unset, -fa yes, same -c / -n prompt

  job_submit:
    queue: gpu
    requirements: { host: socrates, device: socrates:0 }
    idempotency_key: loopres-03-sm70-ab-<tag>
    command:
      - bash
      - -lc
      - |
        set -euo pipefail
        cd /home/caimlas/git/prismml-looped-llama.cpp
        MODEL=<qwen35-looped gguf path>      # parent fills
        PROMPT=<32K prompt file>             # parent fills
        for arm in on off; do
          if [ "$arm" = on ]; then LR="--kvq-loopres 1,2"; else LR=""; fi
          ./build-sm70/bin/llama-bench -m "$MODEL" -p 0 -n 512 -r 3 \
            -fa 1 -t 8 $LR \
            --env LLAMA_LOOPED_PASSES=$([ "$arm" = on ] && echo 3 || echo 1) \
            2>&1 | tee /tmp/lr-ab-$arm.log
        done
        grep -h 'kvq: store enabled\|published .* chunk' /tmp/lr-ab-on.log
        # activation proof (vacuity, master.md 44-45): the ON arm MUST show
        # 'kvq: store enabled' AND a 'published N chunk(s)' line AND
        # 'looped graph passes = 3'; zero kvq lines = VOID cell.

  Expected output lines to quote in the leaf record:
    llama-bench tg rows (t/s median per arm) -> the A/B ratio
    if on-arm t/s < the #9 envelope floor: record criterion 4 FAIL and ship
    capacity-only (per design sec 6 criterion 4) - that is a PASSING leaf
    outcome, not a blocker.

Self-queue pattern (if the lease is busy / job pending): re-submit with a NEW
idempotency_key per attempt (loopres-03-sm70-build-<sha>-r2, -r3, ...), never
reuse a key after a failure; read the job LOG not just the state (a bad path
exits 0 in seconds); verify device_ids in job_status after admit (the scheduler
picks its own device despite requirements).

## Discovered issues

1. kvq_args had dead placeholder fields (qtd/dkpair/dvfld/dstep) from the dead
   child's scratch plan; replaced with the runtime fields actually used
   (n_planes/nst_dk/nst_dv live in-kernel, not via prep scratch).
2. GGML_MAX_SRC 13 consumed ggml_tensor::padding[8] (folded into the 13th src
   slot under #if GGML_MAX_SRC < 13) and required an #if in
   ggml-backend-meta.cpp's nbtc constexpr. GGML_MAX_SRC bumps are NOT free -
   any future bump past 13 needs the same padding/ABI sweep (rpc + virtgpu
   serialize src[GGML_MAX_SRC] arrays - they size with the macro, so they are
   consistent by construction, but wire-format compat across mixed builds is
   NOT guaranteed).
3. The mma-path kinv/kmu terms for the DELTA table are computed per-column
   inside kvq_coarse (a dtab re-read per block) instead of the kvq_prep scratch
   path the dead child sketched - simpler, correct, and only paid when
   loopres is on; if the A/B shows the double-read binding, hoisting the delta
   qt/qscale into a kvq_prep slice (the dkpair/dstep scratch shape) is the
   ready optimization.
4. The score paths (GGML_KVQ_SCORE*/prefetch anchors) still scan ANCHOR codes
   only - the ctor refuses LOOPRES on non-ATTN bases. Prefetch scoring a pass-p
   aliased layer therefore scores its anchor row, not the reconstructed row;
   acceptable for leaf 03 (scores drive placement, not output), named here so
   leaf 04 does not silently assume otherwise.
5. MTP/verify interaction (master.md gate): the draft/verify ubatches flow
   through the same build_decode_graph mapping; the accept/reject seq_rm path
   is the leaf-02 seq_bounds carry (delta rows truncate with their anchor).
   NOT yet exercised by any cell - leaf 04's named unit cell.
6. Delta V gain is PER-ROW (kvq_test_fit_delta_plane packs the f16 gain at
   word [nwd] of every row). Both kernel paths fold the delta per-row gain into
   the P tile at weight-write time (phase S / the gaina/gainb site), the same
   place the anchor gain folds; the delta V dot then consumes the folded s_p.
   The K deltas carry NO gain word (row stride nwdk, not nwdk + 1) - the first
   draft staged K at nwdk + 1 and mis-indexed the gain read; T24-style
   row-exactness plus the T9-T13 GPU nmse gate are the guards here.
