# V100 matrix-closing cell (v47-t2 repeat) - BLOCKED at GPU gate

Status: NOT RUN. Protocol gate "if GPU0 is busy, report and stop" fired.
Date checked: 2026-12-12 (socrates).

## GPU0 state (nvidia-smi, re-polled twice ~25 min apart)

- GPU0 = Tesla PG500-216 (V100 32G): 5444 MiB used, 0% util
- Occupant: pid 3344493, `/var/tmp/llms/bench-0918/prismml-bin/llama-prism-b10685-7dffb15/llama-server`
  `-m LFM2.5-8B-A1B-Clean-RealWorld-v2-Q4_K_M.gguf --device CUDA0 -c 8192 -np 2 --port 18095`
  Age 2h08m, user caimlas, port 18095 has live client sockets (tau2 pid 3363576).
  NOT ws87/gh86 - looks like a prism bench server with an active client.
- GPU1 (3060) is the betelgeuse bel-server - irrelevant, we target GPU0 only.
- Not killed per hard rules; borg step-9 job 115 untouched (different host).

## Build status (no rebuild needed)

- `~/git/kvq-eval/v100-tip/build-v100/bin/llama-cli`
  `version: 0.7.0-dev (build 12553, commit a64fcf0a8)`
- `git merge-base --is-ancestor 1e6b695db HEAD` -> FIX-IN-HEAD.
  v100-tip HEAD = a64fcf0a8 (step9 run_cell split), contains 72f5ec10f (prefetch
  join before re-emit) and the anchor-placement undo fix 1e6b695db.
- The tree is already the old-tree successor of 27135236e and its CUDA build
  demonstrably runs on sm_70 (v47-t2 itself ran on this build lineage and
  reached publish: `kvq: published 1 chunk(s), n_coarse = 8192 of 33024 rows,
  53525.1 ms (96.00 bits/row), fit on 12 thread(s)` before the old crash at
  store.cpp:1670 `GGML_ASSERT(!l.pending)`).
- `~/git/kvq-fix-eval/build-cuda` = build 12544 @ 1e6b695db exactly, but that is
  behind v100-tip HEAD; no sm_70 evidence for it. Use build-v100 when the cell
  runs.

## Ready-to-run cell (execute when GPU0 frees)

```
cd ~/git/kvq-eval/v100-tip
CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=1 timeout 1800 \
  ./build-v100/bin/llama-cli -m <same model as v47-t2> \
  -f /tmp/gh71-prompt.txt --kvq -c 33024 -n 64 --temp 0 -fa on -v \
  2>&1 | tee /tmp/v47-t2-r2.log; echo EXIT=$?
```
(14063-token prompt confirmed present: /tmp/gh71-prompt.txt, 13207 words.)

Gate: EXIT=0, `published` line present, then grep reasoning_content for a
3-run of >= 10 chars (burst) vs coherent text.

## Old-failure evidence (for the matrix row this cell closes)

- /tmp/v47-t2.log tail: core dump, frames in libllama-cli-impl.so, abort at
  `llama-kvq-store.cpp:1670 GGML_ASSERT(!l.pending) failed`, right after the
  publish line above. The fix 1e6b695db (anchor-placement undo) targets this.
