
---

# kvspike-1211 section: VOID diagnosis and fix lane (2026-12-10)

## Root cause of the 1210 activation gap (proven by elimination, no GPU time used)

The `kvcond: bound` line was NEVER invisible for a mechanism reason - it is filtered by
the server log verbosity ladder:

- `src/` library logs go through `common_log_default_callback` (common/common.cpp:398 ->
  common/log.cpp:561). `common_log_get_verbosity()` maps `GGML_LOG_LEVEL_INFO` ->
  `LOG_LEVEL_TRACE` = 4. The server default thold is `LOG_DEFAULT_LLAMA` =
  `LOG_LEVEL_INFO` = 3 (1210 logs confirm: `common_params_print_info: verbosity = 3`).
  So every library `LLAMA_LOG_INFO` is dropped at the default `-lv 3`.
- Direct confirmation in the 1210 logs: ZERO src-level INFO lines in ANY arm - no
  `loop core [...]` (qwen35-looped.cpp:223, unconditional at load), no
  `looped graph passes` (:637) - while `I spec common_specu:` lines (common/log.h
  LOG_INF, own level-3 filter) and `W` warns (level 2 <= 3) do appear.
- `kvcond_disable_once` uses LLAMA_LOG_WARN (visible at lv 3) and fired in NO arm, so
  bind() never reached a disable branch.

### Was bind() actually running on the ON arms? Yes - the tau delta proves it.

There are exactly three `LLAMA_MTP_KVCOND`-dependent code paths:
1. speculative.cpp:4386-4392 draft-ctx sizing - INERT here (the script passes neither
   `--spec-draft-window` nor `--spec-draft-depth-max`, so `span` is 0 either way);
2. speculative.cpp:3253 `leads_in` (forces deferred catch-up flush before the draft) -
   gated on `llama_kvcond_active` -> requires resolved t >= 2;
3. speculative.cpp:3300 `llama_kvcond_bind` - returns silently at t < 2 before any
   state change; with t >= 2 it does `llama_memory_seq_rm` + KV plane copies + the bound
   log (filtered, as above).
The ON arms showed a large, perfectly deterministic per-prompt tau shift (T2on
1.71/1.77/1.79/2.16/1.86/1.65 identical across all 3 reps vs T2off
2.09/2.44/2.04/2.21/2.38/2.24) plus a graphs-reused delta (53 vs 43). If
`kvcond_passes()` had resolved t < 2 on the ship GGUF, ALL three paths would be
OFF-identical and the ON arm would be bit-identical to the OFF arm. It was not.
=> suspect 2 (silent no-op) is EXCLUDED: the env landed, t resolved >= 2, and bind()
mutated the draft KV; the mechanism proof line was simply verbosity-suppressed.
The 1210 tau drop is therefore most likely REAL conditioning evidence (negative
direction), pending the re-run with proof lines.

## Fixes landed (plan/loopmax, pushed)

- 488d6c8e8 `scripts/loopmax-kvspike.sh`: servers launch with `-lv 4` (KVSPIKE_LV
  override; G1/G3 grep the bound line so it must be visible); header.txt records lv.
  `src/models/qwen35-looped.cpp llama_kvcond_bind`: one-time INFO state-proof line
  `kvcond: env seen, resolved t=N ternary=N cfg=[s,e)x c` right after t resolution, so
  even a future silent t<2 no-op is distinguishable from env-never-landed.
  Local: libllama compiles clean, test-looped-mtp gate H passes (ctest #76).
- 0a47e7318 `scripts/loopmax-kvspike.sh --check-impl`: two failure modes fixed -
  (a) shared-build candidate paths: on socrates the .so ships under `bin/`, add
  `$BUILD/bin/libllama.so` candidate (the 1210 first launch burned its clean window
  waiting behind ws82 and then hit this);
  (b) `strings big.so | grep -q` false-negatives under `set -o pipefail`: on match,
  grep -q exits early, SIGPIPE-kills strings, pipeline exit 141 -> the gate rejected a
  build that demonstrably contains the string (proved manually: same loop, same build,
  found=1). Now `grep ... > /dev/null` consumes all stdin.

## State on socrates

- ~/git/loopmax-eval @ 488d6c8e8 (pulled ff-only), build-kvspike rebuilt (llama-server
  100%), strings gate verified: `kvcond: bound` + `kvcond: env seen` present in
  bin/libllama.so.
- The 1211 launch command (including the pull to 0a47e7318 + relaunch) was DENIED by
  the approval gate per protocol - NOT retried, NOT routed around. Board OUT posted;
  no server proc was ever started by this lane.
- Re-run recipe for an approved executor:
  `cd ~/git/loopmax-eval && git pull --ff-only origin plan/loopmax && nohup setsid bash scripts/loopmax-kvspike.sh build-kvspike ~/models/looped-omega0-vendorhead.gguf kvspike-1211 --check-impl >> ~/llm-benchmarks/results/kvspike-1211.nohup.out 2>&1 &`
  Expect with the fix: G1 bound lines present on every T2on/T3on rep (`bound pass=1
  slot=79` / `bound pass=2 slot=95`), `env seen` lines, and per the 1210 determinism
  argument, ON tau near 1.62/1.54 -> likely NEGATIVE-WITH-EVIDENCE (bar 2.38 not
  lowered); PROMOTE only if a rep shows tau >= 2.38 with proof lines.

## Discovered issues (additions)

- common/log.cpp INFO->TRACE=4 mapping vs server default lv 3: any feature that proves
  itself via library LLAMA_LOG_INFO needs `-lv 4+` or a WARN-level proof line. The 03
  gate spec should pin the harness verbosity.
- bash `set -o pipefail` + `grep -q` on large `strings` output is a latent false-negative
  in every script gate of this shape (match -> SIGPIPE -> exit 141).
