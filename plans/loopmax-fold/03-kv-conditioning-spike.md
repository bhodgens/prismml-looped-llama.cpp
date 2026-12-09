# loopmax-fold leaf 03: KV-conditioning spike execution spec

Depends: leaf 02 REVIEWED (02-kv-conditioning-design.md, mechanism A) + board window.
Driver script: scripts/loopmax-kvspike.sh (authored in this leaf, NOT run here - it
needs the GPU window). Implementation of LLAMA_MTP_KVCOND must land first (impl issue
opened from 02 section 3 if the orchestrator wants the spike to measure the real gate;
arms otherwise run on the impl branch build).

## 1. Question and verdict bar

Question: on the ship config (legacy MTP route, T=2/T=3, --flash-attn off on CUDA),
does conditioning the draft on the target final-pass KV raise mean acceptance length
tau enough to promote mechanism A to an impl issue?

Bar (issue #30, master.md:22-25, NOT to be lowered):
- PROMOTE: median tau over the arm set >= 2.28 + 0.10 = 2.38 at T=2 or T=3.
  (ws73 baseline: legacy route tau 2.28-2.31.)
- NEGATIVE: below bar -> record negative result on #30 with the deep-layer-only
  caveat from 02 section 5, close the fold.
- VOID: any vacuity gate failure (section 5) invalidates the cell; do not average
  void cells.

## 2. Host and board protocol

Reference host: socrates GPU0 (V100 32 GB, sm_70, CUDA). NOT borg for this spike -
the tau baselines (ws73) are CUDA numbers and the R9700 HIP route has MTP at a net
-20 pct today (scripts/looped-run.sh:95-97), so a HIP tau would not be comparable.
socrates GPU1/2 (RTX 3060) are correctness-only, never perf (board note 2026-12-09).

Board rules (/Users/caimlas/git/prismml-looped-llama.cpp/GPU-own.log):
1. Read the board (tail -40) before anything GPU/heavy-CPU.
2. Current claims at authoring time: socrates GPU0 held by looping-ws72 chain
   (IN 06:38, ~8 h, pid 1759212); borg queue ws71 -> ws78 -> kvq. This spike is
   IN-pending behind ws72 OUT on socrates.
3. Append `DATE | host | device | lane | pid | IN | text` when the chain starts,
   per-arm `NOTE` lines, and `OUT` at chain end. Lane name: looping-kvspike.
4. Never kill a foreign llama-server (policy line 2026-12-09 06:38: foreign procs
   => pause/retry, never kill). The script pre-flights `pgrep -f llama-server` and
   backs off 240 s x 4, then exits 2.
5. Transport to socrates: git only (fetch branch plan/loopmax from origin). No rsync.

## 3. Build

On socrates, from ~/git/prismml-looped-llama.cpp (fetch origin):
```
git fetch origin plan/loopmax && git checkout -B plan/loopmax origin/plan/loopmax
cmake -B build-kvspike -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DLLAMA_CURL=OFF
cmake --build build-kvspike --config Release -j 6 --target llama-server
```
Nice19 the build. Record `build-kvspike` commit sha into the results header. No build
while another lane holds the host GPU (build is CPU, allowed, but keep -j <= 6 so the
resident ws72 inference is not starved).

## 4. Arm matrix (paired, one server session per pair)

Canonical harness ONLY: POST /v1/chat/completions, temp 0, seed 42, stream false,
max_tokens 96, n>=5 prompts. NEVER truncated /completion prefixes (WS51: they inflate
acceptance toward 0.85 - not quotable). Acceptance source: the server log line
`draft acceptance = ...` (tools/server/server-context.cpp:798-801), mean len field =
tau. The stats '#acc tokens' line OVERCOUNTS on the looped arch - do not parse it.

Paired A/B in ONE server session per pair (WS22): the script starts one llama-server
per arm but within one session loop it toggles LLAMA_MTP_KVCOND by restarting with
the flag and repeats A/B/A/B x3 reps, taking medians of 3 per (arm, T). If a single
process can hot-toggle (impl reads env per build, 02 section 5), use that instead and
record the mode in the results header.

| arm | T | LLAMA_LOOPED_PASSES | LLAMA_MTP_KVCOND | -fa | server flags |
|---|---|---|---|---|---|
| T1off plain | 1 | 1 | unset | off | --spec-type draft-mtp --jinja -ngl 999 |
| T1ctl | 1 | 1 | 1 | off | same (G2: must byte-match T1off chat content, no bound line) |
| B  T2 off | 2 | 2 | unset | off | same |
| B+ T2 on | 2 | 2 | 1 | off | same |
| C  T3 off | 3 | 3 | unset | off | same |
| C+ T3 on | 3 | 3 | 1 | off | same |

Model: the ship MTP GGUF used by ws73 (looped-omega0 + MTP head; pass via --model).
KV type f16 default (no -ctk/-ctv) - 02 section 3 pins type match for the copy.
--flash-attn off at T>=2 (ship policy, WS32 CUDA rounding walls; scripts/looped-run.sh:82-86).
CTX 4096. Reps: 3 per cell, interleaved B/B+/B/B+ order; medians.

## 5. Vacuity / activation gates (a run without proof is VOID)

G1 Binding line: every B+/C+ rep log must contain `kvcond: bound pass=<T-1> slot=<79|95>
rows=<n>` with rows > 0 and rows monotonic non-decreasing within a request (prefix
grows). Zero occurrences in an ON rep -> that rep VOID.
G2 T=1 no-op control: T1ctl (KVCOND=1, T=1) chat contents must match T1off (KVCOND
unset, T=1) rep-for-rep, and T1ctl must show NO binding line. Mismatch
-> whole spike VOID (the gate leaks into the no-loop path).
G3 Off-arm purity: B and C reps must contain zero `kvcond: bound` lines.
G4 Harness label: results header must state `harness=chat /v1/chat/completions`; a
cell without it is not quotable (WS51).
G5 Copy-cost sanity: record kvcond copy wall-time delta (ON vs OFF tg at equal tau is
not required; just log so a promote decision can price the 8-16 MiB/round copy).
G6 Baseline sanity: arm B/C (off) median tau must land within 2.28 +/- 0.15 of the
ws73 legacy baseline. If the OFF arms themselves drift outside, the host/build is
not comparable -> re-run before quoting ON arms.

## 6. Output layout

Results under $HOME/llm-benchmarks/results/<tag>/ (convention of
scripts/posmask-parity-gpu.sh:20): per-cell server logs, per-rep chat JSON,
`tau.<arm>.<rep>.txt` extracted lines, and summary.txt with the medians table and
G1-G6 gate table (PASS/FAIL per cell). Status file pattern for headless ssh:
nohup wrapper writes $OUT/STATUS (= DONE|FAILED:<reason>) so the parent polls the
marker, per project pipeline convention.

## 7. Run recipe (once board is clear)

```
ssh caimlas@socrates
cd ~/git/prismml-looped-llama.cpp && git fetch origin plan/loopmax && git checkout plan/loopmax
nohup scripts/loopmax-kvspike.sh build-kvspike ~/models/<ship-mtp.gguf> kvspike-$(date +%m%d) \
    > ~/llm-benchmarks/results/kvspike.nohup 2>&1 &
# board IN line with that pid, then poll ~/llm-benchmarks/results/<tag>/STATUS
```
Expected wall: ~1.5 h (5 arms x 3 reps x 5 prompts x ~96 tokens at V100 legacy-MTP tg).
On completion: OUT line, medians vs 2.38 bar, file verdict on #30 via orchestrator.

## 8. Escalation / stop rules

- Impl gate (LLAMA_MTP_KVCOND) not yet merged at window time -> run --dry-run only,
  record the exact command set, OUT, release the window to the next queue lane.
- Any G1/G3 failure twice in a row -> STOP, file the mechanism bug against 02, do not
  ship a tau from suspect cells.
- socrates GPU0 occupied past board ETA -> the spike waits; it does not hop to RTX 3060
  for tau (not comparable) and does not hop to borg (arm set is CUDA-pinned, 02/#30).
