# LCB harness v2

Deterministic LiveCodeBench grading for the looped-qwen campaign ladder arms.
Fixes the five audit findings of the v1 harness (ws56van_grade.py / ws55_cell.py):
undocumented qid selection, pass/fail conflation of extraction and wall failures,
silent-empty extraction cells, missing provenance pins, and misuse of +/-1
aggregate deltas as signal at small n.

Runs CPU-only against the pinned upstream checkout on socrates:
`~/git/LiveCodeBench` @ `381aa0b93cc71119741f5ece970fc19e27c5b076` (release_latest,
1055 problems). Use `~/bench-venv/bin/python`. Stdlib + lcb via sys.path only.

## Files

| file | purpose |
|------|---------|
| `select_easy75.py` | deterministic easy-only 75-problem selection |
| `easy75.json` | its output (regenerate; must be byte-identical) |
| `lcb_grade.py` | v2 grader: 4 outcomes, multi-strategy extraction, provenance |
| `lcb_compare.py` | paired sign-test between two v2 graded jsons |

## select_easy75.py

Rule (embedded verbatim in the json): filter `difficulty == easy` from
release_latest @381aa0b (pool 322 after dropping 0-test problems), sort by
`(contest_date, question_id)`, pick indices `int(k * pool / 75)` for k in 0..74.
No randomness; running twice and `cmp`-ing must be byte-identical.

```
~/bench-venv/bin/python select_easy75.py --out easy75.json
```

JSON fields: `selection_rule`, `dataset`, `dataset_commit`, `pool`, `picked`
(75 qids), `picked_dates`, `overlap_with_ws25`, `sha256_of_picked_list`, `date`.
`lcb_grade.py --qids easy75.json` consumes it directly.

## lcb_grade.py - four outcomes

Per cell, exactly one of, in priority order:

- `wall` - runaway char-run in raw text, regex `(.)\1{40,}` (same as the
  drivers). Generation died in repetition; the cell says nothing about code
  quality and is NOT folded into fail_exec.
- `fail_extract` - code present or not, no strategy produced usable code.
  Truncation mid-reasoning usually lands here. Not a coding failure.
- `fail_exec` - code extracted and executed; at least one testcase failed
  (includes runtime error and per-test timeout at `--time-limit`, default 6s
  = upstream parity with v1).
- `pass` - all testcases True (identical pass definition to v1).

Extraction v2 (first usable wins; the winning strategy is recorded per cell):

1. `last_fence` - text between the LAST pair of ``` fence lines (v1 behavior).
2. `first_fence` - between the FIRST pair (recovers trailing-garble cells).
3. `raw_heuristic` - no fence pairs: strip fence lines and prose lines from the
   whole text; accept only if `compile()` passes AND `def `/`import ` present.
4. otherwise `fail_extract`.

Provenance written INTO every output json: `grader_version`, `dataset`,
`dataset_commit` (live `git rev-parse` of the lcb checkout), `qid_file`,
`qid_file_sha256`, `raw_recovery` mode, plus per-cell `sha16`, `finish`,
`wall_char`, `strategy`, `code_chars`.

Input modes:

```
# preferred (new arms): raw text per qid in a jsonl: {"q": ..., "text": ...}
~/bench-venv/bin/python lcb_grade.py --tag ARM --raw raw.jsonl \
    --qids easy75.json --out graded.json

# legacy fixtures (ws55/ws56): candidates + per-cell jsonl + server log.
# raw text is recovered EXACTLY by sha16-matching llama-server
# "D Parsed message:" assistant lines against the jsonl sha16 pins.
~/bench-venv/bin/python lcb_grade.py --tag van-stocknofa \
    --candidates ~/llm-benchmarks/results/ws56van/van-stocknofa-candidates.json \
    --jsonl      ~/llm-benchmarks/results/ws56van/van-stocknofa.jsonl \
    --raw-log    ~/llm-benchmarks/results/ws56van/van-stocknofa-server.log \
    --qids       ~/ws25-qids.json --out /tmp/v2-stocknofa.json
```

Candidates-only (no `--raw-log`) still grades but pins every cell to
`last_fence(v1)` and cannot recover fail_extract cells - avoid for new work.

## lcb_compare.py

Paired per-qid comparison of two v2 jsons. Reports flips with outcome-level
detail: `pass -> fail_exec` is a quality change; anything touching
`fail_extract`/`wall` is labelled ARTIFACT (extraction/truncation, not model
quality). Exact two-sided binomial sign-test p over wins vs losses among
changed cells.

```
python3 lcb_compare.py A.json B.json                      # informational
python3 lcb_compare.py A.json B.json --strict --declared 1899_A,2800
```

`--strict` exits 1 unless every changed qid is declared and every declared qid
changed. Use it as the gate for "this arm must not move these cells".

## Why +/-1 on n=20 is not signal

Sampling is greedy + fixed seed: repeat-runs vary by exactly 0. Every observed
+/-1 flip between arms (e.g. 2800 <-> 1899_A across the ws56 vanilla arms) is
SYSTEMATIC tie-jitter from numeric perturbation (build/backend/kernel routing,
FA on/off), not statistical noise. Two identical-capability arms will still
trade 1-2 cells. Therefore:

- aggregate /N counts cannot resolve +/-1 effects at any small N;
- the right statistic is paired per-qid comparison (lcb_compare), counting
  only `fail_exec`-class flips as quality;
- a declared-zero-jitter contract between arms is tested with `--strict`.

Empirical jitter baseline from this smoke run: stocknofa vs stockfabi
(same model, FA off vs BI on) = 2 changed cells of 20, one `fail_exec -> pass`
and one `pass -> fail_extract` (artifact-class), sign-test p = 1.0.

## Provenance rules

- Never grade against an unpinned dataset: the grader records the live lcb git
  commit; a graded json whose `dataset_commit` differs from the campaign pin is
  void.
- Compare only jsons with identical `qid_file_sha256`.
- Regenerating `easy75.json` must `cmp` byte-identical or the selection changed.

## What a future ladder arm must record per cell

The drivers must persist, per problem cell, the FULL raw completion text -
`reasoning_content + "||" + content` exactly as ws55/ws56 drivers compose it -
in a `{"q": qid, "text": raw, "finish": ..., "sha16": ...}` jsonl line (the v2
`--raw` mode), alongside the fixed 4096-token cap, temperature 0, and the same
chat messages file. Without the raw text, v2 cannot re-run multi-strategy
extraction, cannot re-detect the wall regex over the true concatenation, and
cannot tie-jitter-audit the cell by sha16; candidates-only grading is then
limited to reproducing v1's last_fence result. Keep old jsonl pins (`sha16`,
`wall`, `finish`, per-arm tags) - the server-log sha16 recovery path depends on
them for legacy fixtures.
