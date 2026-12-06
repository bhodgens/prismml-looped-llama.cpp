# kvq gate scripts (plans/kvq leaf 07)

Three scripts; exit-code contract follows kvq-fidelity.sh (0 pass, 1 gate fail,
2 infra, 3 stop-recommended).

## scripts/kvq-parity.sh

Quality band + default-off identity cells (master Integration Test Plan step 5;
canonical name per CA-17 item 5).

    scripts/kvq-parity.sh <build-dir> <model.gguf> <prompt-dir> <out-dir> \
        [--tier tiny|ship|all] [--kld-max V] [--min-top1 V] [--max-margin V]
    scripts/kvq-parity.sh --self-test

- tiny tier (runs after every kernel wave): P1 kvq-sim band vs f16ref with the
  C5b thresholds from the CLI (defaults are the PROVISIONAL C5b numbers,
  plans/kvq/master.md Contract Amendments; a C5b revision is a CLI change, not
  a script edit), P2 real-store (SKIP-NO-DEV until 02a/02b/06 land), P3 q8-KV
  floor with honored -ctk/-ctv (SKIP-NO-FIXTURE when the fixture head_dim is
  not q8_0-block-compatible), P4 default-off byte identity.
- ship tier (07-final): S1-S4 on the ship GGUF at 32K/128K/256K with the
  band-sweep prompt files, plus per-backend identity and the borg HIP baseline
  captured IN-RUN (CA-17 item 6; CA-10 has no HIP leg).
- Per-cell verdicts land in $OUT/kvq-parity.json (report tables are generated
  FROM this file - docs == report == evidence three-way match).
- Activation proof per band cell is checked by the script (chunks fitted and
  rows rewritten non-zero from the sim log; store init grep patterns declared
  at the top of the script).

## scripts/kvq-perf.sh

R1/R3 perf matrix (step 6). ORCHESTRATOR-LAUNCHED: needs host windows and the
C5b-confirmed binary.

    scripts/kvq-perf.sh <build-dir> <model.gguf> <out-dir> \
        [--ctxs-list 32768,131072,262144] [--reps 3] [--off-fallback q8] [--dry-run]

Dual instrument (CA-17 item 1): llama-bench rows are LABELED empty-cache and
can NOT evidence the 1.15x bar; the bar comes from the fill-then-decode cells
((ctx-256) filler tokens then 256 greedy decode, last 192 timed). WS51 labels
are carried per row. borg: one HIP process at a time (CA-12), no builds during
the matrix; 256K-on-R9700-only scoping is the CA-17 item 2 approved cost
control. CA-18: at 256K the dense f16 baseline is marginal on R9700 - pass
--off-fallback q8 to substitute the q8 row as the recorded baseline.

## scripts/kvq-lookahead-recall.sh

Leaf-05 trigger-1 instrument (python3, shebang notwithstanding - .sh keeps the
kvq-* grep family together). Proxy recall over 00T fidelity dumps; a LOWER
BOUND of true row recall (row-level needs GGML_KVQ_SCORE dumps, post-02a).

    scripts/kvq-lookahead-recall.sh <pass-p.ndjson> <pass-p-1.ndjson> \
        [--lead 2] [--window 1024] [--min-recall 0.9]
    scripts/kvq-lookahead-recall.sh --self-test

Trigger 1 of plans/kvq/05-decision.md fires only when T=2/T=3 128K dumps show
per-pass recall >= 0.9 for both passes at lead=2.

## Evidence locations

Local: the out-dir you pass (kvq-parity.json, per-cell logs). Remote
(orchestrator-launched cells): ~/git/kvq-eval/<date>/ on borg and socrates -
NEVER other trees' dirs; unique ports; kill discipline; load-avg < 1 before
timing. WS47 regression cell and LCB n=20 protocols: gate-suite-design.md
sections 3-4 (in /Users/caimlas/kvq-audit/, summarized in
docs/looped-deployment.md section 7.4/7.6).
