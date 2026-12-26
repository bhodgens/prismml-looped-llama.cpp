# 06-upstream-quality-gate: Quality gate for upstream sparse dispatch

## DISPATCH INSTRUCTION

Read this document. Run the quality gate. Report results. Do NOT commit.

## Meta

- Parent: plans/sparse-prefill/master.md
- Wall budget: 25 min
- Tool calls: 40-60
- Thinking tier: full
- Depends on: 05

Same structure as 03-prefill-sparse-cell, but testing the upstream-sparse
dispatch path (approach 2) instead of the Quest-page-scorer path (approach 1).

## Pre-Registered Gate

| check | bar |
|---|---|
| needle recall | 5/5 prompts contain the correct needle answer |
| degenerate output | zero 3333-style loops or empty outputs |
| server stability | zero GGML_ABORTs |

## Tasks

Same as 03: 5 needle prompts at 128K, dense baseline, sparse arm (using the
key-norm proxy selector from 05), comparison table, verdict.

Note: the key-norm proxy is LESS accurate than the full Quest scorer (it uses
key norms, not per-query attention scores). Expect more quality loss than
approach 1. That is expected - this approach trades quality for simpler
integration. Record the loss honestly.
