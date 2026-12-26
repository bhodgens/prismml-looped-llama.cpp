# 04-prefill-benchmark: 128K prefill speedup measurement

## DISPATCH INSTRUCTION

Read this document. Run the benchmark. Do NOT commit. Report results.

## Meta

- Parent: plans/sparse-prefill/master.md
- Wall budget: 25 min
- Tool calls: 40-60
- Thinking tier: low (mechanical benchmark cells)
- Base: the tree with 01+02 landed
- Depends on: 01 + 02

## Goal

Measure the prefill speedup at 128K: sparse vs dense on the 3090.

## Tasks

### Task 1: Baseline

llama-bench (or llama-server prefill timing) on the 3090:
- Model: looped-omega0-socrates.gguf
- -p 131072 (or as close as fits), -n 1, -fa on, dense
- Medians of 3
- Record: pp t/s

### Task 2: Sparse

Same config with the sparse flag on. Medians of 3.

### Task 3: Selection cost

Measure the page-selection overhead separately: the time spent computing
Quest scores and selecting pages (visible in the log or via a timing wrapper).
Report as: absolute ms and percentage of total prefill.

### Task 4: Report

Table: dense pp t/s | sparse pp t/s | speedup | selection overhead % | verdict
(>= 1.15x = PASS, < 1.15x = FAIL).
