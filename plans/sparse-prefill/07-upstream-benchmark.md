# 07-upstream-benchmark: 128K prefill speedup for upstream sparse dispatch

## DISPATCH INSTRUCTION

Read this document. Run the benchmark. Report results. Do NOT commit.

## Meta

- Parent: plans/sparse-prefill/master.md
- Wall budget: 25 min
- Tool calls: 40-60
- Thinking tier: low
- Depends on: 05

Same structure as 04-prefill-benchmark, but testing the upstream-sparse
dispatch path (approach 2: key-norm proxy selector).

Table: dense pp t/s | sparse pp t/s | speedup | verdict (>= 1.15x = PASS).
