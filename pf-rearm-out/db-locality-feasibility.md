# D-B locality feasibility note (analysis, no code changes)

## The question
Can a multi-turn benchmark exercise the ARC admission filter (SC3) at all,
given the run3 finding that single-prompt decode has zero resident reuse?

## What the code says
- place() runs per decode ubatch with misses = requested rows not resident
  (q.req & ~q.res). The resident set is POSITION-based per sequence:
  q.ridx maps slots to rows, slot_stamp tracks recency.
- The server's cache_prompt path keeps n_past across requests on the same
  slot (tools/server/server-context.cpp:4466, stats.n_prompt_cached = n_past)
  - same sequence, same positions, decode continues.
- A turn-2 request over the same 128K document re-requests rows that turn 1
  already made resident. Those are genuine hits: pf_rows > 0, and with a
  tight cap the admission filter finally has overflow to deny.

## Feasibility verdict
A multi-turn benchmark is driver-level only: server + N sequential
completions with cache_prompt=true over a fixed document, no engine
changes. The kvq decode path (place/cut_request) runs per decode token
over the requested positions - exactly the locality the SC3 gate wanted.

## Benchmark shape (when D-B is ruled in)
- Load a 128K document once (cache_prompt=true).
- Ask K sequential questions about DIFFERENT parts of the document, each
  triggering decode over the full cached context.
- Measure pf_rows/req_rows per turn, arc on vs off, at caps 8192/512/128.
- The reuse rate is the experiment: if question k's attention re-reaches
  question j's focus regions, ARC's score-then-LRU should hold those rows
  and the hit-rate multiple becomes measurable.

## Why this matters for the decision
- Single-prompt decode: hit-rate 0, both arms, structurally (measured).
- Multi-turn: structurally able to produce reuse - the honest test of the
  design's actual claim (graded residency buys effective capacity for
  repeated access patterns).
- Cost: driver-level only (~1-2 h including the workload design), no
  engine risk, works against the already-merged ARC code.
