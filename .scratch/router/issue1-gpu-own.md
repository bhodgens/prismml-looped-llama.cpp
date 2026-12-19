## Why

Two sessions collided this cycle: ws73 (GPU work on socrates) was misread as belonging to the ws64 session, nearly causing a double-book on the same GPU. This issue formalizes the coordination board so every lane checks/claims before touching a GPU or heavy-CPU pool.

## Board

Canonical + exclusive location (owner directive 2026-12-09):

    /Users/caimlas/git/prismml-looped-llama.cpp/GPU-own.log

Remote `~/GPU-own.log` copies on socrates/borg are stubs pointing here - do not use them.

## Protocol summary

- Lines are: `UTC | host | gpu/proc-class | owner-session | pid-or-marker | IN/OUT | note`.
- Append `IN` when a lane STARTS host GPU or heavy-CPU work; append `OUT` when it finishes.
- **Read the board (`tail -20`) BEFORE starting GPU work on a host.** Read-before-touch.
- borg HIP: ONE HIP process at a time total (CA-12 libamdhip64 segfault rule). A HIP start requires an empty KFD except exempt standing servers.
- socrates GPU map correction: GPU0 = V100/Tesla PG500-216 (`CUDA_VISIBLE_DEVICES=0`); **GPU1 and GPU2 are RTX 3060s (sm_86), NOT V100s** - per the kvq board note. Any brief or plan that says "socrates V100 x3" is wrong.
- Subagent briefs must carry: (1) cat this file + tail host copies before any GPU/heavy build start; (2) append IN/OUT with pid; (3) respect other sessions' IN lines until the matching OUT.

## Incident memory

- ws73 on socrates was misread as ws64-session ownership, i.e. an active GPU lane was mistaken for a stale one. GPU-own.log exists to make ownership a checked fact, not an inference from process names.
- kvq-orchestrator session created the board 2026-12-09 05:15 UTC after owner instruction; observed-foreign entries (`ws64-session llama-server :46703` on socrates GPU0, `vllm tenant` on borg GPU0) show the intended OBSERVED-line usage.

## Ask

- All sessions in this repo adopt the board immediately; PRs to plans/briefs that start GPU work must reference it.
- Optional follow-up: a tiny `gpu-claim.sh` wrapper (IN/OUT append + collision check) if manual discipline proves flaky.
