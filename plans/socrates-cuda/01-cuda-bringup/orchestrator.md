# CUDA Bring-Up on socrates — Implementation Orchestrator (BRANCH)

> **For the executing agent:** orchestrator for this node. Dispatch leaf agents,
> review, track. Do NOT implement code yourself.

## Meta

- **Role:** Branch
- **Parent:** ../master.md
- **Children:** 1 leaf (01-cuda-build.md)
- **Scope:** Clone bhodgens/llama.cpp (branch looped-qwen35) on socrates, build the CUDA backend, run the C++ gate tests there.

## Goal

S1 + S2: clean CUDA build of llama-cli/test-looped-config/llama-perplexity on socrates and gate tests passing (46 checks).

## Child Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 01 | 01-cuda-build.md | leaf | none | 50K | A |

## Interface Contracts

### C01-1: clone + layout

```
git clone -b looped-qwen35 git@github.com:bhodgens/llama.cpp.git ~/git/bhodgens-llama.cpp
cd ~/git/bhodgens-llama.cpp
cmake -B build-cuda -DGGML_CUDA=ON -DGGML_NATIVE=ON
cmake --build build-cuda --target llama-cli test-looped-config llama-perplexity -j12
```

## Dispatch Protocol

1. Dispatch 01-cuda-build.md.
2. Review: verify S1/S2 by re-running the test binary via ssh and checking rc.
3. On compile errors: re-dispatch with the error text; fixes are made on socrates, committed there, pushed to bhodgens/llama.cpp branch looped-qwen35.
4. Report S1/S2 status to root.

## Review Checklist

- [ ] S1: build clean, targets exist in build-cuda/bin
- [ ] S2: test-looped-config rc=0, 46 checks 0 failures
- [ ] Any socrates-side fixes committed AND pushed (verified via ls-remote)
- [ ] Report includes compile error text if any occurred

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 01-cuda-build.md | PENDING | 0 | |

## Integration Test Plan

`ssh socrates '~/git/bhodgens-llama.cpp/build-cuda/bin/test-looped-config'` -> 46 checks, 0 failures.

## Test Gate

S1 + S2 (see master C3).

## Coding Conventions

- Remote execution via `ssh -o BatchMode=yes socrates '<cmd>'`
- Build scripts scp'd to socrates to avoid quoting hell; logs tee'd to ~/build-cuda.log
- Fixes committed on socrates clone, pushed to bhodgens/llama.cpp looped-qwen35
- No source edits on the Mac checkout for this branch

## Notes

- CUDA 12.0 toolkit already installed. V100 = sm_70, 3060 = sm_86; default arch list covers both (or use -DCMAKE_CUDA_ARCHITECTURES=70;86).
- Build time ~10-20 min at -j12. Timeout generous.
- If nvcc OOMs on 46GB RAM with -j12, drop to -j6.
