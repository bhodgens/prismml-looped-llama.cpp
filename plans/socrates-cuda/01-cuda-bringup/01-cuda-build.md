# CUDA Build Leaf — Implementation Leaf

> Implementer for this leaf. Work ON SOCRATES via `ssh -o BatchMode=yes socrates '<cmd>'`.
> Do NOT commit to the Mac local repo. Commits happen on socrates in the clone.
> Do NOT use read_file. Report honestly; SKIP with reason is acceptable.

## Meta

- **Parent:** ../orchestrator.md
- **Scope:** S1 + S2 (clone, CUDA build, gate tests) on socrates.
- **Dependencies:** none
- **Estimated Context:** 50K
- **Concurrency Group:** A

## Goal

A working CUDA build of the qwen35_looped port on socrates' V100/3060 host, with the C++ gate tests passing there.

## Context

- Repo: `git@github.com:bhodgens/llama.cpp.git`, branch `looped-qwen35`, HEAD f503d8f2e (private repo; socrates SSH auth as bhodgens verified working).
- CUDA 12.0 toolkit installed. GPUs: V100 (sm_70) + 3060 (sm_86).
- Compile errors are EXPECTED possibilities (first CUDA compile of the loop code) - fix them in the clone on socrates, commit, push to bhodgens/llama.cpp looped-qwen35, and include the error + fix in the report.

## Verified Anchors

- `ssh -o BatchMode=yes socrates '<cmd>'` works.
- `nvcc --version` -> 12.0. 12 cores, 46 GB RAM (drop -j12 to -j6 if nvcc OOMs).
- 91 GB free on /home.

## Interface Contracts (From Parent)

### What This Leaf Exposes

- S1: build-cuda/bin/{llama-cli, llama-perplexity} + test-looped-config binary
- S2: test-looped-config rc=0, 46 checks 0 failures ON SOCRATES

## Tasks

| Task ID | Objective | Verify | PASS |
|---------|-----------|--------|------|
| T1 | Clone: `git clone -b looped-qwen35 git@github.com:bhodgens/llama.cpp.git ~/git/bhodgens-llama.cpp` | `git -C ~/git/bhodgens-llama.cpp log --oneline -1` shows f503d8f2e or newer | HEAD contains the qwen35_looped port |
| T2 | Configure: `cmake -B build-cuda -DGGML_CUDA=ON -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=70;86` (quote the semicolon properly: use `-DCMAKE_CUDA_ARCHITECTURES=70;86` inside single-quoted ssh string) | cmake rc=0 | config complete |
| T3 | Build: `cmake --build build-cuda --target llama-cli test-looped-config llama-perplexity -j12` (generous timeout, 10-25 min) | rc=0, binaries in build-cuda/bin | S1 |
| T4 | If compile errors: read error text, fix minimally in the clone, `git add -A && git commit -m 'cuda: <fix>' && git push origin looped-qwen35`, rebuild. Repeat (max 5 iterations). | build rc=0 | S1 |
| T5 | Run gate tests: `./build-cuda/bin/test-looped-config` | 46 checks, 0 failures | S2 |

## Self-Verification Checklist

- [ ] S1 + S2 verified by running the commands, not assumed
- [ ] Any fixes committed + pushed (verify: `git ls-remote --heads origin looped-qwen35` matches local HEAD)
- [ ] Report includes every compile error encountered verbatim

**DO NOT commit on the Mac. Commits happen only in the socrates clone.**

## Completion Report Format

1. Files touched (on socrates): [paths]
2. Commands + rc: [build/test outputs, last 20 lines]
3. Discovered issues: [compile errors verbatim + fixes, or "none"]

## Review Checklist (For Review Agent)

- [ ] Orchestrator re-runs test-looped-config via ssh and confirms 46/0
- [ ] Push verified (remote tip == socrates HEAD)
- [ ] No unrelated files modified on socrates

Output: APPROVED or specific gaps.

## Notes

- `ssh -o BatchMode=yes socrates '...'` - single-quote the whole remote command; quote inner CMake args carefully (use `-DCMAKE_CUDA_ARCHITECTURES=70;86` escaped or via a heredoc script uploaded with scp).
- A robust pattern: write a build script locally, scp it to socrates, run it, capture the log. Avoids quoting hell.
- Build log: tee to ~/build-cuda.log on socrates for review.
