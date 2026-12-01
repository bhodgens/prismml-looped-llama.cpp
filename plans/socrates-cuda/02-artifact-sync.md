# Artifact Sync to socrates — Implementation Leaf

> Implementer for this leaf. Work via `ssh -o BatchMode=yes socrates` + `scp`.
> Do NOT commit. Do NOT use read_file.

## Meta

- **Parent:** ../master.md
- **Scope:** Transfer the looped GGUF, base GGUF, and adapter artifacts from this Mac to socrates; verify checksums.
- **Dependencies:** none
- **Estimated Context:** 30K
- **Concurrency Group:** A (parallel with 01)

## Goal

S-artifacts: all model artifacts present on socrates with verified checksums, per master contract C1 layout.

## Verified Anchors

- Local sources (on this Mac):
  - `/Volumes/LLMs/prism-ml/Ternary-Bonsai-2.5-27B-PTQ1_0-looped-f32.gguf` (7.94 GB) - PREFERRED
  - `/Volumes/LLMs/prism-ml/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (6.0 GB)
  - `/Volumes/LLMs/prism-ml/loopedqwen-adapter/v3.1__ckpt_200.safetensors` (251 MB)
  - `/Volumes/LLMs/prism-ml/loopedqwen-adapter/model-mtp.safetensors` (849 MB)
  - `/Volumes/LLMs/prism-ml/loopedqwen-adapter/v3.1__ckpt_200.json`
- Dest: `socrates:~/models/` (create dir). 91 GB free.
- LAN scp: ~20-100 MB/s -> total transfer ~8-15 min for 14.2 GB.

## Interface Contracts (From Parent)

### What This Leaf Exposes

- C1 layout populated: `~/models/bonsai-looped-f32.gguf`, `~/models/Bonsai-PTQ1_0-stock.gguf`, `~/models/loopedqwen-adapter/*`
- sha256 of each file recorded in the report

## Tasks

| Task ID | Objective | Verify |
|---------|-----------|--------|
| T1 | `ssh socrates 'mkdir -p ~/models/loopedqwen-adapter'` | dir exists |
| T2 | scp all 5 files (background-friendly: run scp with -o BatchMode, generous timeout; if scp times out, use rsync --partial --append-verify to resume) | rc=0 |
| T3 | sha256 both sides, compare (use `shasum -a 256` on Mac, `sha256sum` on socrates) | all match |

## Self-Verification Checklist

- [ ] All 5 files present on socrates with matching sha256
- [ ] Sizes match local
- [ ] No partial/corrupt transfers (rsync --append-verify guarantees)

**DO NOT commit.**

## Completion Report Format

1. Commands + rc
2. sha256 table (local vs remote)
3. Discovered issues

## Review Checklist (For Review Agent)

- [ ] Orchestrator spot-checks one file's sha256 remotely
- [ ] All files under ~/models per C1

## Notes

- rsync is preferred over scp: resumable. `rsync --partial --append-verify -P <src> socrates:~/models/<dst>`
- The F32 looped GGUF is the primary artifact; the F16 one is optional (skip unless disk is cheap - it is, 91GB free, but not needed for CUDA run).
