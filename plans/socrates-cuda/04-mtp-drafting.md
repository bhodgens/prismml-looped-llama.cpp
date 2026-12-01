# MTP Drafting End-to-End — Implementation Leaf

> Implementer for this leaf. Work via ssh to socrates. Do NOT commit on the Mac.
> Do NOT use read_file.

## Meta

- **Parent:** ../master.md
- **Scope:** S6: exercise graph_mtp drafting on the looped path with the packaged sidecar tensors; record acceptance.
- **Dependencies:** 03 (S3)
- **Estimated Context:** 60K
- **Concurrency Group:** C

## Goal

Proof that MTP speculative decoding works against the looped graph on CUDA with the calibrated v3.1 sidecar - the highest-risk item of the whole port (reference saw 0% acceptance before their calibration fix).

## Context

- The looped GGUF already contains the 14 sidecar tensors mapped to `blk.112.*` nextn names + `qwen35_looped.nextn_predict_layers=1` KV (verified).
- Stock `graph_mtp` asserts `n_layer_nextn == 1` and consumes the trunk hidden via `t_h_nextn` - the looped builder sets it (wave-3 verified).
- Known wiring gap: stock `load_block_mtp` probes `blk.{il}.attn_qkv.weight` (fused) OR separate attn_q/k/v via create_tensor_qkv - our nextn block creation handles this (create_tensor_qkv call in load_arch_tensors).
- The reference saw 0% -> 71.8-79.3% acceptance after calibration; our sidecar IS their calibrated head.
- Byte-equality gate (house protocol): greedy output with drafting must equal no-drafting byte-for-byte BEFORE acceptance numbers count.

## Verified Anchors

- `qwen35_looped.nextn_predict_layers = 1` in the looped GGUF (verified via gguf-py)
- nextn tensors `blk.112.*` in the GGUF (verified: 14 tensors)
- Stock MTP: `llama-cli --spec-type draft-mtp --spec-repo <nextn-gguf>` or single-GGUF MTP (qwen35 uses single-file MTP: the model GGUF contains the head; check `llama-cli --help` for the exact flag on this build)

## Interface Contracts (From Parent)

### What This Leaf Exposes

- S6 evidence: MTP decode rc + acceptance rate + the byte-equality gate result
- If wiring gaps are found: minimal fixes in the socrates clone, committed + pushed

## Tasks

| Task ID | Objective | Verify |
|---------|-----------|--------|
| T1 | Determine the MTP invocation for this build: `llama-cli --help | grep -iA2 spec` | exact flags recorded |
| T2 | Baseline greedy: `llama-cli -m looped.gguf -ngl 99 -st -p <prompt> -n 64 --temp 0` (no drafting) -> capture output bytes | reference output |
| T3 | Drafted greedy: same + MTP flags -> rc=0, decode runs | drafting active (look for "accepted" or draft stats in verbose logs) |
| T4 | Byte-equality: drafted output == baseline output (greedy must be identical) | diff = empty, else STOP + report (that's the known failure mode) |
| T5 | Acceptance: run -n 256 drafted, record accepted-draft tokens/step from verbose log or timing delta (drafted gen t/s vs baseline gen t/s at same T) | number recorded |
| T6 | If wiring gaps block T3: fix minimally on socrates (in the clone), commit + push, rebuild, retry (max 3 iterations) | S6 |

## Self-Verification Checklist

- [ ] Byte-equality verified with actual diff output quoted
- [ ] Acceptance number honest (0 if 0 - that IS the reference's pre-fix failure mode, valuable data)
- [ ] Fixes committed + pushed from socrates

**DO NOT commit on the Mac.**

## Completion Report Format

1. MTP flags used
2. Byte-equality: IDENTICAL / DIFF with first divergence
3. Acceptance: accepted tokens/step, drafted t/s vs baseline t/s
4. Discovered issues: wiring gaps verbatim

## Review Checklist (For Review Agent)

- [ ] Orchestrator re-runs the drafted decode via ssh
- [ ] Byte-equality gate result confirmed
- [ ] Any fixes pushed (remote tip verified)

Output: APPROVED or specific gaps.

## Notes

- If acceptance is 0%: DO NOT spend time debugging sampling. That is the pre-calibration failure mode and means the head tensors or the eh_proj/enorm/hnorm mapping is wrong. Report the number + the tensor name mapping used, and stop.
- If MTP decode crashes in graph_mtp: capture the assert verbatim. The likely suspects are (a) n_embd_head mismatch in the sidecar q/k/v dims, (b) n_layer_nextn vs is_recr_impl extension (wave-3 flagged this needs `is_recr_impl` extended past phys layers - check load_arch_hparams in qwen35-looped.cpp handles the nextn slot's rec flag).
- Context: run at -c 8192 to keep memory bounded on the 3060 if testing there; V100 can use -c 32768.
