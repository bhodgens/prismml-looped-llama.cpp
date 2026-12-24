# Converter --no-loop-lora flag - Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> Implement ALL tasks below using TDD. Do NOT commit. Do NOT use read_file
> on existing source files - explore with search_files or terminal cat.
> After writing a file, do NOT read it back - write once and stop.

## Meta

- **Parent:** ../master.md
- **Scope:** add `--no-loop-lora` to the looped GGUF converter so the loop
  adapter families are dropped at conversion time.
- **Dependencies:** none
- **Estimated Context:** 40K
- **Budget:** wall 25m | tool calls 60 | thinking full
- **Budget exceptions:** none
- **Concurrency Group:** A

## Goal

Owners decided T=1 is the ship default and the loop lora never executes at
T=1 (~149 MB f32 of dead tensors per GGUF). Add a converter flag that
omits every loop adapter tensor family at write time, leaving the trunk,
loop structure keys (harmless, they are metadata), and the MTP head
untouched. Output GGUF must load in llama-server and produce byte-identical
T=1 output.

## Context

- `tools/loopedqwen-convert/convert_looped_qwen35.py` - the converter;
  argparse pattern, tensor iteration/writing, KV handling all live here.
- `tools/loopedqwen-convert/check_head.py` - must still PASS on stripped
  output (it validates the MTP head only; adapter stripping must not
  disturb it).
- Tensor name shapes (grep to confirm): `loop_core.<i>.<mod>.<proj>.lora_a`,
  `...lora_b`, `...pass_delta`, `...rem_delta`, `loop_coda.<j>.<mod>.<proj>.lora_a|.lora_b`,
  plus workspace/mixer tensors which are NOT lora and must be kept (they
  are metadata/weights for the loop structure, only the lora families go).
  When in doubt grep the loader probe in src/models/qwen35-looped.cpp
  (load_proj_lora + the `*.lora_a` census) - the strip set is exactly the
  families the census recognizes as lora.
- Tests live next to the converter (pytest, existing conftest.py).

## Verified Anchors

- tools/loopedqwen-convert/convert_looped_qwen35.py - argparse + write loop
- tools/loopedqwen-convert/check_head.py - post-strip validation
- src/models/qwen35-looped.cpp (load_proj_lora + census, ~lines 271-537) -
  the authoritative definition of which names are lora families
- tools/loopedqwen-convert/tests/ - existing pytest fixtures/conftest

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
# convert_looped_qwen35.py gains:
--no-loop-lora   # drop loop_core.N.*.lora_a|lora_b|pass_delta|rem_delta
                 # and loop_coda.N.*.lora_a|lora_b tensors at write time
# (no engine change; no new GGUF KV; stripped file loads and runs T=1
#  byte-identical to the unstripped file)
```

### What This Leaf Consumes

- The census rule from qwen35-looped.cpp load_proj_lora (the strip set =
  exactly the `.lora_a`-suffixed families the census maps to a hook, plus
  their lora_b/pass_delta/rem_delta siblings).

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Unit test: strip-set classifier. A function `is_loop_lora_tensor(name) -> bool` (or equivalent local helper) that returns True for every census lora name shape and False for trunk/mixer/workspace/MTP names. Test table covers: loop_core.0.mlp.up_proj.lora_a (True), loop_coda.2.self_attn.q_proj.lora_b (True), loop_core.3.self_attn.k_proj.pass_delta (True), loop_core.0.mixer.mix_a (False), loop_coda.1.self_attn.q_proj.weight (False - trunk weight sharing a coda slot prefix), blk.0.attn_q.weight (False), nextn head names (False) | Create: tools/loopedqwen-convert/tests/test_no_loop_lora.py | `python3 -m pytest tools/loopedqwen-convert/tests/test_no_loop_lora.py -q` | helper undefined => ImportError/AttributeError | all rows green | Given a tensor name; When classified; Then lora families are True and everything else False |
| T2 | Wire the flag: `--no-loop-lora` argparse flag; when set, the write loop skips exactly the T1-True names and logs a one-line count (`stripped loop lora: N tensors`) | Modify: tools/loopedqwen-convert/convert_looped_qwen35.py | `python3 -m pytest tools/loopedqwen-convert/tests/test_no_loop_lora.py -q` (plus a flag-parsing smoke: `python3 convert_looped_qwen35.py --help` shows the flag) | flag absent => argparse rejects | flag present, strip count logged | Given --no-loop-lora; When conversion runs; Then no lora-family tensor reaches the GGUF and all other tensors do |
| T3 | Integration mini-test (uses the tiny fixture): convert the tiny looped GGUF with and without the flag; assert (a) stripped file has zero `*.lora_a`/`*.lora_b` names, (b) trunk + mixer + nextn tensor counts identical, (c) check_head.py passes on the stripped file | Modify: tools/loopedqwen-convert/tests/test_no_loop_lora.py | `python3 -m pytest tools/loopedqwen-convert/tests/test_no_loop_lora.py -q` (T3 case marked slow but still default-run; fixture is tiny) | flag missing => (a) fails (lora present) | stripped file clean, head check passes | Given the tiny fixture; When converted both ways; Then only lora families differ and check_head passes on both |

## Self-Verification Checklist

- [ ] All three tasks implemented; pytest green
- [ ] Strip set matches the loader census exactly (no mixer/workspace
      tensors removed; no lora sibling left behind)
- [ ] `--help` shows the flag; count log line present
- [ ] check_head.py PASSes on the stripped tiny fixture
- [ ] No engine file touched; no debug artifacts

**DO NOT COMMIT.** The orchestrator handles git after review.

## Completion Report Format

1. **Files touched:** converter + test file paths
2. **Verify command + output:** pytest -q last 20 lines
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Strip classifier covers the census shapes incl. pass_delta/rem_delta
- [ ] No over-stripping (mixer/workspace/nextn names verified False)
- [ ] Flag wired through argparse + write loop with count log
- [ ] No scope creep; no debug artifacts

Output: APPROVED or specific gaps.

## Notes

- The GGUF KV keys that describe loop structure (loop.count etc.) MUST NOT
  be removed - the loader needs them to size the graph; only tensors go.
- If the loader census later gains families, this classifier must follow;
  leave a comment in the classifier pointing at load_proj_lora.
