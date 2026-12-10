# WS82 hard-tier ladder - prep report (NOT LAUNCHED)
Prepped: 2026-12-09 ~20:30 UTC-7 | Host: socrates | Binary target: cb8e20715 (posmask-eval build)
Model: looped-omega0-vendorhead.gguf, LoRA-live. Tier: hard40 (unsaturated, closes "is +5 the floor or the ceiling?").

## Status: PREP ONLY - gate does NOT pass now
ws79 chain is LIVE on GPU0 (pid 1858740, arm C8192 running since 20:10; GPU0 16.7GB used).
Board shows looping-ws79h IN (19:11) and looping-ws79 (lane) IN (19:16), no OUT lines yet.
Expected clear: ws79 DONE ~03:00-04:30 socrates time (per ws79 launch report ETA ~06:00-08:00 socrates-time per brief).

## Deliverables (all staged, verified)
| artifact | path | sha256 |
|---|---|---|
| hard40.json | socrates:~/llm-benchmarks/scripts/lcb-harness/hard40.json | 887232a5...76918f |
| prompts | socrates:~/ws82-prompts/lcb_msgs_hard40.json | 7dca1544...d89526 |
| cell script | socrates:~/llm-benchmarks/scripts/ws82_cell.py | f30db92c...21df0e |
| chain script | socrates:~/llm-benchmarks/scripts/ws82_chain.sh | 3402134f...b258622a |
| selector | socrates:~/llm-benchmarks/scripts/lcb-harness/select_hard40.py (+ Mac scratch copy) | - |
Mac scratch mirror: /Users/caimlas/git/prismml-looped-llama.cpp/.scratch/hard40/{hard40.json,ws82_cell.py,ws82_chain.sh,select_hard40.py}

### hard40 selection (deterministic, medium40 convention)
- Rule: release_latest @381aa0b -> difficulty==hard -> drop 0-test -> sort (contest_date, question_id) -> idx int(k*pool/40), k 0..39.
- pool=350, picked=40, sha256_of_picked_list=**50ad4904b709a716f30217474b9b26b8172c93b8729fff8f34c39738f22df578**
- date spread 2023-05-13 -> 2025-03-29; **overlap with medium40 qids = 0** (clean tier).
- Reproducibility proven: re-ran selector into /tmp, byte-identical except `date` field + auto-detected
  git HEAD (working tree sits at 5d1f9a1e with 3 runner files locally modified); the dataset itself is the
  pinned hf-cache release_latest (loaded 1055 problems, same as medium run). `dataset_commit` field in the
  delivered hard40.json is pinned to 381aa0b93cc71119741f5ece970fc19e27c5b076 to match the medium40 convention.
- Prompts dumped via ws63_dump_msgs.py pattern (must run from ~/git/LiveCodeBench cwd - func.json few-shot
  path is relative); 40/40 msgs, all qids present (cell asserts parity).

### Cell script (ws82_cell.py = ws79h_cell.py clone)
- 24576 max_tokens wall always (hard tier = long thinks), -c 32768, budget knob --reasoning-budget N.
- hard40 qids + ws82-prompts; tag/dir ws82, results ~/llm-benchmarks/results/ws82.
- Proofs identical ws72 pattern: exact "loop lora: core=96 coda=72 gated=yes disabled_env=0" activation line,
  budget echo (CMD + BUDGET line in .proof, BUDGET-PROOF first-cell log), think-off VOID scan per cell.
- Added: `--dry-run` (no GPU), `WS82_HEALTH_WAIT` env, `WS82_BIN` env (test-only).

### Chain script (ws82_chain.sh) - arm order carries the unsaturation check
Gate at top (poll 5min x240 = 20h cap, never kills):
1. binary == cb8e20715;
2. board gate via `ssh caimlas@10.9.8.199 cat .../GPU-own.log` (verified working from socrates):
   requires **looping-ws79h OUT line AND looping-ws79 (lane) OUT line**; Mac-ssh-fail fallback =
   on-host ws79 chain.out "CHAIN DONE" + ws79*/ws79h* procs clear;
3. no live ws79_cell/ws79h_cell procs; GPU0 used<9000MiB; load<12; no foreign build/bin/llama-server.

Arms (serial, seed 42, T=1 ports 46820-2, T=3 ports 46823-4):
| arm | passes | think | budget | purpose |
|---|---|---|---|---|
| **F1-T1-thinkon** | 1 | on | -1 (free) | **unsaturation probe FIRST** |
| F2-T1-b4096 | 1 | on | 4096 | budget-vs-free on hard |
| F3-T1-thinkoff | 1 | off | -1 | no-think floor |
| F4-T3-thinkon | 3 | on | -1 | looping depth x hard (free) |
| F5-T3-thinkoff | 3 | off | -1 | looping depth x hard (no-think) |

After F1 grades (lcb_grade pass_count):
- pass >= 36/40 -> "TIER SATURATED" logged, chain exits 2 (owner switches to hard+ contest subset);
- 25 <= pass <= 35 -> in expected band, ladder proceeds;
- pass < 24 -> logged as harder-than-expected, still proceeds (ladder valid).
Arm failure non-fatal (rest continue); graded arms skipped on restart (idempotent).

## Dry-run / refusal verification (all executed, no GPU touched)
- `python3 -m py_compile` + `bash -n` on both scripts (local and remote): OK.
- `ws82_cell.py --help` -> usage line, rc=2. OK.
- `ws82_cell.py 46899 DRYSMOKE 1 on -1 0 --dry-run` -> `DRYRUN OK port=46899 ... qids=40 msgs=40 bin=OK model=OK`. OK.
- No-server test: `WS82_BIN=/bin/sleep WS82_HEALTH_WAIT=8 python3 ws82_cell.py 46899 REFUSAL 1 on -1 0`
  -> clean `RuntimeError: server never came up`, rc=1 after ~8s, no partial result files, no orphan procs. OK.

## FIRE (when board shows both OUT lines)
```
ssh socrates 'mkdir -p ~/llm-benchmarks/results/ws82 && cd ~/llm-benchmarks/scripts && nohup setsid bash ws82_chain.sh >> ~/llm-benchmarks/results/ws82/chain.out 2>&1 &'
```
Note: ws82_chain.sh must run from any cwd (uses absolute paths; `~` expanded internally). Results dir is
created by the chain. Board line to append at fire time:
```
<UTC> | socrates | GPU0 | looping-ws82 (lane) | <chain pid> ws82_chain.sh | IN | hard40 ladder F1-F5 (T1 free/b4096/off + T3 free/off) @cb8e20715, ports 46820-24, unsaturation gate on F1 (stop if >=36/40); never kills foreign; OUT at chain DONE.
```
And OUT at `CHAIN DONE` in ~/llm-benchmarks/results/ws82/chain.out.

## Cronless trigger (optional, for a later lane/orchestrator)
Lane reads /Users/caimlas/git/prismml-looped-llama.cpp/GPU-own.log (Mac path - you run on the Mac);
when both `looping-ws79h ... | OUT` and `looping-ws79 (lane) ... | OUT` appear AND socrates has
`tail -1 ~/llm-benchmarks/results/ws79/chain.out` = CHAIN DONE and `pgrep -f 'ws79_cell|ws79h_cell'` empty,
run the FIRE one-liner above. (The chain re-gates all of this itself; the trigger only avoids idle parked chains.)

## Collection (ws79 pattern)
```
ssh socrates 'tail -30 ~/llm-benchmarks/results/ws82/chain.out'
ssh socrates 'for f in ~/llm-benchmarks/results/ws82/ws82-*-v2.json; do [ -f "$f" ] && cat "$f"; done' > /Users/caimlas/ws82/graded_all.json
ssh socrates 'cat ~/llm-benchmarks/results/ws82/ws82-*.proof'
scp 'socrates:~/llm-benchmarks/results/ws82/ws82-*-raw.jsonl' /Users/caimlas/ws82/
```
Sanity: every .proof shows --reasoning-budget echo (F2) + the loop-lora activation line; F3/F5 have zero
think tokens (VOID scan would have failed the arm); finish=length cells only plausible on free arms.

## Rules honored
No GPU touching during prep (CPU-only ssh cat/python runs); no procs killed; borg untouched; no commits
(all files in ~/llm-benchmarks/scripts + lcb-harness + Mac .scratch/hard40, untracked); chain NOT launched.
