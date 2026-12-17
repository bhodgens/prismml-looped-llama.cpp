## Goal

Quality arm ws72: 2x2 depth ladder x thinking mode on the ws63 medium-40 LiveCodeBench cell, to answer: does the loop-depth benefit survive (or require) non-thinking mode, and is the non-thinking population the routable one for dynamic-T (see the dynamic-depth issue revisit condition).

## Arms (4 cells, same harness as ws63 lcb-harness-v2, greedy, 8192 cap, seed 42)

| Cell | Loop T | Thinking | Note |
|---|---|---|---|
| W1 | T=1 | think on | baseline ~ X1-equivalent (LoRA on for comparability with X2/X3) |
| W2 | T=3 | think on | ~ X2 replica (cross-check the v2 numbers) |
| W3 | T=1 | think off | non-thinking short answers; cap hits expected to vanish |
| W4 | T=3 | think off | the pure "does depth help when CoT is off" cell |

Record per cell: passes, per_q outcomes, n_prompt/n_gen from server logs (the ws63 replay showed these are recoverable and align 1:1 with qid order), total wall.

## Thinking toggle - VERIFIED at HEAD (818a39c10)

The server DOES support per-request thinking control:
- `chat_template_kwargs` is merged from the request body in `tools/server/server-common.cpp:1479`.
- `enable_thinking: true|false` is parsed as a documented per-request override (`server-common.cpp:1486-1492`; wrong type throws).
- Additionally OAI-style `reasoning_effort: "none"` sets `enable_thinking=false` (`server-common.cpp:1496-1500`).
So think/nothink arms need no code and no server restart per request - the harness sends `{"chat_template_kwargs": {"enable_thinking": false}}` for W3/W4. One server per T (T is process-wide via `LLAMA_LOOPED_PASSES`, qwen35-looped graph build reads it per build).

## Blocked on

- **borg HIP contention**: kvq-orch store-lane holds the one-HIP-process slot (CA-12 rule; see GPU-own.log board, issue "Cross-session GPU coordination via GPU-own.log"). W-cells that want borg must wait for OUT lines.
- **socrates GPU contention**: ws73 runs GPU work there now; GPU0 also has had foreign tenants. Do not start until the board shows the intended device free, and append IN/OUT per protocol.

## Run plan (close-to-run when GPU frees)

1. Claim device in GPU-own.log (IN line with pid).
2. Serve llama-server per T with the looped GGUF + LoRA (ws63 recipe unchanged), `LLAMA_LOOPED_PASSES={1,3}`.
3. Run W1..W4 with the ws63 harness; think-off via chat_template_kwargs.
4. Emit `ws72-W*-v2.json` in the same schema so the router-replay script re-runs over 8 arms total (T x think cross-product) - the key output is whether oracle routing gain grows when half the arms are cheap non-thinking.
5. OUT line on completion.

Est. runtime: ws63 cells each ran single-slot ~60 min class on the V100; 4 cells ~ one GPU-day, sequential (one llama-server at a time to keep KV budgets honest).
