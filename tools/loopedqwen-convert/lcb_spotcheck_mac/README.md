# LCB v6 five-problem spot check on the Metal build

Reproduces the socrates quality spot check (`llm-benchmarks/scripts/lcb_spotcheck_looped_v3.sh`)
against a local `llama-server`, so the T=1/2/3 pass counts can be measured on Apple
Silicon without the V100 host.

Same everything as the reference harness: the first five `release_latest` problems
(`1873_A`, `1873_B`, `1873_D`, `1883_B`, `1883_C`), `LMStyle.OpenAIChat` prompt from
`lcb_runner.prompts.format_prompt_generation`, greedy decoding at `max_tokens 2048`,
`--jinja --reasoning-format deepseek`, code extraction and pass@1 from `lcb_runner`.

## Requirements

- `llama-server` from `build-looped` (Metal), i.e. `cmake --build build-looped --target llama-server`
- a LiveCodeBench checkout (only `lcb_runner` is used, no install) at `/Users/caimlas/wk/lcb-repo`
- the release shards `test*.jsonl` from `livecodebench/code_generation_lite` in
  `/Users/caimlas/wk/lcb_data` (the five problems live in `test.jsonl`)

`run_lcb5.py` stubs `datasets`/`anthropic` before importing `lcb_runner`, because neither is
installed here; `attribute.py` re-scores saved code and writes per-problem verdicts from
`metrics["detail"]["pass@1"]` (the aggregate alone cannot tell you which problem failed).

## Run

```sh
./run_matrix.sh /path/to/model-f32.gguf tag "1 2 3"
python attribute.py "$PWD/out/tag_T1.json" "$PWD/out/tag_T2.json" "$PWD/out/tag_T3.json"
```

`run_matrix.sh` starts the server per T with `LLAMA_LOOPED_PASSES=$T -v` and greps
`graph: looped graph passes = T` from the server log, so the pass count is evidence, not
assumption.

## Notes

- The overlay must be exported with `--dtype f32`. An f16 overlay aborts at T>=2 on Metal:
  `binary_op: unsupported types: dst: f32, src0: f32, src1: f16` (rms_match div).
- The five-problem set saturates on this model: three problems spend the whole 2048-token
  budget in the reasoning channel and never emit a fenced block at any T, so the score only
  reflects the two easy problems.
