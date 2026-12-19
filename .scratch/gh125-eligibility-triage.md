# gh #125 triage: kvq(loopres) store never engages on llama-cli

Tree the fixture ran: plan/loopres @ b14aa69572 (build d11cb2e9 + b14aa695).
Current branch tip looped-qwen35 (6f20a5451e) has NO loopres wiring at all
(--kvq-loopres exists only on plan/loopres), so all line numbers below are
b14aa695 unless noted.

## The refusing gate (file:line)

`src/llama-graph.cpp:134-136` in `llama_graph_kvq_eligible()`:

```c
134:    // CPU serves the reference forward in tests only, never llama runtime
135:    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
136:        return false;   // <-- NO LLAMA_LOG_WARN: the one silent arm
```

Caller that surfaces the generic refusal:
`src/llama-context.cpp:827-836` (`kvq_store_init()`):

```c
827:    ggml_tensor * k0 = kv->get_k_storage(... kv->get_layer_ids()[0]); // first cache layer
833:    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(k0->buffer));
834:    if (!llama_graph_kvq_eligible(cparams, model.hparams, dev)) {
835:        LLAMA_LOG_WARN("... kvq: refused (eligibility: tier/device/head/seq/passes/FA), staying dense");
```

## Why silent (the 'zero instrumented lines' symptom)

At b14aa695 every other refusal arm in `llama_graph_kvq_eligible()` carries an
LLAMA_LOG_WARN (enabled :81-83, tier :87-89, env :93-95, FA :98-100, causal
:103-105, n_seq_max :109-111, pass gate :121-124, head_dim :128-130). Only the
dev arm (:134-136) and the trailing `ggml_backend_dev_supports_kvq_attn()` arm
(:139-141) return bare. On a 3090 (sm_86, FA on) `supports_kvq_attn` is TRUE,
so the firing arm is :135 with `dev == nullptr` -- and that arm logs nothing.

Why dev is null for the loopres config: `kvq_store_init()` probes
`get_layer_ids()[0]` -- the FIRST attention-cache layer (llama-kv-cache.cpp:1427,
returns `layers[0].il` first). The fixture model is a 114-layer hybrid; at
`-ngl 99` the offload start is layer 16, so the early attention layers
(layers 3/7/11/15, ~51 MiB of KV) stay CPU-resident. That layer's K storage
lives in a CPU buffer whose buft device is NULL -> `dev = nullptr` -> the
bare :136 return -> only the caller's generic warn prints.

Dead suspects (confirmed): T>=2 pass gate fires TRUE at store init because
cparams.loop_passes is still 1 when kvq_store_init() runs
(llama-context.cpp:627 runs before the looped graph ctor overwrites it), and
`llama_kvq_loopres_allows_passes(2, 1)` is TRUE by the `passes<=1` branch.
Tier/FA/causal/seq/head_dim all pass for the fixture. The eligibility
predicate itself is correct; the caller's device probe is the defect.

## One-line fix (already landed on plan/loopres)

1. Add the missing warn at llama-graph.cpp:135 printing `dev` -- commit
   7a4b36598c ("warn at the refusal point + the two silent dev arms").
   Diagnostic run then shows: `kvq eligibility: dev null or CPU (dev=(null))`.
2. Root fix: probe the first GPU-resident K storage instead of blind
   layer_ids[0] -- commit 030c2eb8c6 (llama-context.cpp:833-854 on
   plan/loopres: loop over layer_ids, pick first non-CPU buft device; explicit
   "no GPU-resident attention layer to pack, staying dense (raise -ngl)" warn).

Follow-on chain (already committed, per the issue thread): 4ef3f4f877 feeds the
looped slot geometry to the store ctor; 40c3b05d4e fixes the reserved
op_params[15] assert in ggml_kvq_attn. Full engagement verified at -ngl 999.

## Minimal repro

```
llama-cli -m bonsai-looped-f32-mtpfixed.gguf -ngl 99 -fa on -c 8192 \
  --kvq --kvq-tier vram --kvq-loopres 1,2 -sm none --temp 0 -n 4
-> W kvq_store_init: kvq: refused (eligibility: tier/device/head/seq/passes/FA), staying dense
   (no per-arm warn: the dev arm at llama-graph.cpp:135 is uninstrumented)
```

Rerun with `-ngl 999` -> eligibility passes (dev = CUDA0 from a GPU-resident
K storage), store engages. Or add the :135 warn (7a4b36598c) and the refusal
names itself in one run.

## Note

The owner's first comment on #125 already reports this exact chain
(7a4b36598c / 030c2eb8c6 / 4ef3f4f877 / 40c3b05d4e) with a diagnostic run.
This triage independently confirms it from source; remaining open blockers on
#125 are the multi-page kvq-ring decode hang (32K/128K band cells), not
eligibility.
