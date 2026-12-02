# Looped Qwen3.5 Forward-Pass Reference Spec

Machine-checkable spec of the LoopedQwen looped forward pass, extracted from the
reference repo `jasontitus/loopedqwen` (branch `main`). Canonical math lives in
`vllm_looped_qwen38/` (Python, vLLM plugin); `plugins/looped_qwen38/` (Zig,
mlx-serve plugin) is the cross-check; the training-side reference is the
top-level `looped_qwen38.py` (MLX). Line numbers refer to that repo state as
fetched on 2026-11-30.

Frozen adapter facts (v3.1 `ckpt_200.json` loop_config, verified):
core_start=24, core_end=40, max_passes=8, T_max=4, num_passes (trained T)=4,
mode=gated_workspace, mixer_rank=128, entry_rank=128, lora_rank=16,
lora_alpha=32.0, lora_targets='routing_and_out', coda_lora_rank=16,
coda_lora_layers=12, per_pass_conditioning=true, fp32_lora_eval=false.

Notation: `S` = hidden_size = 5120; `T` = num_passes at runtime;
`p` = extra-pass number, 1-based over extra passes (p = 1..T-1);
`anchor` (a.k.a. m_0 context input) = sum of prelude hidden + residual after
layer core_start-1; `m_prev` = message from pass p-1. `pass 0` is the frozen
core pass with no adapters and no mixer (see Section 3).

---

## 1. Workspace Entry Gate

Applies once per extra pass p >= 1, before the pass-1..T-1 core layer stack.
Inputs: `anchor` (5120), `s_prev` = m_prev (5120). All math in FP32, cast back
to the input dtype at the end.

```
ns     = StandardRMSNorm(norm_s.weight, eps=1e-5)(s_prev.float())
na     = StandardRMSNorm(norm_a.weight, eps=1e-5)(anchor.float())
s_hat  = rms_match(ns, anchor.float(), eps=1e-6)        # per-token RMS of ns scaled to RMS(anchor)
cat    = concat([ns, na], dim=-1)                       # [S, 2S]; STATE FIRST, anchor SECOND
delta  = (cat @ entry_a^T) @ entry_b^T                  # [S, 2S] @ [2S, R] @ [R, S] -> [S, S]
gs_eff = tanh(g_state_base + g_state_pass[p_idx] + g_state_rem[rem_idx])
gm_eff = g_mix_base + g_mix_pass[p_idx] + g_mix_rem[rem_idx]
out    = anchor.float() + gs_eff * (s_hat - anchor.float()) + gm_eff * delta
```

Citations:

- `ns` / `na` norms, eps 1e-5:
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:319-320` (PreFoldedWorkspaceEntry.forward);
  Zig cross-check `plugins/looped_qwen38/plugin.zig:668-669`.
- `s_hat = rms_match(ns, af)`:
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:321`; docstring form
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:253-257`; training reference
  `looped_qwen38.py:472`.
- Concat order `[ns, na]` (state first, anchor second):
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:322`
  (`cat = torch.cat([ns, na], dim=-1)`); training reference `looped_qwen38.py:474`
  (`mx.concatenate([ns, na], axis=-1)`); Zig `plugins/looped_qwen38/plugin.zig:677`.
  T5 pinned: the FIRST half of the 10240-wide concat axis (columns 0..5119 of
  `entry_a`'s in-dim) multiplies `ns` (prev state); the SECOND half (columns
  5120..10239) multiplies `na` (anchor).
- Low-rank delta `(cat @ entry_a.T) @ entry_b.T`:
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:323`; shapes: ckpt
  `workspace_entry.entry_a` is `[128, 10240]` = `[R=entry_rank, 2*S]` and is
  loaded transposed to `entry_a_t [10240, 128]`
  (`vllm_looped_qwen38/vllm_looped_qwen38/layers.py:264, 289`);
  `entry_b` is `[5120, 128]` = `[S, R]`, loaded as `entry_b_t [128, 5120]`
  (`vllm_looped_qwen38/vllm_looped_qwen38/layers.py:265, 290`).
- Gate assembly `gs_eff = tanh(base + pass[p_idx] + rem[rem_idx])`,
  `gm_eff = base + pass[p_idx] + rem[rem_idx]`:
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:279-294` (staging);
  applied in forward at `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:324`;
  training reference `looped_qwen38.py:477-491`.
- Output blend `out = af + gs_eff*(s_hat - af) + gm_eff*delta`:
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:324`;
  Zig `plugins/looped_qwen38/plugin.zig:680-683`.
- Zero-init tanh anchoring: at init `g_state_* = 0` and `g_mix_* = 0`, hence
  `gs_eff = tanh(0) = 0` and `gm_eff = 0`, so `out == anchor` bit-exactly while
  `(s_hat - anchor)` stays full-rank so gradients flow on step 0:
  `looped_qwen38.py:429-438` (docstring), `looped_qwen38.py:451-458` (zero
  init), tanh at `looped_qwen38.py:490`.
- Call site (per extra pass): `x = workspace_entries[p-1](anchor, m_prev)` in
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:983`;
  Zig `plugins/looped_qwen38/plugin.zig:813`.
- `rms_match(x, m)` definition (per-token): `x * (rms(m) / rms(x))` with
  eps=1e-6 inside the RMS square roots:
  `vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py:33-39` (rms_match_fp32).

The 4-stream HC variant (`HCPreFoldedWorkspaceEntry`, hyper-connections with
hc_count streams) is the same formula with per-stream grouped RMS norms; the
ckpt_200 family used here is the plain 1-stream `PreFoldedWorkspaceEntry`
(`vllm_looped_qwen38/vllm_looped_qwen38/layers.py:90-162` vs `:249-325`).

---

## 2. Cross-Pass Mixer

Applied at every core layer of every extra pass, BEFORE the layer: pass p
layer i computes `x = mixer_i(x, m_prev)` then runs the (shared-base, LoRA-wrapped)
decoder layer on `x`.

```
u      = StandardRMSNorm(norm.weight, eps=1e-5)(m_prev.float())   # normalizes m_prev only
delta  = (u @ mix_a^T) @ mix_b^T                                  # [S,R]=mix_a^T? see shapes below
g_eff  = gamma + gamma_pass[p_idx] + gamma_rem[rem_idx]           # F32 [S]
dk_eff = delta_kappa + dkappa_pass[p_idx] + dkappa_rem[rem_idx]   # F32 [S]
out    = x.float() + dk_eff * x.float() + g_eff * delta
```

- Formula and call site:
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:387-393` (PreFoldedCrossPassMixer.forward);
  loop at `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:986-987`
  (`x = pass_mixers[i](x, m_prev)` before each layer); Zig
  `plugins/looped_qwen38/plugin.zig:695-703`.
- `norm.weight` normalizes ONLY the mixer input `m_prev` (the low-rank message
  path); the residual stream `x` passes through unnormalized:
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:389-392`.
- Shapes: ckpt `core_steps.N.mixer.mix_a` is `[128, 5120]` = `[R=mixer_rank, S]`,
  loaded transposed to `mix_a_t [5120, 128]`;
  `mix_b` is `[5120, 128]` = `[S, R]`, loaded as `mix_b_t [128, 5120]`;
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:334-335, 360-361`.
- Gate folding (gamma/delta_kappa + pass/rem slots) at staging:
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:351-357`; training reference
  `looped_qwen38.py:527-540`. Zig folds `one_plus_dk = 1 + dk` once at load and
  computes `out = xf * one_plus_dk + g_eff * delta`, mathematically identical:
  `plugins/looped_qwen38/plugin.zig:1533-1547` and `:702`.
- `delta_kappa` is zero-initialized so the multiplicative term `(1 + dk)` starts
  as identity and decoupled weight decay never shrinks the stream toward zero:
  `looped_qwen38.py:495-500` (docstring), `looped_qwen38.py:511`.
- Same mixing weights (`core_steps.{i}.mixer.*`) are shared by all extra passes;
  only the pass/rem gate slots differ per pass (per-pass gate folding at
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:822-836`).

Effective layer equation per extra pass p, core layer i:

```
x        = workspace_entry(anchor, m_prev)            # once, at p
m_eff_i  = m_prev
x_i      = mixer_i(x, m_prev)                          # gamma/dkappa conditioned on (p, T-1-p)
h_i, r_i = shared_core_layer_{cs+i}(x_i)               # base weights shared with pass 0
x        = h_i + r_i
m_prev   = x                                           # after the last core layer of pass p
```

Cited: `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:978-1003`
(extra-pass loop), `:964-974` (frozen pass 0).

---

## 3. Pass-Conditioning Index Mapping

The adapter stores per-pass condition arrays with a leading dim of 7
(`g_mix_pass[7, S]`, `g_mix_rem[7, S]`, `g_state_pass[7, S]`,
`g_state_rem[7, S]`, `gamma_pass[7, S]`, `gamma_rem[7, S]`,
`dkappa_pass[7, S]`, `dkappa_rem[7, S]`, `pass_delta[7, 16]`,
`rem_delta[7, 16]`). 7 slots = max_passes(8) - 1 extra passes.

Mapping (exact, from the runtime staging loop):

```
for p in 1 .. T-1:                    # extra passes
    p_idx    = p - 1                  # pass slot: 0-based extra-pass index
    rem_idx  = T - 1 - p              # remaining-pass slot: counts DOWN to 0 at the last pass
    slot_i   = clamp(p_idx,   0, max_slot)
    slot_r   = clamp(rem_idx, 0, max_slot)
    max_slot = T_max - 2 = 2          # when t_max=4 is configured; None otherwise
```

- p_idx/rem_idx computation:
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:806-808`;
  training reference `looped_qwen38.py:1246-1247`; Zig
  `plugins/looped_qwen38/plugin.zig:1494-1495` (`rem_idx = n_extra - 1 - p_idx`).
- Clamping helper `_clamp_slot(idx, n_slots, max_slot)`:
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:22-26`;
  max_slot derivation from `t_max`/`clamp_pass_idx`:
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:133-142`
  (`max_slot = max(0, t_max - 2)` when `t_max >= 2`, else None). With T_max=4
  this caps both slots at 2, so passes p >= 3 reuse slot 2 for `pass` and the
  early passes clamp `rem` symmetrically.
- What pass 0 reads: NOTHING. Pass 0 is the frozen core
  (layers core_start..core_end-1) with no LoRA, no mixer, no workspace entry;
  the adapters are only engaged from p=1:
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:964-966`
  (comment "Frozen pass-0 core ... (no LoRA, no mixer)") and `:979` (extra
  passes start at p=1). Equivalently, pass 0's conditioning is the identity:
  with zero-init adapters the pass-1 entry gate output equals `anchor` anyway
  (Section 1 zero-init semantics).
- p >= 1 examples (T=4, T_max=4, so max_slot=2): p=1 -> (p_idx 0, rem_idx 2);
  p=2 -> (1, 1); p=3 -> (2, 0); (p=4 would clamp pass slot to 2).

---

## 4. LoopCD-Hidden

Applied once, after the last extra pass and before the coda stack (between the
core and layers core_end..63). Zero extra FLOPs/KV.

```
m_ref     = (loop_cd_ref == "first") ? m_0 : m_penult    # m_penult = m_{T-2}
omega_eff = cd_omega_buf * cd_thinking_buf               # 0.0 when thinking is off
delta     = m_prev.float() - m_ref.float()               # (outlier-guarded, see below)
h_cd      = m_prev.float() + omega_eff * delta
h_cd      = rms_match(h_cd, m_prev.float(), eps=1e-6)    # rms_match_enabled default true
out       = h_cd.to(input_dtype)
```

- Reference selection:
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:1006`
  (`m_ref = m0 if loop_cd_ref == "first" else m_penult`); m_penult is set to
  the previous pass output inside the extra-pass loop (`:980`), so with
  ref="prev" and T passes, m_ref = m_{T-2}. Training reference
  `looped_qwen38.py:1306` (`ref = core_outs[0] if "first" else core_outs[-2]`).
- Extrapolation `h_cd = mf + omega*(mf - rf)`:
  `vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py:295-296`;
  training reference `looped_qwen38.py:1309`; Zig
  `plugins/looped_qwen38/plugin.zig:735`.
- rms_match after extrapolation (h_cd rescaled to the RMS of m_prev per token):
  `vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py:297-299`
  (`h_cd = rms_match_fp32(h_cd, mf)`) with the definition at
  `vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py:33-39`;
  training reference `looped_qwen38.py:1310-1311`; Zig
  `plugins/looped_qwen38/plugin.zig:736-741`.
- Thinking gate: `cd_thinking_buf` is filled with 0.0 when thinking is off,
  making `omega_eff = omega * 0 = 0` and the extrapolation a no-op
  (`vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:925-931`
  set_loop_cd_thinking, `:1022` / `:1035` omega_eff multiply). The guard
  short-circuits on omega == 0 or thinking == False and returns m_prev
  unchanged: `vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py:274-280`.
  Engine toggle: `vllm_looped_qwen38/vllm_looped_qwen38/worker_ext.py:37-40`.
- Per-T presets (v3.1 ckpt_200, verified): T=2 -> omega=0.25, ref=first
  (m_0); T=3 -> omega=0.15, ref=prev (m_{T-2}); omega=0 whenever thinking is
  off. Code defaults agree in shape: default omega is `0.15 if T >= 3 else
  0.0` (`vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:256`;
  Zig `plugins/looped_qwen38/config.zig:287-288`) and default ref is "prev"
  (`...modeling_looped_qwen3_5.py:258`; Zig resolves ref_pass 1-indexed with
  default `num_passes - 1`: `plugins/looped_qwen38/config.zig:304`,
  documented at `:35`). The exact 0.25/ref-first values for T=2 come from the
  ckpt_200.json fields (`loop_cd_omega`, `loop_cd_ref`), read at
  `...modeling_looped_qwen3_5.py:251-258` and `:370-378`.
- Call site in the vLLM forward (applied via
  `outlier_guarded_loopcd_hidden`):
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:1037-1045`,
  positioned right before the coda loop at `:1047-1055`; Zig applies it after
  the extra-pass loop, before coda: `plugins/looped_qwen38/plugin.zig:842-852`.
- Outlier guard (default `loop_cd_outlier_thresh = 0.0`, i.e. disabled for
  ckpt_200): with thresh > 0, channels with |h| > thresh * rms(h) are excluded
  from the extrapolation delta and from the rms_match statistics:
  `vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py:42-60` (mask) and
  `:284-308` (masked delta + masked-RMS scaling). Default resolution:
  `...modeling_looped_qwen3_5.py:276-281`.
- Riccati rho guard (default 0.0, disabled for ckpt_200; Python-only, not in
  the Zig plugin): optional damping step for p >= 3 at
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:994-1002`.

---

## 5. LoRA Target Map ("routing_and_out")

`lora_targets = "routing_and_out"` resolves to the following per-layer-type
projection list (training-side definition; the vLLM plugin maps the same
logical projections onto vLLM's fused linears):

- GDN / linear-attention layers (`layer_type == "linear_attention"`):
  `in_proj_qkv`, `in_proj_b`, `in_proj_a`, `out_proj` ->
  `looped_qwen38.py:723-727`.
- Full-attention layers: `q_proj`, `k_proj`, `v_proj`, `o_proj` ->
  `looped_qwen38.py:734-738`.
- MLP (both layer types): `up_proj`, `down_proj` ->
  `looped_qwen38.py:744-746`.
  (Alternative mode "out_only" wraps only `out_proj` / `o_proj` / `down_proj`.)

vLLM fused-linear slice mapping (which physical projection each LoRA lands on,
and the exact output-column ranges):

- linear_attn `in_proj_qkv` -> `in_proj_qkvz` slice `[0, qkv_dim)` with
  `qkv_dim = key_dim + key_dim + val_dim = 2048 + 2048 + 6144 = 10240`; the
  fused layout is `[q, k, v, z]` and the LoRA covers q/k/v only, NOT z:
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:560-571`.
  This is why the ckpt carries `in_proj_qkv` LoRA tensors against a 12288-wide
  fused `in_proj_qkvz` (the 2048-wide z tail gets no delta).
- linear_attn `in_proj_b` -> `in_proj_ba` slice `[0, num_v_heads)` = `[0, 48)`;
  `in_proj_a` -> slice `[48, 96)`; layout `[b, a]`:
  `...modeling_looped_qwen3_5.py:573-583`.
- linear_attn `out_proj` -> full width `[0, S)`:
  `...modeling_looped_qwen3_5.py:585-589`.
- self_attn `q_proj` -> `qkv_proj` slice `[0, q_dim)` with
  `q_dim = num_attention_heads * head_dim * q_mult = 24 * 256 * 2 = 12288`
  (q_mult=2 because attn_output_gate is on); `k_proj` -> `[12288, 13312)`;
  `v_proj` -> `[13312, 14336)`; `o_proj` -> `[0, S)`:
  `...modeling_looped_qwen3_5.py:591-613`.
- MLP `up_proj` -> `gate_up_proj` slice `[inter, 2*inter)` (the "up" half);
  `down_proj` -> `[0, S)`:
  `...modeling_looped_qwen3_5.py:615-625`.

Which layers carry LoRA, and pass gating:

- Core LoRA (pass-gated): one adapter set per core step index i in
  `0..(core_end-core_start-1)`, key prefix `core_steps.{i}.layer`, attached to
  the shared-base extra-pass layer of every extra pass, with
  `(p_idx, rem_idx)` pass gating:
  `...modeling_looped_qwen3_5.py:837-851`.
- Coda LoRA (NOT pass-gated): layers `core_end .. core_end + coda_lora_layers - 1`
  (first 12 coda layers), key prefix `coda.{j}`, staged with
  `p_idx=None, rem_idx=None, per_pass=False`:
  `...modeling_looped_qwen3_5.py:855-874`; Zig
  `plugins/looped_qwen38/plugin.zig:1555-1558`.
- Pass gate formula (folded into the effective B matrix at load time):
  `scale = lora_alpha / rank = 32 / 16 = 2.0`;
  `gate = 1 + pass_delta[p_idx] + rem_delta[rem_idx]` (per rank channel);
  `b_eff = lora_b * (gate * scale)`; the delta is then
  `delta = (x @ lora_a^T) @ b_eff^T`:
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:645-667` (fold_lora_pair,
  gate at `:657-666`, scale at `:655`); Zig identical:
  `plugins/looped_qwen38/plugin.zig:1290-1307` (scale `:1292`, gate `:1305-1306`).
- Delta application (per output-column slice, FP32 eval optional behind
  fp32_lora_eval=false -> BF16 eval):
  `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:596-631` (fused sliced path
  at `:619-631`).

---

## 6. Per-Pass Cache Semantics

Every extra pass uses its OWN KV cache and GatedDeltaNet state slots; nothing
is reused across passes.

- vLLM plugin: each extra core pass layer gets a unique module prefix
  `{prefix}.loop_pass_{p}.layers.{lid}`, so vLLM's V1 Hybrid Cache Manager
  allocates independent FlashAttention KV cache AND FlashLinearAttention
  GatedDeltaNet conv1d/SSM state per pass p:
  `vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py:10-15`
  (module docstring) and `:700-715` (prefix construction with pass letter
  `chr(ord('a') + p)`).
- Total logical cache slots = prelude + T * core_len + coda
  (e.g. 24 + 2*16 + 24 = 80 slots at T=2, 96 at T=3):
  training-side `looped_qwen38.py:768-774` (make_loop_cache builds `T` fresh
  per-pass core cache groups), `:792-794` (cache_slots), `:796-811`
  (_split_cache); per-layer cache types: `ArraysCache(size=2)` (GDN state) for
  linear layers, `KVCache` for attention, `looped_qwen38.py:763-766`.
  Zig cross-check: `plugins/looped_qwen38/config.zig:89-92` (cacheLayers),
  `:73-82` (slot -> physical layer mapping: core slots wrap
  `core_start + ((slot - core_start) mod core_len)`), slot counts stated at
  `plugins/looped_qwen38/plugin.zig:10` ("80 slots for T=2, 96 for T=3").
- Base-weight sharing: extra passes share the pass-0 layer base weights by
  reference (zero duplication of LinearBase/conv1d/RMSNorm/A_log/dt_bias):
  `...modeling_looped_qwen3_5.py:5-9` (docstring), `:432-458`
  (_share_layer_base_modules), `:714`.
- Attention positions/mask on re-passes: the SAME `positions` tensor is passed
  to every pass (pass 0, extra passes, and coda all receive the identical
  `positions` argument):
  `...modeling_looped_qwen3_5.py:956-961` (prelude), `:967-972` (pass 0),
  `:988-992` (extra passes), `:1050-1055` (coda). Because each pass writes to
  its own cache slots, each pass re-attends the same token positions with a
  fresh causal mask over the full sequence within that pass; there is no
  cross-pass attention masking beyond the per-pass causal mask, and no
  position offset between passes. The linear/GDN layers get an analogous
  per-pass SSM mask over the same positions (training-side mask creation per
  pass group: `looped_qwen38.py:814-823` with per-pass `pass_caches` bound at
  `:1220-1224`).
- The GatedDeltaNet recurrent state and conv1d state therefore advance
  per-pass: pass p's GDN state starts from the pass-p slot (empty at the
  first token of the pass), not from pass p-1's final state; the cross-pass
  information flow happens exclusively through the hidden-state channel
  (workspace entry + mixers + LoopCD), not through the cache.

---

## Notes and Discovered Issues

- Offload sizing: loop expansion makes `n_layer_all` larger than the base block
  count (113 cache slots for the 27B ckpt family). Pass `-ngl` at or above that
  count (a large value such as 999 works); a smaller `-ngl` silently leaves the
  top loop slots on CPU and runs roughly 11x slower. The loader now warns with
  both numbers when `-ngl` is short.
- Python plugin vs Zig plugin: no mathematical disagreements found. The Zig
  plugin folds `(1 + delta_kappa_eff)` at load (`plugin.zig:1535`) instead of
  computing `x + dk*x` per step (`layers.py:392`); identical algebra. Zig
  LoopCD ref is tracked as a 1-indexed `loop_cd_ref_pass` (`config.zig:35-36`)
  vs the Python string `loop_cd_ref in {"prev","first"}`; semantics agree.
- Python-only extensions not present in the Zig plugin (both default to no-op
  for ckpt_200): outlier-guarded LoopCD (`loop_guards.py:42-60`) and the
  Riccati rho guard (`modeling_looped_qwen3_5.py:994-1002`). Port may treat
  both as compile-time disabled.
- The training reference `looped_qwen38.py:723-727` lists an `in_proj_qkvz`
  target name for linear layers in addition to `in_proj_qkv`; the ckpt_200
  tensor family and both inference plugins carry/attach only `in_proj_qkv`
  (q/k/v, z excluded). Treat `in_proj_qkvz` in the training list as a legacy
  alias; the authoritative port mapping is the vLLM slice table in Section 5.
- Effort-bucket / BPE token-count conditioning mentioned for v3.1 does not
  appear in the vLLM plugin forward path examined here (no reads of such
  fields in `modeling_looped_qwen3_5.py`). Port-scope: defer; nothing to
  implement for inference with fixed effort config.
- Runtime T is not bounded by max_passes in the vLLM plugin beyond env/config
  parsing (`VLLM_LOOPED_NUM_PASSES` default 3,
  `modeling_looped_qwen3_5.py:240-246`); the Zig plugin refuses T > 8
  (`config.zig:295`). The 7-slot arrays + `max_slot = T_max - 2` clamping are
  the authoritative guard for our T_max=4 target.
