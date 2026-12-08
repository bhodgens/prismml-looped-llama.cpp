#!/usr/bin/env python3
"""Fix19 numeric fixture: rewrite the loop LoRA families of the tiny looped
GGUF with deterministic NONZERO values so application is observable in the
greedy decode (zero adapters are numerically identity; nonzero ones move the
logits exactly where #19's hooks run).

Writes nonzero lora_a/lora_b/pass_delta/rem_delta for every core slot family
(module segment follows the slot type: linear_attn.* on GDN slots, self_attn.*
on attention slots, mlp.* on every slot) and nonzero lora_a/lora_b for every
coda slot family. All base (blk./token_embd/...) tensors are copied verbatim.

ggml ne order = reversed numpy dims: lora_a ne [d_in, rank] -> numpy (rank,
d_in); lora_b ne [rank, d_out] -> numpy (d_out, rank); pass/rem_delta ne
[rank, n_slots] -> numpy (n_slots, rank). Each override's numpy shape is
asserted against the existing tensor's gguf shape, so this script can only
rewrite values, never orientations.

Usage: patch_nonzero_lora.py IN.gguf OUT.gguf [--no-lora]

--no-lora: write only the mixer overrides (delta_kappa/dkappa_*), keeping every
LoRA family at zero - the kill-switch reference fixture (nonzero mixer + zero
LoRA must equal a nonzero everything run under LLAMA_LOOPED_DISABLE_LORA=1).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402

N_PHYS = 8
CORE_START = 2
CORE_END = 6
N_EMBD = 64
N_HEAD = 8
N_HEAD_KV = 2
N_FF = 128
N_EMBD_HEAD = 8
SSM_D_STATE = 16   # keep in sync with make_tiny_gguf.py (issue #29: CUDA GDN S_v dispatch)
SSM_N_GROUP = 2
SSM_DT_RANK = 4
R = 16
FULL_ATTN_INTERVAL = 4


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    no_lora = "--no-lora" in sys.argv[3:]
    src, dst = Path(argv[0]), Path(argv[1])
    rd = GGUFReader(str(src))
    arch = "qwen35_looped"
    K = arch
    ww = GGUFWriter(str(dst), arch=arch)
    for name, field in rd.fields.items():
        if name.startswith("GGUF.") or name in ("general.architecture",):
            continue
        val = field.contents()
        t = field.types[0]
        m = {GGUFValueType.UINT32: ww.add_uint32, GGUFValueType.INT32: ww.add_int32,
             GGUFValueType.FLOAT32: ww.add_float32, GGUFValueType.BOOL: ww.add_bool,
             GGUFValueType.STRING: ww.add_string, GGUFValueType.UINT8: lambda n, v: ww.add_uint8(n, [v]),
             GGUFValueType.UINT16: lambda n, v: ww.add_uint16(n, [v]),
             GGUFValueType.UINT64: ww.add_uint64, GGUFValueType.FLOAT64: ww.add_float64,
             GGUFValueType.INT8: lambda n, v: ww.add_int8(n, [v]),
             GGUFValueType.INT16: lambda n, v: ww.add_int16(n, [v]),
             GGUFValueType.INT64: ww.add_int64, GGUFValueType.ARRAY: ww.add_array}
        m[t](name, val)

    rng = np.random.default_rng(1234)
    tensors = {t.name: t for t in rd.tensors}
    rec = [1 if (i + 1) % FULL_ATTN_INTERVAL != 0 else 0 for i in range(N_PHYS)]

    q_dim = N_EMBD_HEAD * N_HEAD * 2
    kv_dim = N_EMBD_HEAD * N_HEAD_KV
    key_dim = SSM_D_STATE * SSM_N_GROUP
    val_dim = SSM_D_STATE * SSM_DT_RANK

    def w(shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    overrides = {}

    def put(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if name not in tensors:
            raise SystemExit(f"override tensor missing from fixture: {name}")
        # tensors[name].shape is the gguf ne list; numpy layout is reversed
        want = tuple(int(x) for x in tensors[name].shape)[::-1]
        if arr.shape != want:
            raise SystemExit(f"override {name} numpy shape {arr.shape} != fixture layout {want}")
        overrides[name] = arr

    # nonzero core LoRA on EVERY core slot, with nonzero pass/rem deltas so
    # pass-gating (p_idx/rem_idx row selection) is observable
    for i in range(CORE_END - CORE_START):
        phys = CORE_START + i
        if rec[phys]:
            groups = [("linear_attn", [("in_proj_a", N_EMBD, SSM_DT_RANK),
                                       ("in_proj_b", N_EMBD, SSM_DT_RANK),
                                       ("in_proj_qkv", N_EMBD, key_dim * 2 + val_dim),
                                       ("out_proj", val_dim, N_EMBD)])]
        else:
            groups = [("self_attn", [("q_proj", N_EMBD, q_dim),
                                     ("k_proj", N_EMBD, kv_dim),
                                     ("v_proj", N_EMBD, kv_dim),
                                     ("o_proj", q_dim // 2, N_EMBD)])]
        groups.append(("mlp", [("up_proj", N_EMBD, N_FF), ("down_proj", N_FF, N_EMBD)]))
        for mod, projs in groups:
            for proj, d_in, d_out in projs:
                base = f"loop_core.{i}.layer.{mod}.{proj}."
                # draw in the same order as full mode so both fixtures share
                # identical mixer values; --no-lora just drops the lora writes
                la, lb = w((R, d_in)), w((d_out, R))
                pd, rd = w((3, R), 0.10), w((3, R), 0.10)
                if no_lora:
                    continue
                put(base + "lora_a", la)
                put(base + "lora_b", lb)
                put(base + "pass_delta", pd)
                put(base + "rem_delta", rd)
        # mixer: delta_kappa nonzero to keep the mixer path observable; gamma zero
        p = f"loop_core.{i}.mixer."
        put(p + "delta_kappa", w((N_EMBD,), 0.03))
        put(p + "dkappa_pass", w((3, N_EMBD), 0.02))
        put(p + "dkappa_rem", w((3, N_EMBD), 0.02))

    # nonzero coda lora (coda_lora_layers=2 in the tiny fixture, mlp families)
    for j in range(2):
        for proj, d_in, d_out in (("up_proj", N_EMBD, N_FF), ("down_proj", N_FF, N_EMBD)):
            base = f"loop_coda.{j}.mlp.{proj}."
            la, lb = w((R, d_in)), w((d_out, R))
            if no_lora:
                continue
            put(base + "lora_a", la)
            put(base + "lora_b", lb)

    # write all tensors in file order, F32, copies verbatim unless overridden
    for name, t in tensors.items():
        if t.data.dtype != np.float32:
            raise SystemExit(f"fixture tensor {name} not F32: {t.data.dtype}")
        arr = overrides.get(name, np.ascontiguousarray(t.data))
        ww.add_tensor(name, arr)
    ww.write_header_to_file()
    ww.write_kv_data_to_file()
    ww.write_tensors_to_file()
    ww.close()
    print(f"wrote {dst} ({dst.stat().st_size} bytes), {len(overrides)} overlays")


if __name__ == "__main__":
    main()
