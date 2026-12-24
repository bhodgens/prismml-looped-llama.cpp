#!/usr/bin/env python3
"""Attach the LoopedQwen3.5 loop overlay onto a qwen35 GGUF (contract C02-1).

Copies the base GGUF tensors byte-verbatim (never requantizes), adds the C1
loop metadata keys read from the ckpt json, renames the ckpt adapter tensors
to the C2 GGUF overlay names, and optionally merges the MTP sidecar tensors
under their existing nextn names.

Streamed write order (mirrors gguf_new_metadata.py): base tensors go first
via add_tensor_info + write_tensor_data, so the mmap-backed base data is
never copied or re-encoded.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import struct

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402

from safetensors import safe_open  # type: ignore


def load_safetensors(path):
    # BF16-safe: safetensors.numpy.load_file dies on bfloat16 (numpy has no
    # bfloat16 dtype). Read per-key; on BF16 keep a marker tuple and let the
    # consumer pull the raw 2-byte payload via load_bf16_raw().
    out = {}
    with safe_open(path, framework="numpy") as f:
        for key in sorted(f.keys()):
            try:
                out[key] = f.get_tensor(key)
            except TypeError:
                out[key] = ("__BF16__", key, path)
    return out


def load_bf16_raw(name, path):
    # safetensors little-endian layout: 8B n_hdr, json hdr, then data at
    # header.data_offsets; BF16 payload is a raw uint16 view (no numpy dtype)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        info = hdr[name]
        st, en = info["data_offsets"]
        f.seek(base + st)
        raw = f.read(en - st)
    arr = np.frombuffer(raw, dtype=np.uint16)  # bit-identical BF16 payload
    # keep the safetensors shape: its row-major flat order IS the ggml ne order
    # (gguf ne [in,out] flat == safetensors [out,in] row-major flat). Reshaping
    # to the reversed dims here used to hand a ne-ordered view to the .T below,
    # which then transposed every head matrix.
    return arr.reshape(info["shape"])

# C2 mapping (master C2): ckpt name prefix -> GGUF overlay prefix; the
# remainder of the ckpt name is kept unchanged.
PREFIX_MAP = (
    ("workspace_entry.", "loop_ws."),
    ("core_steps.", "loop_core."),
    ("coda.", "loop_coda."),
)

FAMILY_NAMES = ("loop_ws", "loop_core", "loop_coda")

# Loop lora families written by load_proj_lora in src/models/qwen35-looped.cpp:
# lora_a/lora_b under loop_core.* and loop_coda.* (with or without the legacy
# "layer." segment), plus the core-only pass_delta/rem_delta siblings. If the
# loader census gains families, this set must follow.
LOOP_LORA_SUFFIXES = ("lora_a", "lora_b", "pass_delta", "rem_delta")


def is_loop_lora_tensor(name):
    if name.startswith("loop_core.") or name.startswith("loop_coda."):
        return name.rpartition(".")[2] in LOOP_LORA_SUFFIXES
    return False

# LoopCD defaults stamped into a fresh GGUF. The adapter checkpoint carries no
# think_omega keys, so these values are what ships.
# Sweep on the ternary export (V100, 5 Codeforces, greedy, 4096 cap, shipped
# v3.1 adapter): T=2 omega 0.00 -> 3/5; 0.05 and 0.15 -> 2/5; 0.10 and 0.20 ->
# 3/5; 0.25 -> 1/5 with 70% more reasoning tokens. T=3 omega 0.00 -> 3/5 at
# 12764 reasoning tokens; 0.05 and 0.10 -> 0/5 total degeneration; 0.15..0.25
# -> 3/5. Zero is the only value with no failure mode at either depth and the
# cheapest healthy cell at T=3. The vendor card values (0.25 at T=2, 0.15 at
# T=3) were tuned on the 1.76-bit Bonsai trunk and are harmful on this one.
THINK_OMEGA_T2_DEFAULT = 0.0
THINK_OMEGA_T3_DEFAULT = 0.0


def c1_table(cfg, t_max):
    """C1 GGUF keys (master C1) with values taken from the ckpt json."""
    V = gguf.GGUFValueType
    return {
        "qwen35_looped.loop.start": (int(cfg["core_start"]), V.UINT32),
        "qwen35_looped.loop.end": (int(cfg["core_end"]), V.UINT32),
        "qwen35_looped.loop.count": (int(t_max), V.UINT32),
        "qwen35_looped.loop.max_passes": (int(cfg["max_passes"]), V.UINT32),
        "qwen35_looped.loop.mixer_rank": (int(cfg["mixer_rank"]), V.UINT32),
        "qwen35_looped.loop.entry_rank": (int(cfg["entry_rank"]), V.UINT32),
        "qwen35_looped.loop.lora_rank": (int(cfg["lora_rank"]), V.UINT32),
        "qwen35_looped.loop.lora_alpha": (float(cfg["lora_alpha"]), V.FLOAT32),
        "qwen35_looped.loop.lora_targets": (str(cfg["lora_targets"]), V.STRING),
        "qwen35_looped.loop.coda_lora_rank": (int(cfg["coda_lora_rank"]), V.UINT32),
        "qwen35_looped.loop.coda_lora_layers": (int(cfg["coda_lora_layers"]), V.UINT32),
        "qwen35_looped.loop.think_omega_t2": (float(cfg.get("think_omega_t2", THINK_OMEGA_T2_DEFAULT)), V.FLOAT32),
        "qwen35_looped.loop.think_omega_t3": (float(cfg.get("think_omega_t3", THINK_OMEGA_T3_DEFAULT)), V.FLOAT32),
        "qwen35_looped.loop.rms_match": (bool(cfg.get("rms_match", True)), V.BOOL),
    }


def c2_gguf_name(ckpt_name):
    for src, dst in PREFIX_MAP:
        if ckpt_name.startswith(src):
            return dst + ckpt_name[len(src):]
    return None


def check_finite(arr, name):
    bad = int(np.count_nonzero(~np.isfinite(arr)))
    if bad:
        sys.exit(f"error: overlay tensor {name} has {bad} non-finite values; refusing conversion")


def copy_base_kv(writer, reader, base_arch="qwen35"):
    """Copy base KVs into the output, rewriting '{base_arch}.*' keys to
    'qwen35_looped.*' (the loader resolves KV names against the arch string)."""
    prefix = base_arch + "."
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if val is None:
            continue
        name = field.name
        if name.startswith(prefix):
            name = "qwen35_looped." + name[len(prefix):]
        writer.add_key_value(name, val, val_type, sub_type=sub_type)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="base GGUF file (or HF:org/repo)")
    ap.add_argument("--ckpt", required=True, help="ckpt_200.safetensors")
    ap.add_argument("--ckpt-json", required=True, help="ckpt_200.json")
    ap.add_argument("--mtp", default=None, help="optional model-mtp.safetensors")
    ap.add_argument("--out", required=True, help="output GGUF")
    ap.add_argument("--dtype", choices=("f32", "f16"), default="f32",
                    help="overlay tensor storage dtype (default f32, per gate/C2 storage contract)")
    ap.add_argument("--no-loop-lora", action="store_true",
                    help="drop loop_core/loop_coda lora_a/lora_b/pass_delta/rem_delta tensors at write time")
    args = ap.parse_args()
    strip_lora = args.no_loop_lora
    n_lora_stripped = 0

    base_path = Path(args.base)
    if not base_path.exists():
        sys.exit(f"error: base GGUF not found: {base_path}")

    reader = gguf.GGUFReader(str(base_path))
    arch_field = reader.fields.get(gguf.Keys.General.ARCHITECTURE)
    if arch_field is None:
        sys.exit("error: base GGUF missing general.architecture")
    base_arch = arch_field.contents()
    bc_field = reader.fields.get(f"{base_arch}.block_count")
    if bc_field is not None:
        base_block_count = int(bc_field.contents(0))
    else:
        # minimal fixture GGUFs omit block_count; derive from blk.N tensor names
        import re as _re
        blk_ids = {int(m.group(1)) for m in
                   (_re.match(r"blk\.(\d+)\.", t.name) for t in reader.tensors) if m}
        base_block_count = (max(blk_ids) + 1) if blk_ids else 0

    ckpt = load_safetensors(args.ckpt)
    meta = json.loads(Path(args.ckpt_json).read_text(encoding="utf-8"))
    cfg = meta["loop_config"]
    t_max = meta["T_max"]
    mtp = load_safetensors(args.mtp) if args.mtp else {}

    writer = gguf.GGUFWriter(args.out, arch="qwen35_looped")
    if args.mtp:
        writer.add_uint32("qwen35_looped.nextn_predict_layers", 1)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    copy_base_kv(writer, reader, base_arch)
    for key, (val, vtype) in c1_table(cfg, t_max).items():
        writer.add_key_value(key, val, vtype)

    # Base tensors first: register as-is (dtype/ggml type untouched), stream
    # the mmap-backed data straight into the output. Quantized tensors keep
    # their byte-block view; write_tensor_data dumps raw bytes with no
    # translation.
    for tensor in reader.tensors:
        writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype,
                               tensor.data.nbytes, tensor.tensor_type)

    # Ckpt adapter tensors, renamed per C2 and stored per --dtype.
    counts = dict.fromkeys(FAMILY_NAMES, 0)
    overlay = []
    for ckpt_name in sorted(ckpt.keys()):
        gguf_name = c2_gguf_name(ckpt_name)
        if gguf_name is None:
            sys.exit(f"error: unmapped ckpt tensor name: {ckpt_name}")
        if strip_lora and is_loop_lora_tensor(gguf_name):
            n_lora_stripped += 1
            continue
        arr = np.asarray(ckpt[ckpt_name], dtype=np.float32)
        check_finite(arr, gguf_name)
        # ckpt pass-conditional arrays store max_passes-1 = 7 slots; the runtime
        # only addresses T_max-1 (loader sizes from loop.count), so slice to the
        # first T_max-1 slots. Pass arrays are [slots, S] row-major -> gguf ne
        # [S, slots]; slicing axis 0 keeps the layout.
        if arr.ndim == 2 and arr.shape[0] == cfg["max_passes"] - 1 and \
                gguf_name.endswith(("_pass", "_rem", "pass_delta", "rem_delta")):
            arr = arr[: t_max - 1, :]
        # GGUF stores dims ne0..neN-1 = python shape reversed; the reader
        # reports the stored dims, so hand the writer the transposed view
        # (ckpt row-major [out,in] -> GGUF ne [in,out] convention matches
        # llama.cpp mul_mat layout and the gate's expected reader shapes).
        arr = np.ascontiguousarray(arr)
        if args.dtype == "f16":
            arr = arr.astype(np.float16)
        overlay.append((gguf_name, arr))
        counts[gguf_name.split(".", 1)[0]] += 1

    # Optional MTP sidecar: HF-style 'mtp.*' names -> llama.cpp nextn names at
    # blk.{n_layer} (deepseek-style MTP: fc=eh_proj, enorm, hnorm, standard block)
    nl = base_block_count + (t_max - 1) * (cfg["core_end"] - cfg["core_start"])
    MTP_MAP = {
        "mtp.fc.weight":                        f"blk.{nl}.nextn.eh_proj.weight",
        "mtp.pre_fc_norm_embedding.weight":     f"blk.{nl}.nextn.enorm.weight",
        "mtp.pre_fc_norm_hidden.weight":        f"blk.{nl}.nextn.hnorm.weight",
        # mtp.norm is the pre-LM-head norm (vendor blk.N.nextn.shared_head_norm,
        # corr 1.0000). It needs src/models/qwen35-looped.cpp to create the
        # tensor (mirror of qwen35.cpp:121); until then the loader rejects the
        # file on llama-model-loader.cpp:1423 (tensor count), so it is opt-in.
        "mtp.norm.weight":                      f"blk.{nl}.nextn.shared_head_norm.weight",
        "mtp.layers.0.input_layernorm.weight":  f"blk.{nl}.attn_norm.weight",
        "mtp.layers.0.post_attention_layernorm.weight": f"blk.{nl}.post_attention_norm.weight",
        "mtp.layers.0.self_attn.q_norm.weight": f"blk.{nl}.attn_q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight": f"blk.{nl}.attn_k_norm.weight",
        "mtp.layers.0.self_attn.q_proj.weight": f"blk.{nl}.attn_q.weight",
        "mtp.layers.0.self_attn.k_proj.weight": f"blk.{nl}.attn_k.weight",
        "mtp.layers.0.self_attn.v_proj.weight": f"blk.{nl}.attn_v.weight",
        "mtp.layers.0.self_attn.o_proj.weight": f"blk.{nl}.attn_output.weight",
        "mtp.layers.0.mlp.gate_proj.weight":    f"blk.{nl}.ffn_gate.weight",
        "mtp.layers.0.mlp.up_proj.weight":      f"blk.{nl}.ffn_up.weight",
        "mtp.layers.0.mlp.down_proj.weight":    f"blk.{nl}.ffn_down.weight",
    }
    # Unit-offset norms. The sidecar stores q_norm, k_norm and mtp.norm as
    # (w - 1); the runtime applies them as plain RMSNorm weights (build_norm
    # with LLM_NORM_RMS multiplies by the stored weight, no +1). The vendor
    # GGUF carries sidecar + 1 for every element of these three tensors
    # (corr 1.000000, maxdiff <= 1 bf16 ulp = 0.024 over 5120/256 elements),
    # so the +1 belongs in the data. Without it the draft block's q/k are
    # scaled by ~0.44x: looped T=1 draft acceptance 50.1% -> 55.7% with it
    # (5 prompts, 424 drafts, slot print_timing counters).
    MTP_UNIT_OFFSET = (
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.norm.weight",
    )
    # src/models/qwen35-looped.cpp creates blk.<n_layer>.nextn.shared_head_norm
    # (mirror of qwen35.cpp:121) with TENSOR_NOT_REQUIRED, so the
    # 15-tensor head loads on the qwen35_looped arch. GGUFs built without it
    # still load (graph falls back to model.output_norm).
    MTP_SHARED_HEAD_NORM = True

    n_mtp_mapped = 0
    for name, arr in mtp.items():
        is_bf16 = isinstance(arr, tuple) and arr[0] == "__BF16__"
        if is_bf16:
            _, real_name, src_path = arr
            arr = load_bf16_raw(real_name, src_path)
        hf_layout = name in MTP_MAP
        if hf_layout and name == "mtp.norm.weight" and not MTP_SHARED_HEAD_NORM:
            print("  mtp: shared_head_norm skipped (MTP_SHARED_HEAD_NORM=False)")
            continue
        if hf_layout:
            gguf_name = MTP_MAP[name]          # HF 'mtp.*' layout (real sidecar)
        elif name.startswith("blk."):          # already nextn-form (fixture/older)
            gguf_name = name
        else:
            print(f"  mtp: no mapping for {name} - skipped")
            continue
        n_mtp_mapped += 1
        # HF row-major [out,in] flat == ggml ne [in,out] flat: the writer takes
        # the array's own shape and stores ne = reversed(shape), so no transpose.
        # (Transposing here stored every head matrix in the wrong layout: MTP
        # draft acceptance was 0/183 tokens; flat gives 35/78 on the same trunk.)
        arr = np.ascontiguousarray(np.asarray(arr))
        if is_bf16:
            # numpy has no bf16; widen to F32 (exact) - MTP tensors ignore --dtype
            arr = arr.view(np.uint32) if False else (arr.astype(np.uint32) << 16).view(np.float32)
        if hf_layout and name in MTP_UNIT_OFFSET:
            arr = (arr.astype(np.float32) + np.float32(1.0))
        overlay.append((gguf_name, arr))
    print(f"  mtp mapped tensors: {n_mtp_mapped}/{len(mtp)}")

    for name, arr in overlay:
        writer.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    for tensor in reader.tensors:
        writer.write_tensor_data(tensor.data, tensor_endianess=reader.endianess)
    for _, arr in overlay:
        writer.write_tensor_data(arr)

    writer.close()

    # Header self-check summary (C02-1).
    print("== looped-GGUF self-check ==")
    print(f"  base arch: {base_arch} -> qwen35_looped")
    print(f"  loop_ws tensors:   {counts['loop_ws']}")
    print(f"  loop_core tensors: {counts['loop_core']}")
    print(f"  loop_coda tensors: {counts['loop_coda']}")
    print(f"  nextn tensors: {len(mtp)} ({'present' if mtp else 'absent'})")
    print(f"stripped loop lora: {n_lora_stripped} tensors")
    print(f"  base tensors copied verbatim: {len(reader.tensors)}")
    print(f"  total size: {Path(args.out).stat().st_size} bytes")


if __name__ == "__main__":
    main()
