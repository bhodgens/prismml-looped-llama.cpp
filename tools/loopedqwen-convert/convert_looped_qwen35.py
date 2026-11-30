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

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402

try:
    from safetensors.numpy import load_file as load_safetensors
except ImportError:
    from safetensors import safe_open  # type: ignore

    def load_safetensors(path):
        out = {}
        with safe_open(path, framework="numpy") as f:
            for key in sorted(f.keys()):
                out[key] = f.get_tensor(key)
        return out

# C2 mapping (master C2): ckpt name prefix -> GGUF overlay prefix; the
# remainder of the ckpt name is kept unchanged.
PREFIX_MAP = (
    ("workspace_entry.", "loop_ws."),
    ("core_steps.", "loop_core."),
    ("coda.", "loop_coda."),
)

FAMILY_NAMES = ("loop_ws", "loop_core", "loop_coda")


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
        "qwen35_looped.loop.think_omega_t2": (float(cfg["think_omega_t2"]), V.FLOAT32),
        "qwen35_looped.loop.think_omega_t3": (float(cfg["think_omega_t3"]), V.FLOAT32),
        "qwen35_looped.loop.rms_match": (bool(cfg["rms_match"]), V.BOOL),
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


def copy_base_kv(writer, reader):
    """Copy base KVs into the output (arch string is rewritten separately)."""
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if val is None:
            continue
        writer.add_key_value(field.name, val, val_type, sub_type=sub_type)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="base GGUF file (or HF:org/repo)")
    ap.add_argument("--ckpt", required=True, help="ckpt_200.safetensors")
    ap.add_argument("--ckpt-json", required=True, help="ckpt_200.json")
    ap.add_argument("--mtp", default=None, help="optional model-mtp.safetensors")
    ap.add_argument("--out", required=True, help="output GGUF")
    ap.add_argument("--dtype", choices=("f32", "f16"), default="f32",
                    help="overlay tensor storage dtype (default f32, per gate/C2 storage contract)")
    args = ap.parse_args()

    base_path = Path(args.base)
    if not base_path.exists():
        sys.exit(f"error: base GGUF not found: {base_path}")

    reader = gguf.GGUFReader(str(base_path))
    arch_field = reader.fields.get(gguf.Keys.General.ARCHITECTURE)
    if arch_field is None:
        sys.exit("error: base GGUF missing general.architecture")
    base_arch = arch_field.contents()

    ckpt = load_safetensors(args.ckpt)
    meta = json.loads(Path(args.ckpt_json).read_text(encoding="utf-8"))
    cfg = meta["loop_config"]
    t_max = meta["T_max"]
    mtp = load_safetensors(args.mtp) if args.mtp else {}

    writer = gguf.GGUFWriter(args.out, arch="qwen35_looped")
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    copy_base_kv(writer, reader)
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
        arr = np.asarray(ckpt[ckpt_name], dtype=np.float32)
        check_finite(arr, gguf_name)
        # GGUF stores dims ne0..neN-1 = python shape reversed; the reader
        # reports the stored dims, so hand the writer the transposed view
        # (ckpt row-major [out,in] -> GGUF ne [in,out] convention matches
        # llama.cpp mul_mat layout and the gate's expected reader shapes).
        arr = np.ascontiguousarray(arr.T)
        if args.dtype == "f16":
            arr = arr.astype(np.float16)
        overlay.append((gguf_name, arr))
        counts[gguf_name.split(".", 1)[0]] += 1

    # Optional MTP sidecar tensors under their existing nextn names
    # (also transposed to the GGUF ne convention).
    for name, arr in mtp.items():
        overlay.append((name, np.ascontiguousarray(np.asarray(arr).T)))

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
    print(f"  base tensors copied verbatim: {len(reader.tensors)}")
    print(f"  total size: {Path(args.out).stat().st_size} bytes")


if __name__ == "__main__":
    main()
