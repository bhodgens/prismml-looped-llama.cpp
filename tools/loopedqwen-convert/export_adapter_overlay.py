#!/usr/bin/env python3
"""Export a trained LoopedQwen adapter checkpoint as a GGUF loop overlay.

Turns a trainer output (``ckpt_N.safetensors`` + ``ckpt_N.json``) into the
``loop_*`` F32 tensors and the ``qwen35_looped.loop.*`` metadata block that the
qwen35-looped loader expects, so a newly trained adapter can be shipped without
hand-written scripts.

Two output shapes:
  overlay only (default)  - 682 ``loop_*`` tensors + the loop KV block. Small,
                            diffable, and what the round-trip gate checks.
  ``--base BASE.gguf``    - additionally stream the base tensors byte-verbatim
                            and copy the base KVs, producing a complete
                            loadable qwen35_looped model. Never requantizes.

MTP head:
  ``--mtp model-mtp.safetensors`` writes the 15-tensor MTP head at
  ``blk.<n_layer>.`` (4 nextn norms + the head block's 11 layer tensors) from
  the calibrated sidecar and stamps ``nextn_predict_layers = 1``, so the
  exported model drives speculative decoding on its own. Without ``--mtp`` a
  base that already carries a head keeps it (and its nextn KV) verbatim.
  ``--head-quant q4_0`` stores the head's 8 matmuls as ggml Q4_0 (the 7 norms
  stay F32), matching the vendor layout and saving ~1.46 GB.

Tensor naming, dim order, pass-slot slicing and the C1 metadata table are taken
from ``convert_looped_qwen35.py`` in this directory so both writers stay
byte-compatible.

Verification: ``--verify-against REF.gguf`` re-reads the written file and
compares every ``loop_*`` tensor and loop KV against a reference GGUF, printing
per-family PASS/FAIL and exiting non-zero on any mismatch.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
sys.path.insert(0, str(HERE))

import gguf  # noqa: E402
from gguf.constants import GGMLQuantizationType as GT  # noqa: E402
from gguf.quants import quantize as gguf_quantize  # noqa: E402

from convert_looped_qwen35 import (  # noqa: E402
    FAMILY_NAMES,
    c1_table,
    c2_gguf_name,
    copy_base_kv,
    load_safetensors,
)

ARCH = "qwen35_looped"
LOOP_KV_PREFIX = ARCH + ".loop."
NEXTN_KV = ARCH + ".nextn_predict_layers"

# MTP head: sidecar key -> suffix under blk.<n_layer>. The 4 nextn norms are
# named .nextn.*; the 11 others are the head block's regular layer tensors. The
# sidecar stores row-major at the same dim order the GGUF uses, so no transpose.
HEAD_MTP_MAP = (
    ("mtp.fc.weight",                        "nextn.eh_proj.weight"),
    ("mtp.norm.weight",                      "nextn.shared_head_norm.weight"),
    ("mtp.pre_fc_norm_embedding.weight",     "nextn.enorm.weight"),
    ("mtp.pre_fc_norm_hidden.weight",        "nextn.hnorm.weight"),
    ("mtp.layers.0.input_layernorm.weight",           "attn_norm.weight"),
    ("mtp.layers.0.post_attention_layernorm.weight",  "post_attention_norm.weight"),
    ("mtp.layers.0.self_attn.q_norm.weight",          "attn_q_norm.weight"),
    ("mtp.layers.0.self_attn.k_norm.weight",          "attn_k_norm.weight"),
    ("mtp.layers.0.self_attn.q_proj.weight",          "attn_q.weight"),
    ("mtp.layers.0.self_attn.k_proj.weight",          "attn_k.weight"),
    ("mtp.layers.0.self_attn.v_proj.weight",          "attn_v.weight"),
    ("mtp.layers.0.self_attn.o_proj.weight",          "attn_output.weight"),
    ("mtp.layers.0.mlp.gate_proj.weight",             "ffn_gate.weight"),
    ("mtp.layers.0.mlp.up_proj.weight",               "ffn_up.weight"),
    ("mtp.layers.0.mlp.down_proj.weight",             "ffn_down.weight"),
)

# the 8 head matmuls; the other 7 head tensors are 1-D norms kept F32.
HEAD_MATMUL = frozenset((
    "nextn.eh_proj.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
))

# the sidecar stores these three head norms as (w - 1); the runtime multiplies
# by the stored weight, so add 1.0 to recover w (the base conversion does the same).
HEAD_NORM_OFFSET = 1.0
HEAD_OFFSET_NORMS = frozenset((
    "attn_q_norm.weight", "attn_k_norm.weight", "nextn.shared_head_norm.weight",
))


def to_numpy(entry, name):
    """safetensors value -> float32 numpy array (BF16 read as raw uint16)."""
    if isinstance(entry, tuple) and entry and entry[0] == "__BF16__":
        _, real_name, src = entry
        return _sidecar_f32(real_name, src)
    return np.asarray(entry)


def _sidecar_f32(name, path):
    """Read one safetensors tensor as float32 in GGUF dim order (row-major)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        info = hdr[name]
        st, en = info["data_offsets"]
        f.seek(8 + n + st)
        raw = f.read(en - st)
    if info["dtype"] == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif info["dtype"] == "F32":
        arr = np.frombuffer(raw, dtype=np.float32)
    else:
        sys.exit(f"error: sidecar {name} has unsupported dtype {info['dtype']}")
    return np.ascontiguousarray(arr.reshape(info["shape"]))


def build_overlay(ckpt, cfg, t_max, dtype):
    """ckpt tensors -> [(gguf_name, np.ndarray)] sorted, plus per-family counts."""
    counts = dict.fromkeys(FAMILY_NAMES, 0)
    out = []
    for ckpt_name in sorted(ckpt.keys()):
        gguf_name = c2_gguf_name(ckpt_name)
        if gguf_name is None:
            sys.exit(f"error: unmapped ckpt tensor name: {ckpt_name}")
        arr = to_numpy(ckpt[ckpt_name], ckpt_name).astype(np.float32)
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        if bad:
            sys.exit(f"error: overlay tensor {gguf_name} has {bad} non-finite values")
        # Per-pass arrays carry max_passes-1 slots; the runtime sizes from
        # loop.count, so keep only the first T_max-1 slots (axis 0 = slots).
        if (
            arr.ndim == 2
            and arr.shape[0] == int(cfg["max_passes"]) - 1
            and gguf_name.endswith(("_pass", "_rem", "pass_delta", "rem_delta"))
        ):
            arr = arr[: int(t_max) - 1, :]
        arr = np.ascontiguousarray(arr)
        if dtype == "f16":
            arr = arr.astype(np.float16)
        out.append((gguf_name, arr))
        counts[gguf_name.split(".", 1)[0]] += 1
    return out, counts


def store_head(arr, head_quant, is_matmul):
    """(array, raw_ggml_type) for a head tensor: Q4_0 matmul or F32."""
    if head_quant == "q4_0" and is_matmul:
        q = gguf_quantize(np.ascontiguousarray(arr, dtype=np.float32), GT.Q4_0)
        return q, GT.Q4_0
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float32)), None


def head_from_mtp(path, nl, head_quant):
    """15 head tensors at blk.<nl> built from model-mtp.safetensors."""
    side = load_safetensors(path)
    out = []
    for side_name, suffix in HEAD_MTP_MAP:
        if side_name not in side:
            sys.exit(f"error: MTP sidecar missing tensor {side_name}")
        arr = to_numpy(side[side_name], side_name)
        if suffix in HEAD_OFFSET_NORMS:
            arr = arr + HEAD_NORM_OFFSET
        arr, raw = store_head(arr, head_quant, suffix in HEAD_MATMUL)
        out.append((f"blk.{nl}.{suffix}", arr, raw))
    return out


def head_from_base(reader, nl, head_quant):
    """Requantize a base's in-place head. Returns (entries, skipped_names)."""
    prefix = f"blk.{nl}."
    out, skip = [], set()
    for t in reader.tensors:
        if not t.name.startswith(prefix):
            continue
        suffix = t.name[len(prefix):]
        if suffix not in HEAD_MATMUL:
            continue
        arr, raw = store_head(np.asarray(t.data), head_quant, True)
        out.append((t.name, arr, raw))
        skip.add(t.name)
    return out, skip


def apply_loopcd(kvs, cfg):
    """Prefer the checkpoint's LoopCD keys when present (else keep constants)."""
    t2 = cfg.get("think_omega_t2", cfg.get("loop_cd_omega"))
    t3 = cfg.get("think_omega_t3", cfg.get("loop_cd_omega"))
    rms = cfg.get("rms_match", cfg.get("loop_cd_rms_match"))
    V = gguf.GGUFValueType
    if t2 is not None:
        kvs[f"{LOOP_KV_PREFIX}think_omega_t2"] = (float(t2), V.FLOAT32)
    if t3 is not None:
        kvs[f"{LOOP_KV_PREFIX}think_omega_t3"] = (float(t3), V.FLOAT32)
    if rms is not None:
        kvs[f"{LOOP_KV_PREFIX}rms_match"] = (bool(rms), V.BOOL)
    return kvs


def write_gguf(path, overlay, kvs, base_reader=None, base_arch=None, skip=()):
    """Write the overlay (and optionally the verbatim base) to ``path``.

    ``overlay`` entries are (name, ndarray, raw_ggml_type|None). ``skip`` names
    base tensors replaced by an overlay/head entry (dedup, no duplicate tensors).
    """
    skip = set(skip)
    writer = gguf.GGUFWriter(str(path), arch=ARCH)
    if base_reader is not None:
        writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        copy_base_kv(writer, base_reader, base_arch)
        for tensor in base_reader.tensors:
            if tensor.name in skip:
                continue
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype,
                                   tensor.data.nbytes, tensor.tensor_type)
    else:
        writer.add_key_value("general.name", f"{ARCH} adapter overlay",
                             gguf.GGUFValueType.STRING)
    for key, (val, vtype) in kvs.items():
        writer.add_key_value(key, val, vtype)
    for name, arr, raw in overlay:
        writer.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes, raw)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    if base_reader is not None:
        for tensor in base_reader.tensors:
            if tensor.name in skip:
                continue
            writer.write_tensor_data(tensor.data, tensor_endianess=base_reader.endianess)
    for _, arr, _ in overlay:
        writer.write_tensor_data(arr)
    writer.close()


def verify(path, reference, expect_block_count=False):
    """Per-tensor byte + KV equality between an overlay GGUF and a reference."""
    got = gguf.GGUFReader(str(path))
    ref = gguf.GGUFReader(str(reference))
    got_t = {t.name: t for t in got.tensors}
    ref_t = {t.name: t for t in ref.tensors}

    per_family = {}
    mismatches = []
    for name, rt in sorted(ref_t.items()):
        if not name.startswith(("loop_ws.", "loop_core.", "loop_coda.")):
            continue
        fam = name.split(".", 1)[0]
        per_family.setdefault(fam, [0, 0])
        gt = got_t.get(name)
        ok = (
            gt is not None
            and list(gt.shape) == list(rt.shape)
            and int(gt.tensor_type) == int(rt.tensor_type)
            and bytes(gt.data) == bytes(rt.data)
        )
        per_family[fam][0 if ok else 1] += 1
        if not ok:
            why = "missing" if gt is None else (
                f"shape {list(gt.shape)}!={list(rt.shape)}" if list(gt.shape) != list(rt.shape)
                else f"type {gt.tensor_type.name}!={rt.tensor_type.name}" if int(gt.tensor_type) != int(rt.tensor_type)
                else "bytes differ")
            mismatches.append(f"{name}: {why}")

    def kv_equal(a, b):
        if isinstance(a, (str, bytes)) or isinstance(b, (str, bytes)):
            return a == b
        if isinstance(a, bool) or isinstance(b, bool):
            return bool(a) == bool(b)
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            return a == b

    kv_rows = []
    for key, rf in sorted(ref.fields.items()):
        if not key.startswith(LOOP_KV_PREFIX) and key != f"{ARCH}.block_count":
            continue
        if key == f"{ARCH}.block_count" and not expect_block_count:
            continue  # inherited from the base only in merged mode
        gf = got.fields.get(key)
        if gf is None:
            kv_rows.append((key, False, "missing"))
            continue
        ok = kv_equal(gf.contents(), rf.contents()) and int(gf.types[0]) == int(rf.types[0])
        kv_rows.append((key, ok, f"{gf.contents()!r}" if ok else
                        f"{gf.contents()!r} != {rf.contents()!r}"))

    print("== overlay round-trip vs reference ==")
    print(f"  reference: {reference}")
    total_ok = total_bad = 0
    for fam in FAMILY_NAMES:
        ok, bad = per_family.get(fam, [0, 0])
        total_ok += ok
        total_bad += bad
        print(f"  {fam:<10} PASS {ok:4d}  FAIL {bad:4d}")
    print(f"  {'loop KVs':<10} PASS {sum(1 for _, o, _ in kv_rows if o):4d}"
          f"  FAIL {sum(1 for _, o, _ in kv_rows if not o):4d}")
    for row in kv_rows:
        if not row[1]:
            print(f"    KV MISMATCH {row[0]}: {row[2]}")
    for m in mismatches[:20]:
        print(f"    TENSOR MISMATCH {m}")
    if len(mismatches) > 20:
        print(f"    ... {len(mismatches) - 20} more")
    print(f"  RESULT: {'PASS' if total_bad == 0 and all(o for _, o, _ in kv_rows) else 'FAIL'}"
          f" ({total_ok} tensors identical, {total_bad} differ)")
    return total_bad == 0 and all(o for _, o, _ in kv_rows)


def base_head_index(reader):
    """Head block index from a base that carries blk.<n>.nextn.* tensors."""
    import re
    for t in reader.tensors:
        m = re.match(r"blk\.(\d+)\.nextn\.", t.name)
        if m:
            return int(m.group(1))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="trained ckpt_N.safetensors")
    ap.add_argument("--ckpt-json", required=True, help="ckpt_N.json (LoopConfig + T_max)")
    ap.add_argument("--out", required=True, help="output GGUF overlay")
    ap.add_argument("--dtype", choices=("f32", "f16"), default="f32",
                    help="overlay storage dtype (C2 storage contract: f32)")
    ap.add_argument("--base", default=None,
                    help="optional base GGUF to merge into a complete looped model")
    ap.add_argument("--mtp", default=None,
                    help="optional model-mtp.safetensors; adds the 15-tensor MTP head")
    ap.add_argument("--head-quant", choices=("f32", "q4_0"), default="f32",
                    help="head storage for the 8 matmuls (q4_0 matches the vendor)")
    ap.add_argument("--verify-against", default=None,
                    help="optional reference GGUF; compare loop_* tensors and KVs")
    args = ap.parse_args()

    out_path = Path(args.out)
    if out_path.exists():
        sys.exit(f"error: refusing to overwrite existing file {out_path}")

    meta = json.loads(Path(args.ckpt_json).read_text(encoding="utf-8"))
    cfg = meta["loop_config"]
    t_max = meta["T_max"]

    ckpt = load_safetensors(args.ckpt)
    overlay, counts = build_overlay(ckpt, cfg, t_max, args.dtype)
    kvs = apply_loopcd(c1_table(cfg, t_max), cfg)

    base_reader = base_arch = None
    base_block_count = 0
    if args.base:
        base_reader = gguf.GGUFReader(str(args.base))
        arch_field = base_reader.fields.get(gguf.Keys.General.ARCHITECTURE)
        if arch_field is None:
            sys.exit("error: base GGUF missing general.architecture")
        base_arch = arch_field.contents()
        bc_field = base_reader.fields.get(f"{base_arch}.block_count")
        if bc_field is not None:
            base_block_count = int(bc_field.contents())

    # the head block sits after the loop expansion of the base trunk.
    nl = base_block_count + (int(t_max) - 1) * (int(cfg["core_end"]) - int(cfg["core_start"]))

    entries = [(name, arr, None) for name, arr in overlay]
    skip = set()
    head_present = False
    head_src = None

    if args.mtp:
        if base_reader is None:
            sys.exit("error: --mtp needs --base (the head slot depends on the base)")
        entries += head_from_mtp(args.mtp, nl, args.head_quant)
        head_present = True
        head_src = f"sidecar {args.mtp}"

    if base_reader is not None:
        bnl = base_head_index(base_reader)
        if bnl is not None and not args.mtp:
            head_present = True
            head_src = f"base blk.{bnl}"
            if args.head_quant != "f32":
                bentries, bskip = head_from_base(base_reader, bnl, args.head_quant)
                entries += bentries
                skip |= bskip

    # overlay and injected head names replace any colliding base tensors.
    skip |= {name for name, _, _ in entries}

    base_has_nextn = base_reader is not None and (
        f"{base_arch}.nextn_predict_layers" in base_reader.fields
        or f"{ARCH}.nextn_predict_layers" in base_reader.fields
    )
    if head_present and not base_has_nextn:
        kvs[NEXTN_KV] = (1, gguf.GGUFValueType.UINT32)

    write_gguf(args.out, entries, kvs, base_reader, base_arch, skip)

    print("== adapter overlay exported ==")
    print(f"  ckpt: {args.ckpt}")
    print(f"  loop_ws tensors:   {counts['loop_ws']}")
    print(f"  loop_core tensors: {counts['loop_core']}")
    print(f"  loop_coda tensors: {counts['loop_coda']}")
    print(f"  loop KVs: {len(kvs)}")
    print(f"  MTP head: {'15 tensors (' + str(head_src) + ', ' + args.head_quant + ')' if head_present else 'none'}"
          + (f" blk.{nl}" if head_present else ""))
    print(f"  nextn_predict_layers: {1 if head_present else 0}")
    print(f"  base merged: {'yes (' + str(len(base_reader.tensors)) + ' tensors, ' + str(len(skip)) + ' replaced)' if base_reader else 'no (overlay only)'}")
    print(f"  total size: {Path(args.out).stat().st_size:,} bytes")

    if args.verify_against:
        if not verify(args.out, args.verify_against, expect_block_count=bool(args.base)):
            sys.exit(1)


if __name__ == "__main__":
    main()
