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

Tensor naming, dim order, pass-slot slicing and the C1 metadata table are taken
from ``convert_looped_qwen35.py`` in this directory so both writers stay
byte-compatible.

Verification: ``--verify-against REF.gguf`` re-reads the written file and
compares every ``loop_*`` tensor and loop KV against a reference GGUF, printing
per-family PASS/FAIL and exiting non-zero on any mismatch.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
sys.path.insert(0, str(HERE))

import gguf  # noqa: E402

from convert_looped_qwen35 import (  # noqa: E402
    FAMILY_NAMES,
    c1_table,
    c2_gguf_name,
    copy_base_kv,
    load_bf16_raw,
    load_safetensors,
)

ARCH = "qwen35_looped"
LOOP_KV_PREFIX = ARCH + ".loop."


def to_numpy(entry, name):
    """safetensors value -> float32 numpy array (BF16 read as raw uint16)."""
    if isinstance(entry, tuple) and entry and entry[0] == "__BF16__":
        _, real_name, src = entry
        raw = load_bf16_raw(real_name, src)          # uint16 bit pattern
        return (raw.astype(np.uint32) << 16).view(np.float32)
    return np.asarray(entry)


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


def write_gguf(path, overlay, kvs, base_reader=None, base_arch=None):
    """Write the overlay (and optionally the verbatim base) to ``path``."""
    writer = gguf.GGUFWriter(str(path), arch=ARCH)
    if base_reader is not None:
        writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        copy_base_kv(writer, base_reader, base_arch)
        # block_count is rewritten by copy_base_kv; the loop block adds the rest.
        for tensor in base_reader.tensors:
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype,
                                   tensor.data.nbytes, tensor.tensor_type)
    else:
        writer.add_key_value("general.name", f"{ARCH} adapter overlay",
                             gguf.GGUFValueType.STRING)
    for key, (val, vtype) in kvs.items():
        writer.add_key_value(key, val, vtype)
    for name, arr in overlay:
        writer.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    if base_reader is not None:
        for tensor in base_reader.tensors:
            writer.write_tensor_data(tensor.data, tensor_endianess=base_reader.endianess)
    for _, arr in overlay:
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
    ap.add_argument("--verify-against", default=None,
                    help="optional reference GGUF; compare loop_* tensors and KVs")
    args = ap.parse_args()

    meta = json.loads(Path(args.ckpt_json).read_text(encoding="utf-8"))
    cfg = meta["loop_config"]
    t_max = meta["T_max"]

    ckpt = load_safetensors(args.ckpt)
    overlay, counts = build_overlay(ckpt, cfg, t_max, args.dtype)
    kvs = c1_table(cfg, t_max)

    base_reader = base_arch = None
    if args.base:
        base_reader = gguf.GGUFReader(str(args.base))
        arch_field = base_reader.fields.get(gguf.Keys.General.ARCHITECTURE)
        if arch_field is None:
            sys.exit("error: base GGUF missing general.architecture")
        base_arch = arch_field.contents()

    write_gguf(args.out, overlay, kvs, base_reader, base_arch)

    print("== adapter overlay exported ==")
    print(f"  ckpt: {args.ckpt}")
    print(f"  loop_ws tensors:   {counts['loop_ws']}")
    print(f"  loop_core tensors: {counts['loop_core']}")
    print(f"  loop_coda tensors: {counts['loop_coda']}")
    print(f"  loop KVs: {len(kvs)}")
    print(f"  base merged: {'yes (' + str(len(base_reader.tensors)) + ' tensors)' if base_reader else 'no (overlay only)'}")
    print(f"  total size: {Path(args.out).stat().st_size:,} bytes")

    if args.verify_against:
        if not verify(args.out, args.verify_against, expect_block_count=bool(args.base)):
            sys.exit(1)


if __name__ == "__main__":
    main()
