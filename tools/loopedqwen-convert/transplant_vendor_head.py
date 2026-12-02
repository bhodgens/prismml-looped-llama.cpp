#!/usr/bin/env python3
"""Build a looped GGUF whose MTP head is the vendor's instead of ours.

Every tensor of our looped model is copied byte-verbatim, except the 15 head
tensors at blk.<our_head>.* which come from the vendor GGUF's blk.<vendor_head>.*
and are renamed to our head slot. The vendor's ggml storage types are kept
(Q4_0 matmuls, F32 norms) - nothing is requantized or upcast. Every KV pair
from our file is kept, so the output carries our arch and our omega defaults.

  transplant_vendor_head.py --base our.gguf --vendor vendor.gguf --out new.gguf
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402

OUR_HEAD_IDX = 112     # head block index in the qwen35_looped arch
VENDOR_HEAD_IDX = 64   # head block index in the vendor qwen35 file


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def copy_kv(writer, reader):
    # keep every KV pair from our file; arch and GGUF.* are re-emitted by the writer
    for field in reader.fields.values():
        name = field.name
        if name == gguf.Keys.General.ARCHITECTURE or name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if val is None:
            continue
        writer.add_key_value(name, val, val_type, sub_type=sub_type)


def build_vendor_map(vend, base):
    vp = f"blk.{VENDOR_HEAD_IDX}."
    op = f"blk.{OUR_HEAD_IDX}."
    vmap = {}
    for t in vend.tensors:
        if t.name.startswith(vp):
            vmap[op + t.name[len(vp):]] = t
    bnames = {t.name for t in base.tensors}
    base_head = [n for n in bnames if n.startswith(op)]
    if len(vmap) != 15:
        sys.exit(f"error: vendor has {len(vmap)} head tensors, expected 15")
    if len(base_head) != 15:
        sys.exit(f"error: base has {len(base_head)} head tensors, expected 15")
    missing = sorted(n for n in vmap if n not in bnames)
    if missing:
        sys.exit(f"error: vendor head names missing from base: {missing}")
    return vmap


def verify(out_path, vend, base):
    out = gguf.GGUFReader(out_path)
    vp = f"blk.{VENDOR_HEAD_IDX}."
    op = f"blk.{OUR_HEAD_IDX}."
    vby = {t.name: t for t in vend.tensors}
    obyname = {t.name: t for t in out.tensors}
    op_head = sorted(n for n in obyname if n.startswith(op))

    ok = True
    print("== verification ==")
    print(f"  base tensors:   {len(base.tensors)}")
    print(f"  output tensors: {len(out.tensors)}")
    print(f"  head tensors at {op}: {len(op_head)}")
    if len(out.tensors) != len(base.tensors):
        ok = False
        print("  FAIL: tensor count changed")
    if len(op_head) != 15:
        ok = False
        print("  FAIL: head count != 15")

    print(f"  {'tensor':<40} {'type':>4} {'ne':<16} {'bytes':>10} {'match':>6}")
    for name in op_head:
        ot = obyname[name]
        vt = vby[vp + name[len(op):]]
        same_type = ot.tensor_type == vt.tensor_type
        same_bytes = ot.data.tobytes() == vt.data.tobytes()
        m = "OK" if (same_type and same_bytes) else "FAIL"
        if m == "FAIL":
            ok = False
        print(f"  {name:<40} {str(ot.tensor_type):>4} "
              f"{'x'.join(map(str, ot.data.shape)):<16} {ot.data.nbytes:>10} {m:>6}")
    print("  RESULT:", "ALL HEAD TENSORS MATCH VENDOR SOURCE (type + bytes)" if ok else "MISMATCH")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="our looped GGUF")
    ap.add_argument("--vendor", required=True, help="vendor GGUF carrying the head")
    ap.add_argument("--out", required=True, help="output GGUF (must not exist)")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        sys.exit(f"error: refusing to overwrite existing file {out}")

    base = gguf.GGUFReader(args.base)
    vend = gguf.GGUFReader(args.vendor)
    arch = base.fields[gguf.Keys.General.ARCHITECTURE].contents()
    vmap = build_vendor_map(vend, base)
    print(f"arch: {arch}; replacing {len(vmap)} head tensors from vendor {VENDOR_HEAD_IDX} -> {OUR_HEAD_IDX}")

    writer = gguf.GGUFWriter(str(out), arch=arch)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    copy_kv(writer, base)

    for t in base.tensors:
        src = vmap.get(t.name, t)
        writer.add_tensor_info(t.name, src.data.shape, src.data.dtype, src.data.nbytes, src.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    for t in base.tensors:
        if t.name in vmap:
            writer.write_tensor_data(vmap[t.name].data, tensor_endianess=vend.endianess)
        else:
            writer.write_tensor_data(t.data, tensor_endianess=base.endianess)
    writer.close()

    print(f"wrote {out} ({out.stat().st_size} bytes)")
    ok = verify(str(out), vend, base)
    print(f"sha256 base   : {sha256(args.base)}")
    print(f"sha256 vendor : {sha256(args.vendor)}")
    print(f"sha256 output : {sha256(str(out))}")
    if not ok:
        sys.exit("verification failed")


if __name__ == "__main__":
    main()
