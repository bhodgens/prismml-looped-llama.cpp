#!/usr/bin/env python3
"""Check the MTP head of a looped GGUF and make the stale-artifact trap loud.

Reports, for the head block (``blk.<n>.``):
  - head tensor count and names, with each tensor's ggml storage type;
  - the ``nextn_predict_layers`` KV;
  - the correlation of each head tensor against ``model-mtp.safetensors``
    (where the tensor is present), by sampled Pearson so a 5120x10240 matmul
    stays fast.

A head that is not 15 tensors, or that is decorrelated from the sidecar, is
printed as a WARNING and the process exits non-zero, so a stale/incorrect
artifact cannot be used silently. The canonical base has 15 head tensors at
``blk.112`` and correlates ~1.0 with the sidecar; a broken export shows 14
tensors or a correlation near 0.

  check_head.py GGUF [--mtp model-mtp.safetensors] [--head-index N]
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf.constants import GGMLQuantizationType as GT  # noqa: E402
from gguf.quants import dequantize as gguf_dequantize  # noqa: E402

DEFAULT_MTP = "/Volumes/LLMs/prism-ml/loopedqwen-adapter/model-mtp.safetensors"

# head suffix -> sidecar key (the 15-tensor MTP head layout).
HEAD_TO_SIDECAR = {
    "nextn.eh_proj.weight":            "mtp.fc.weight",
    "nextn.shared_head_norm.weight":   "mtp.norm.weight",
    "nextn.enorm.weight":              "mtp.pre_fc_norm_embedding.weight",
    "nextn.hnorm.weight":              "mtp.pre_fc_norm_hidden.weight",
    "attn_norm.weight":                "mtp.layers.0.input_layernorm.weight",
    "post_attention_norm.weight":      "mtp.layers.0.post_attention_layernorm.weight",
    "attn_q_norm.weight":              "mtp.layers.0.self_attn.q_norm.weight",
    "attn_k_norm.weight":              "mtp.layers.0.self_attn.k_norm.weight",
    "attn_q.weight":                   "mtp.layers.0.self_attn.q_proj.weight",
    "attn_k.weight":                   "mtp.layers.0.self_attn.k_proj.weight",
    "attn_v.weight":                   "mtp.layers.0.self_attn.v_proj.weight",
    "attn_output.weight":              "mtp.layers.0.self_attn.o_proj.weight",
    "ffn_gate.weight":                 "mtp.layers.0.mlp.gate_proj.weight",
    "ffn_up.weight":                   "mtp.layers.0.mlp.up_proj.weight",
    "ffn_down.weight":                 "mtp.layers.0.mlp.down_proj.weight",
}
HEAD_COUNT = len(HEAD_TO_SIDECAR)
CORR_FLOOR = 0.90
SAMPLES = 200_000


def detect_head_index(reader, override=None):
    """Head block index from blk.<n>.nextn.* tensors (or the override)."""
    if override is not None:
        return override
    idxs = set()
    for t in reader.tensors:
        if t.name.startswith("blk."):
            mid = t.name.split(".")
            if len(mid) >= 3 and mid[2] == "nextn":
                idxs.add(int(mid[1]))
    if len(idxs) != 1:
        return None
    return idxs.pop()


def sidecar_reader(path):
    """Yield (name, dtype, shape, f32 array) for a safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        data = f.read()
    out = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        st, en = info["data_offsets"]
        raw = data[st:en]
        if info["dtype"] == "BF16":
            arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F32":
            arr = np.frombuffer(raw, dtype=np.float32)
        else:
            continue
        out[name] = np.ascontiguousarray(arr.reshape(info["shape"]))
    return out


def as_f32(tensor):
    """GGUF tensor -> float32 logical array (dequantizes Q4_0/Q8_0)."""
    d = np.asarray(tensor.data)
    if tensor.tensor_type == GT.F32:
        return d.astype(np.float32, copy=False)
    if tensor.tensor_type == GT.F16:
        return d.astype(np.float32)
    try:
        return gguf_dequantize(d, tensor.tensor_type).astype(np.float32)
    except Exception:
        return None


def sampled_corr(a, b, seed=0):
    """Pearson correlation over a bounded element sample (fast on big matmuls)."""
    x = a.ravel()
    y = b.ravel()
    if x.size != y.size:
        return None
    if x.size > SAMPLES:
        idx = np.random.default_rng(seed).choice(x.size, SAMPLES, replace=False)
        x = x[idx]
        y = y[idx]
    sx, sy = float(x.std()), float(y.std())
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", help="looped GGUF to inspect")
    ap.add_argument("--mtp", default=DEFAULT_MTP,
                    help="model-mtp.safetensors for the correlation check")
    ap.add_argument("--head-index", type=int, default=None,
                    help="head block index (default: auto-detect blk.<n>.nextn.*)")
    args = ap.parse_args()

    reader = gguf.GGUFReader(args.gguf)
    arch = reader.fields.get("general.architecture")
    arch = arch.contents() if arch else None

    n = detect_head_index(reader, args.head_index)
    print(f"file: {args.gguf}")
    print(f"arch: {arch}   tensors: {len(reader.tensors)}")
    nl = reader.fields.get(f"{arch}.nextn_predict_layers") if arch else None
    nextn = nl.contents() if nl else None
    print(f"nextn_predict_layers: {nextn}")

    if n is None:
        print("WARNING: no head block found (no blk.<n>.nextn.* tensors)")
        print("VERDICT: BROKEN - the file carries no MTP head")
        sys.exit(1)

    prefix = f"blk.{n}."
    head = sorted((t for t in reader.tensors if t.name.startswith(prefix)),
                  key=lambda t: t.name)
    print(f"head block: blk.{n}.   head tensors: {len(head)}")

    side = {}
    if args.mtp and Path(args.mtp).exists():
        side = sidecar_reader(args.mtp)
    else:
        print(f"note: sidecar not found ({args.mtp}); skipping correlation")

    print(f"  {'tensor':<40} {'type':>4} {'nbytes':>12} {'corr':>9}")
    missing = []
    decorr = []
    for t in head:
        suffix = t.name[len(prefix):]
        val = as_f32(t)
        key = HEAD_TO_SIDECAR.get(suffix)
        ref = side.get(key) if (key and side) else None
        corr = sampled_corr(val, ref) if (ref is not None and val is not None) else None
        cs = "n/a" if corr is None else f"{corr:+.6f}"
        print(f"  {t.name:<40} {int(t.tensor_type):>4} {t.data.nbytes:>12} {cs:>9}")
        if ref is not None and corr is not None and corr < CORR_FLOOR:
            decorr.append((t.name, corr))

    # every sidecar key that should have a home in the head
    have = {t.name[len(prefix):] for t in head}
    for suffix in HEAD_TO_SIDECAR:
        if suffix not in have:
            missing.append(suffix)

    print()
    ok = True
    if len(head) != HEAD_COUNT:
        ok = False
        print(f"WARNING: head has {len(head)} tensors, expected {HEAD_COUNT}")
    if missing:
        ok = False
        print(f"WARNING: head is missing {len(missing)} tensor(s): {missing}")
    if nextn != 1:
        ok = False
        print(f"WARNING: nextn_predict_layers is {nextn}, expected 1")
    if decorr:
        ok = False
        for name, corr in decorr:
            print(f"WARNING: DECORRELATED head tensor {name}: corr {corr:+.6f} < {CORR_FLOOR}")

    if ok:
        print(f"VERDICT: OK - {len(head)} head tensors at blk.{n}, nextn=1"
              + (", correlations >= %.2f" % CORR_FLOOR if side else ""))
        sys.exit(0)
    print(f"VERDICT: BROKEN - do not use this artifact for MTP/spec decoding")
    sys.exit(1)


if __name__ == "__main__":
    main()
