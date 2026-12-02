#!/usr/bin/env python3
"""Dump tensor names, ggml types and shapes for head/nextn tensors in a GGUF."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
import gguf  # noqa: E402


def head_names(reader):
    out = []
    for t in reader.tensors:
        n = t.name
        if ".nextn." in n or n.startswith("blk.64.") or n.startswith("blk.112."):
            out.append(t)
    return out


def main():
    path = sys.argv[1]
    reader = gguf.GGUFReader(path)
    arch = reader.fields.get("general.architecture")
    print("file:", path)
    print("arch:", arch.contents() if arch else None)
    print("n_tensors:", len(reader.tensors))
    print("n_kv:", len(reader.fields))
    print("--- head/nextn tensors ---")
    for t in head_names(reader):
        print(f"  {t.name:<44} type={t.tensor_type:<3} "
              f"ne={list(t.data.shape)} nbytes={t.data.nbytes}")
    print("--- nextn/head KV keys ---")
    for k, f in reader.fields.items():
        kl = k.lower()
        if "nextn" in kl or "head" in kl:
            try:
                v = f.contents()
            except Exception as e:
                v = f"<{e}>"
            print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
