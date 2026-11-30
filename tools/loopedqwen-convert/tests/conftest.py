# Fixture builders for the looped-GGUF converter gate tests (leaf 00T).
#
# Builds a synthetic tiny base GGUF (via in-repo gguf-py) and a synthetic ckpt
# safetensors + ckpt-json pair mirroring the real ckpt_200 families at tiny
# scale (n_embd=64, core_steps.0..3, coda.0..1, pass arrays [3, S] i.e.
# T_max=4). No network, no real ckpt download.
#
# Tiny-scale C2 mapping (real-scale shapes in master C2 comments):
#   hidden H=64 (real 5120), mixer_rank=entry_rank=16 (real 128),
#   pass slots 3 (real 7: max_passes 8 -> T_max-1 slots beyond pass 0),
#   core layers 0..3 (real 0..15), coda layers 0..1 (real 0..11).
# mixer_rank/entry_rank are the ONLY C1 values scaled down (they must match
# the synthetic tensor shapes); all other C1 values keep their frozen
# contract values.

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

# gguf-py lives in-repo; import via sys.path (pip install -e gguf-py also works
# and would simply already provide the module).
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

from gguf import GGUFValueType, GGUFWriter, GGMLQuantizationType  # noqa: E402

TOOLS_DIR = REPO_ROOT / "tools" / "loopedqwen-convert"
CONVERTER = TOOLS_DIR / "convert_looped_qwen35.py"

# --- synthetic scale constants -------------------------------------------------
HIDDEN = 64          # tiny n_embd (real 5120)
RANK = 16            # mixer_rank == entry_rank == lora_rank (tiny mixer/entry; real 128)
T_MAX = 4            # ckpt T_max -> loop.count
PASS_SLOTS = 3       # pass arrays [3, S]: slots beyond pass 0 (real 7)
MAX_PASSES = 8
CORE_LAYERS = 4      # core_steps.0..3 (real 0..15)
CODA_LAYERS = 2      # coda.0..1 (real 0..11)

# <proj> -> (in, out) for lora_a [rank, in] / lora_b [out, rank]
PROJ_DIMS = {
    # core linear_attn
    "in_proj_a": (64, 64),
    "in_proj_b": (64, 64),
    "in_proj_qkv": (64, 192),
    "out_proj": (64, 64),
    # core self_attn
    "q_proj": (64, 64),
    "k_proj": (64, 64),
    "v_proj": (64, 64),
    "o_proj": (64, 64),
    # core mlp
    "up_proj": (64, 128),
    "down_proj": (128, 64),
}

# Synthetic ckpt-json. Structure mirrors the real ckpt_200.json: loop_config
# block (fields quoted verbatim from the reference loop_config) + top-level
# T_max. think_omega_t2/t3 + rms_match ride loop_config like the other knobs.
CKPT_CONFIG = {
    "core_start": 24,
    "core_end": 40,
    "num_passes": T_MAX,
    "mode": "gated_workspace",
    "mixer_rank": RANK,
    "entry_rank": RANK,
    "lora_rank": 16,
    "lora_alpha": 32.0,
    "lora_targets": "routing_and_out",
    "coda_lora_rank": 16,
    "coda_lora_layers": 12,
    "per_pass_conditioning": True,
    "fp32_lora_eval": False,
    "enable_dflash_bridges": False,
    "deep_supervision": True,
    "grad_checkpoint": True,
    "max_passes": MAX_PASSES,
    "think_omega_t2": 0.25,
    "think_omega_t3": 0.15,
    "rms_match": True,
}
CKPT_JSON = {"loop_config": CKPT_CONFIG, "T_max": T_MAX, "step": 200}

# C1 expected (key -> (value, GGUF value type)). Byte-exact per master C1;
# mixer_rank/entry_rank scaled to RANK to match the synthetic tensors.
EXPECTED_C1 = {
    "qwen35_looped.loop.start": (24, GGUFValueType.UINT32),
    "qwen35_looped.loop.end": (40, GGUFValueType.UINT32),
    "qwen35_looped.loop.count": (T_MAX, GGUFValueType.UINT32),
    "qwen35_looped.loop.max_passes": (MAX_PASSES, GGUFValueType.UINT32),
    "qwen35_looped.loop.mixer_rank": (RANK, GGUFValueType.UINT32),
    "qwen35_looped.loop.entry_rank": (RANK, GGUFValueType.UINT32),
    "qwen35_looped.loop.lora_rank": (16, GGUFValueType.UINT32),
    "qwen35_looped.loop.lora_alpha": (32.0, GGUFValueType.FLOAT32),
    "qwen35_looped.loop.lora_targets": ("routing_and_out", GGUFValueType.STRING),
    "qwen35_looped.loop.coda_lora_rank": (16, GGUFValueType.UINT32),
    "qwen35_looped.loop.coda_lora_layers": (12, GGUFValueType.UINT32),
    "qwen35_looped.loop.think_omega_t2": (0.25, GGUFValueType.FLOAT32),
    "qwen35_looped.loop.think_omega_t3": (0.15, GGUFValueType.FLOAT32),
    "qwen35_looped.loop.rms_match": (True, GGUFValueType.BOOL),
}
EXPECTED_ARCH = "qwen35_looped"

BASE_ARCH = "qwen35"
# MTP sidecar tensors keep their existing nextn names (C02-1).
MTP_TENSORS = {
    "blk.63.nextn.norm.weight": (HIDDEN,),
    "blk.63.nextn.eh_proj.weight": (2 * HIDDEN, HIDDEN),
    "blk.63.nextn.head.weight": (32, HIDDEN),
}


def _det_array(shape):
    rng = np.random.default_rng(0)
    return rng.standard_normal(shape).astype(np.float32)


def _gguf_name(ckpt_name):
    # C2 rename: ckpt prefix -> GGUF overlay prefix, sub-path unchanged.
    for src, dst in (
        ("workspace_entry.", "loop_ws."),
        ("core_steps.", "loop_core."),
        ("coda.", "loop_coda."),
    ):
        if ckpt_name.startswith(src):
            return dst + ckpt_name[len(src):]
    return ckpt_name


def build_base_gguf(path):
    """Write the synthetic tiny base GGUF; return {name: (raw_bytes, ggml_type)}."""
    w = GGUFWriter(str(path), arch=BASE_ARCH)
    w.add_uint32("qwen35.context_length", 4096)

    tok_embd = _det_array((32, HIDDEN))
    out_norm = np.ones((HIDDEN,), dtype=np.float32)
    w.add_tensor("token_embd.weight", tok_embd)
    w.add_tensor("output_norm.weight", out_norm)

    # Fake-quantized int-packed tensor: Q8_0 blocks (32 elems -> f16 scale +
    # 32 int8 bytes = 34 bytes/row), bytes chosen deterministically.
    rows = 4
    raw = bytearray()
    for i in range(rows):
        raw += struct.pack("<e", 0.25 * (i + 1))
        raw += bytes(((((j * 7) + i) % 127) - 63) & 0xFF for j in range(32))
    q_bytes = bytes(raw)
    qarr = np.frombuffer(q_bytes, dtype=np.uint8).reshape(rows, 34)
    w.add_tensor("blk.0.attn_q.weight", qarr, raw_dtype=GGMLQuantizationType.Q8_0)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    return {
        "token_embd.weight": (tok_embd.tobytes(), GGMLQuantizationType.F32),
        "output_norm.weight": (out_norm.tobytes(), GGMLQuantizationType.F32),
        "blk.0.attn_q.weight": (q_bytes, GGMLQuantizationType.Q8_0),
    }


def build_synthetic_ckpt(ckpt_path, json_path):
    """Write synthetic ckpt safetensors + json; return {gguf_name: shape list}."""
    tensors = {}

    def add(name, shape):
        tensors[name] = _det_array(shape)

    # workspace_entry.* -> loop_ws.*
    ws_families = [
        ("entry_a", (RANK, 2 * HIDDEN)),
        ("entry_b", (HIDDEN, RANK)),
        ("norm_a.weight", (HIDDEN,)),
        ("norm_s.weight", (HIDDEN,)),
        ("g_mix_base", (HIDDEN,)),
        ("g_mix_pass", (PASS_SLOTS, HIDDEN)),
        ("g_mix_rem", (PASS_SLOTS, HIDDEN)),
        ("g_state_base", (HIDDEN,)),
        ("g_state_pass", (PASS_SLOTS, HIDDEN)),
        ("g_state_rem", (PASS_SLOTS, HIDDEN)),
    ]
    for name, shape in ws_families:
        add(f"workspace_entry.{name}", shape)

    # core_steps.N.mixer.* -> loop_core.N.mixer.* ; layer lora per proj
    mixer_families = [
        ("mix_a", (RANK, HIDDEN)),
        ("mix_b", (HIDDEN, RANK)),
        ("norm.weight", (HIDDEN,)),
        ("gamma", (HIDDEN,)),
        ("gamma_pass", (PASS_SLOTS, HIDDEN)),
        ("gamma_rem", (PASS_SLOTS, HIDDEN)),
        ("delta_kappa", (HIDDEN,)),
        ("dkappa_pass", (PASS_SLOTS, HIDDEN)),
        ("dkappa_rem", (PASS_SLOTS, HIDDEN)),
    ]
    for n in range(CORE_LAYERS):
        for name, shape in mixer_families:
            add(f"core_steps.{n}.mixer.{name}", shape)
        for proj, (din, dout) in PROJ_DIMS.items():
            base = f"core_steps.{n}.layer.{proj}"
            add(f"{base}.lora_a", (RANK, din))
            add(f"{base}.lora_b", (dout, RANK))
            add(f"{base}.pass_delta", (PASS_SLOTS, RANK))
            add(f"{base}.rem_delta", (PASS_SLOTS, RANK))

    # coda.N.<proj>.{lora_a, lora_b} -> loop_coda.N.<proj>.*
    for n in range(CODA_LAYERS):
        for proj, (din, dout) in PROJ_DIMS.items():
            base = f"coda.{n}.{proj}"
            add(f"{base}.lora_a", (RANK, din))
            add(f"{base}.lora_b", (dout, RANK))

    save_file(
        {k: np.ascontiguousarray(v) for k, v in tensors.items()},
        str(ckpt_path),
    )
    json_path.write_text(json.dumps(CKPT_JSON, indent=2), encoding="utf-8")

    return {_gguf_name(k): list(v.shape) for k, v in tensors.items()}


def build_mtp_safetensors(path):
    """Write the synthetic MTP sidecar (existing nextn names)."""
    save_file(
        {k: np.ascontiguousarray(_det_array(s)) for k, s in MTP_TENSORS.items()},
        str(path),
    )


def run_converter(args):
    """Invoke the converter CLI per C02-1. Fails with captured output on error.

    RED gate: while the converter module does not exist (leaf 01's job), every
    test fails with an explicit missing-implementation reason instead of an
    environment error."""
    if not CONVERTER.exists():
        raise AssertionError(
            f"RED (missing implementation): converter module {CONVERTER} does not "
            "exist yet - leaf 01 (01-converter-and-arch-keys) must implement it"
        )
    cmd = [sys.executable, str(CONVERTER)] + [str(a) for a in args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"converter exited {proc.returncode} (expected 0)\n"
            f"cmd: {' '.join(cmd)}\n--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}"
        )
    return proc


# --- pytest fixtures ------------------------------------------------------------

@pytest.fixture
def base_gguf(tmp_path):
    path = tmp_path / "base.gguf"
    recorded = build_base_gguf(path)
    return path, recorded


@pytest.fixture
def synthetic_ckpt(tmp_path):
    ckpt = tmp_path / "ckpt_200.safetensors"
    ckpt_json = tmp_path / "ckpt_200.json"
    expected_c2 = build_synthetic_ckpt(ckpt, ckpt_json)
    return ckpt, ckpt_json, expected_c2


@pytest.fixture
def mtp_safetensors(tmp_path):
    path = tmp_path / "model-mtp.safetensors"
    build_mtp_safetensors(path)
    return path
