# RED gate tests for the looped-GGUF converter round-trip (leaf 00T).
#
# Pins contract C02-1 (converter CLI), master C1 (metadata keys) and C2
# (overlay tensor names) byte-exactly. Green only when leaf 01's converter
# exists and behaves. Each test docstring names the contract row(s) it pins.

import numpy as np
import pytest

from conftest import (
    CONVERTER,
    EXPECTED_ARCH,
    EXPECTED_C1,
    MTP_TENSORS,
    run_converter,
)

pytest.importorskip("gguf", reason="in-repo gguf-py must be importable (gguf-py/)")
from gguf import GGUFReader  # noqa: E402


def read_gguf(path):
    return GGUFReader(str(path))


def field_scalar(reader, key):
    field = reader.fields.get(key)
    if field is None:
        return None
    return field.contents(0)


def field_string(reader, key):
    field = reader.fields.get(key)
    if field is None:
        return None
    val = field.contents(0)
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return str(val)


def field_type(reader, key):
    field = reader.fields.get(key)
    if field is None:
        return None
    assert len(field.types) == 1, f"expected scalar KV {key}, got array {field.types}"
    return field.types[0]


def tensor_bytes(tensor):
    return bytes(tensor.data)


# --- T2: round-trip ---------------------------------------------------------------

def test_roundtrip_base_tensors_byte_identical(base_gguf, synthetic_ckpt, tmp_path):
    """C02-1: 'copy base tensors verbatim (never requant)'; master C2 note: the
    overlay is quant-agnostic, base tensor data must survive the round-trip
    byte-for-byte."""
    base, recorded = base_gguf
    ckpt, ckpt_json, _ = synthetic_ckpt
    out = tmp_path / "out.gguf"
    run_converter(
        [
            "--base", base,
            "--ckpt", ckpt,
            "--ckpt-json", ckpt_json,
            "--out", out,
        ]
    )
    reader = read_gguf(out)
    names = {t.name for t in reader.tensors}
    for name, (raw, ggml_type) in recorded.items():
        assert name in names, f"base tensor {name} missing from output GGUF"
        t = next(t for t in reader.tensors if t.name == name)
        assert tensor_bytes(t) == raw, f"base tensor {name} data changed in round-trip"
        assert int(t.tensor_type) == int(ggml_type), (
            f"base tensor {name} ggml type changed: {t.tensor_type} != {ggml_type}"
        )


# --- T3: C1 key exactness ---------------------------------------------------------

def test_c1_metadata_keys(base_gguf, synthetic_ckpt, tmp_path):
    """C1 rows (byte-exact keys + values):
    qwen35_looped.loop.start == 24 u32, .loop.end == 40 u32 (exclusive),
    .loop.count == T_max u32, .loop.max_passes == 8 u32, .loop.mixer_rank u32,
    .loop.entry_rank u32, .loop.lora_rank == 16 u32, .loop.lora_alpha == 32.0 f32,
    .loop.lora_targets == 'routing_and_out' string, .loop.coda_lora_rank == 16 u32,
    .loop.coda_lora_layers == 12 u32, .loop.think_omega_t2 == 0.25 f32 (ref=first),
    .loop.think_omega_t3 == 0.15 f32 (ref=prev), .loop.rms_match == true bool."""
    base, _ = base_gguf
    ckpt, ckpt_json, _ = synthetic_ckpt
    out = tmp_path / "out.gguf"
    run_converter(["--base", base, "--ckpt", ckpt, "--ckpt-json", ckpt_json, "--out", out])
    reader = read_gguf(out)

    for key, (value, vtype) in EXPECTED_C1.items():
        assert key in reader.fields, f"C1 key missing: {key}"
        assert int(field_type(reader, key)) == int(vtype), (
            f"C1 key {key} has wrong GGUF type {field_type(reader, key)}, expected {vtype}"
        )
        got = field_scalar(reader, key)
        if isinstance(value, str):
            got = field_string(reader, key)
            assert got == value, f"C1 key {key}: {got!r} != {value!r}"
        elif isinstance(value, bool):
            assert bool(got) == value, f"C1 key {key}: {got} != {value}"
        elif isinstance(value, float):
            assert float(got) == pytest.approx(value), f"C1 key {key}: {got} != {value}"
        else:
            assert int(got) == value, f"C1 key {key}: {got} != {value}"

    arch = field_string(reader, "general.architecture")
    assert arch == EXPECTED_ARCH, (
        f"general.architecture must be rewritten to {EXPECTED_ARCH!r}, got {arch!r}"
    )


# --- T4: C2 tensor-name exactness + shapes ---------------------------------------

def test_c2_tensor_names_and_shapes(base_gguf, synthetic_ckpt, tmp_path):
    """C2 rows (ckpt -> GGUF rename, tiny-scale shapes):
    workspace_entry.* -> loop_ws.* (entry_a [rank,2H], entry_b [H,rank],
    norm_a/norm_s/g_mix_base/g_state_base [H], g_mix_pass/rem + g_state_pass/rem
    [3,H]); core_steps.N.* -> loop_core.N.* (mixer mix_a [rank,H], mix_b [H,rank],
    norm.weight/gamma/delta_kappa [H], gamma/dkappa pass/rem [3,H];
    layer.<proj>.lora_a [rank,in], lora_b [out,rank], pass_delta/rem_delta [3,rank]);
    coda.N.<proj>.{lora_a, lora_b} -> loop_coda.N.<proj>.*. No ckpt names survive."""
    base, _ = base_gguf
    ckpt, ckpt_json, expected_c2 = synthetic_ckpt
    out = tmp_path / "out.gguf"
    run_converter(["--base", base, "--ckpt", ckpt, "--ckpt-json", ckpt_json, "--out", out])
    reader = read_gguf(out)
    by_name = {t.name: t for t in reader.tensors}

    # Every expected C2 overlay tensor present; reader ne = reversed(numpy
    # shape) per gguf-py dim convention (real-ckpt orientation, no transpose)
    for name, shape in expected_c2.items():
        assert name in by_name, f"C2 tensor missing: {name}"
        got = list(by_name[name].shape)
        assert got == list(reversed(shape)), f"C2 tensor {name} shape {got} != expected {list(reversed(shape))}"

    # No unprefixed ckpt-family names leak through (rename is mandatory)
    leaked = [
        t.name
        for t in reader.tensors
        if t.name.startswith(("workspace_entry.", "core_steps.", "coda."))
    ]
    assert not leaked, f"ckpt-prefixed tensor names leaked into GGUF: {leaked[:8]}"

    # Every overlay tensor stored f32 per C2 storage note (converter --dtype
    # default f16 is for overlay storage; ckpt arrays are f32 and the C2 table
    # says F32 - assert the storage dtype here is not silently downcast)
    # NOTE: --dtype governs storage; do not pin dtype byte-width here beyond
    # element count consistency with shape (byte length = prod(shape)*itemsize).
    for name, shape in expected_c2.items():
        nbytes = np.prod(shape) * 4  # f32
        t = by_name[name]
        assert t.data.nbytes == nbytes, (
            f"C2 tensor {name}: stored {t.data.nbytes} bytes, expected f32 {nbytes}"
        )


# --- T5: quant survival -----------------------------------------------------------

def test_fake_quant_tensor_survives_bytes(base_gguf, synthetic_ckpt, tmp_path):
    """C1 note / orchestrator: 'PTQ1_0 overlay: converter never touches existing
    tensor data, so ternary GGUFs work unchanged' - the fake-quantized int-packed
    base tensor (Q8_0 blocks) must round-trip byte-identical, ggml type intact."""
    base, recorded = base_gguf
    ckpt, ckpt_json, _ = synthetic_ckpt
    out = tmp_path / "out.gguf"
    run_converter(["--base", base, "--ckpt", ckpt, "--ckpt-json", ckpt_json, "--out", out])
    reader = read_gguf(out)
    q = next(t for t in reader.tensors if t.name == "blk.0.attn_q.weight")
    raw, ggml_type = recorded["blk.0.attn_q.weight"]
    assert tensor_bytes(q) == raw, "fake-quantized tensor bytes were modified"
    assert int(q.tensor_type) == int(ggml_type), (
        f"fake-quantized tensor type {q.tensor_type} != {ggml_type}"
    )


# --- T6: MTP optional tensors -----------------------------------------------------

def test_mtp_tensors_present_with_flag(base_gguf, synthetic_ckpt, mtp_safetensors, tmp_path):
    """C02-1: '--mtp PATH # optional model-mtp.safetensors (calibrated head,
    v3.1.2)'; 'optional MTP tensors under their existing nextn names'."""
    base, _ = base_gguf
    ckpt, ckpt_json, _ = synthetic_ckpt
    out = tmp_path / "out.gguf"
    run_converter(
        [
            "--base", base,
            "--ckpt", ckpt,
            "--ckpt-json", ckpt_json,
            "--mtp", mtp_safetensors,
            "--out", out,
        ]
    )
    reader = read_gguf(out)
    by_name = {t.name: t for t in reader.tensors}
    for name, shape in MTP_TENSORS.items():
        assert name in by_name, f"MTP tensor missing with --mtp: {name}"
        assert [int(x) for x in by_name[name].shape] == [int(x) for x in reversed(shape)], (
            f"MTP tensor {name} shape {list(by_name[name].shape)} != {list(reversed(shape))}"
        )


def test_mtp_tensors_absent_without_flag(base_gguf, synthetic_ckpt, tmp_path):
    """C02-1: --mtp is optional; conversion must succeed without it and no
    nextn-named tensors may appear."""
    base, _ = base_gguf
    ckpt, ckpt_json, _ = synthetic_ckpt
    out = tmp_path / "out.gguf"
    run_converter(["--base", base, "--ckpt", ckpt, "--ckpt-json", ckpt_json, "--out", out])
    reader = read_gguf(out)
    nextn = [t.name for t in reader.tensors if "nextn" in t.name]
    assert not nextn, f"nextn tensors present without --mtp: {nextn}"


# --- C02-1 CLI surface (arg plumbing) ---------------------------------------------

def test_cli_requires_all_mandatory_args(tmp_path):
    """C02-1 CLI shape: --base, --ckpt, --ckpt-json, --out are mandatory;
    --mtp and --dtype are optional (--dtype default f16). Converter must reject
    invocations missing a mandatory flag."""
    assert CONVERTER.exists(), (
        f"RED (missing implementation): converter {CONVERTER} not present"
    )
    import subprocess
    import sys

    cmd = [sys.executable, str(CONVERTER), "--out", str(tmp_path / "x.gguf")]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode != 0, (
        "converter accepted an invocation missing --base/--ckpt/--ckpt-json"
    )
