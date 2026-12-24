# Tests for the converter --no-loop-lora flag (plan kvq-no-loop leaf 01).
#
# T1: strip-set classifier table (lora families True, everything else False).
# T2: flag wiring - argparse, write-loop skip, count log line.
# T3: tiny-fixture integration - convert with and without the flag, compare
#     tensor sets, and run check_head.py on the stripped output.

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from conftest import CONVERTER, TOOLS_DIR, HIDDEN, run_converter

sys.path.insert(0, str(CONVERTER.parent))
import convert_looped_qwen35 as conv  # noqa: E402

pytest.importorskip("gguf", reason="in-repo gguf-py must be importable (gguf-py/)")
from gguf import GGUFReader  # noqa: E402

CHECK_HEAD = TOOLS_DIR / "check_head.py"

# T1 table. The strip set must match load_proj_lora in
# src/models/qwen35-looped.cpp exactly: lora_a/lora_b under loop_core.* and
# loop_coda.*, plus the core-only pass_delta/rem_delta siblings. Mixer,
# workspace, trunk and nextn names stay.
LORA_TRUE = [
    "loop_core.0.mlp.up_proj.lora_a",
    "loop_core.3.self_attn.k_proj.pass_delta",
    "loop_core.1.layer.linear_attn.in_proj_qkv.lora_b",
    "loop_core.2.self_attn.v_proj.rem_delta",
    "loop_coda.2.self_attn.q_proj.lora_b",
    "loop_coda.0.mlp.down_proj.lora_a",
]
LORA_FALSE = [
    "loop_core.0.mixer.mix_a",
    "loop_core.0.mixer.gamma_pass",
    "loop_core.0.mixer.dkappa_rem",
    "loop_coda.1.self_attn.q_proj.weight",
    "loop_ws.entry_a",
    "loop_ws.g_mix_pass",
    "blk.0.attn_q.weight",
    "token_embd.weight",
    "output_norm.weight",
    "blk.63.nextn.eh_proj.weight",
    "blk.63.nextn.norm.weight",
]


# --- T1: classifier -------------------------------------------------------------

@pytest.mark.parametrize("name", LORA_TRUE)
def test_classifier_lora_family_true(name):
    assert conv.is_loop_lora_tensor(name) is True


@pytest.mark.parametrize("name", LORA_FALSE)
def test_classifier_non_lora_false(name):
    assert conv.is_loop_lora_tensor(name) is False


# --- T2: flag wiring ------------------------------------------------------------

def test_help_shows_flag():
    proc = subprocess.run([sys.executable, str(CONVERTER), "--help"],
                          capture_output=True, text=True)
    assert proc.returncode == 0
    assert "--no-loop-lora" in proc.stdout


def test_strip_drops_only_lora(base_gguf, synthetic_ckpt, tmp_path):
    base_path, _ = base_gguf
    ckpt, ckpt_json, _ = synthetic_ckpt
    plain = tmp_path / "plain.gguf"
    stripped = tmp_path / "stripped.gguf"
    common = ["--base", base_path, "--ckpt", ckpt, "--ckpt-json", ckpt_json]
    run_converter(common + ["--out", plain])
    proc = run_converter(common + ["--out", stripped, "--no-loop-lora"])
    assert "stripped loop lora:" in proc.stdout

    plain_names = {t.name for t in GGUFReader(str(plain)).tensors}
    strip_names = {t.name for t in GGUFReader(str(stripped)).tensors}
    lora = {n for n in plain_names if conv.is_loop_lora_tensor(n)}
    assert lora, "fixture must contain loop lora tensors"
    assert lora & strip_names == set()
    assert plain_names - lora == strip_names
    # loop structure KV keys stay - only tensors go
    assert GGUFReader(str(stripped)).fields.get("qwen35_looped.loop.count") is not None


# --- T3: tiny-fixture integration -----------------------------------------------

def _build_full_mtp_sidecar(path):
    # the 15-tensor vendor head layout the converter's MTP_MAP targets, so
    # check_head.py finds a complete head block in the converted output
    shapes = {
        "mtp.fc.weight": (2 * HIDDEN, HIDDEN),
        "mtp.norm.weight": (HIDDEN,),
        "mtp.pre_fc_norm_embedding.weight": (HIDDEN,),
        "mtp.pre_fc_norm_hidden.weight": (HIDDEN,),
        "mtp.layers.0.input_layernorm.weight": (HIDDEN,),
        "mtp.layers.0.post_attention_layernorm.weight": (HIDDEN,),
        "mtp.layers.0.self_attn.q_norm.weight": (HIDDEN,),
        "mtp.layers.0.self_attn.k_norm.weight": (HIDDEN,),
        "mtp.layers.0.self_attn.q_proj.weight": (HIDDEN, HIDDEN),
        "mtp.layers.0.self_attn.k_proj.weight": (HIDDEN, HIDDEN),
        "mtp.layers.0.self_attn.v_proj.weight": (HIDDEN, HIDDEN),
        "mtp.layers.0.self_attn.o_proj.weight": (HIDDEN, HIDDEN),
        "mtp.layers.0.mlp.gate_proj.weight": (HIDDEN, HIDDEN),
        "mtp.layers.0.mlp.up_proj.weight": (HIDDEN, HIDDEN),
        "mtp.layers.0.mlp.down_proj.weight": (HIDDEN, HIDDEN),
    }
    rng = np.random.default_rng(7)
    save_file({k: np.ascontiguousarray(rng.standard_normal(s).astype(np.float32))
               for k, s in shapes.items()}, str(path))
    return path


def test_stripped_output_clean_and_head_ok(base_gguf, synthetic_ckpt, tmp_path):
    base_path, _ = base_gguf
    ckpt, ckpt_json, _ = synthetic_ckpt
    mtp = _build_full_mtp_sidecar(tmp_path / "model-mtp.safetensors")
    plain = tmp_path / "plain.gguf"
    stripped = tmp_path / "stripped.gguf"
    common = ["--base", base_path, "--ckpt", ckpt, "--ckpt-json", ckpt_json, "--mtp", mtp]
    run_converter(common + ["--out", plain])
    run_converter(common + ["--out", stripped, "--no-loop-lora"])

    plain_names = [t.name for t in GGUFReader(str(plain)).tensors]
    strip_names = {t.name for t in GGUFReader(str(stripped)).tensors}
    assert not any(conv.is_loop_lora_tensor(n) for n in strip_names)
    kept = [n for n in plain_names if not conv.is_loop_lora_tensor(n)]
    assert len(kept) == len(strip_names)
    assert set(kept) == strip_names

    proc = subprocess.run(
        [sys.executable, str(CHECK_HEAD), str(stripped), "--mtp", str(mtp)],
        capture_output=True, text=True)
    assert proc.returncode == 0, \
        f"check_head failed on stripped output:\n{proc.stdout}\n{proc.stderr}"
    assert "VERDICT: OK" in proc.stdout
