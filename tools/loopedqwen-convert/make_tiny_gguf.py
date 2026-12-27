#!/usr/bin/env python3
"""Tiny looped-qwen35 GGUF generator (C03-3).

Produces a runnable tiny GGUF in two flavors from one seeded weight set:

  --flavor stock   arch "qwen35", no loop keys/tensors (the T=1 identity base)
  --flavor looped  arch "qwen35_looped" + master C1 loop keys + a minimal
                   loop_ws.* overlay (zero adapters -> extra passes are
                   identity in the gate/mixer math)

Tiny scale: n_phys=8, core [2,6), T_max=4 (n_slots=20), n_embd=64,
n_head=8, n_head_kv=2, full-attn every 4th layer, vocab 128.

The graph-math parity checks (T=1 identity vs stock; T=2/T=3 cross-checks)
run this twice and drive build-looped/bin/llama-cli greedily.
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

from gguf import GGUFWriter, GGUFValueType, GGMLQuantizationType  # noqa: E402

# tiny scale constants (leaf doc note: 8 layers, core 2..5, T_max=4)
N_PHYS = 8
CORE_START = 2
CORE_END = 6
T_MAX = 4
N_EMBD = 64
N_HEAD = 8
N_HEAD_KV = 2
N_FF = 128
VOCAB = 128
CTX = int(__import__("os").environ.get("LOOPED_TINY_CTX", "64"))
N_EMBD_HEAD = 8         # attention head dim (q/k); q width = head*2 per q gate
FULL_ATTN_INTERVAL = 4  # layers 3 and 7 are full attention
SSM_D_STATE = 16        # head dim for GDN; CUDA dispatch covers S_v in {16,32,64,128} (issue #29)
SSM_N_GROUP = 2         # k heads
SSM_DT_RANK = 4         # v heads
SSM_D_CONV = 4

ARCH_KEY_PREFIX = "qwen35_looped.loop"


def seeded(seed):
    rng = np.random.default_rng(seed)
    small = 0.02
    def w(shape):
        return (rng.standard_normal(shape) * small).astype(np.float32)
    return rng, w


def build(flavor, out_path, seed, mrope=False, mtp=False, coda_t1=False):
    rng, w = seeded(seed)
    arch = "qwen35" if flavor == "stock" else "qwen35_looped"
    ww = GGUFWriter(str(out_path), arch=arch)

    # minimal qwen35 hparams (key prefix must match the arch string: the KV
    # name table formats %s as the arch name)
    K = arch
    ww.add_uint32(f"{K}.context_length", CTX)
    ww.add_uint32(f"{K}.embedding_length", N_EMBD)
    ww.add_uint32(f"{K}.feed_forward_length", N_FF)
    ww.add_uint32(f"{K}.attention.head_count", N_HEAD)
    ww.add_uint32(f"{K}.attention.head_count_kv", N_HEAD_KV)
    ww.add_float32(f"{K}.attention.layer_norm_rms_epsilon", 1e-5)
    ww.add_uint32(f"{K}.block_count", N_PHYS)
    rec = [1 if (i + 1) % FULL_ATTN_INTERVAL != 0 else 0 for i in range(N_PHYS)]
    # this gguf-py rejects numpy arrays in add_array; plain lists work
    ww.add_array(f"{K}.attention.recurrent_layers", rec)
    # posmask C6 fixture: sections[0]/[1] > 0 -> use_mrope() true. qwen35's
    # rope_type is IMROPE -> n_pos_per_embd 4; text-only runs expand token
    # positions to [p, p, p, 0], the dims-all-equal case the relax accepts.
    # scaled from the ship [11, 11, 10, 0]: the rope kernel needs
    # sum(sections) <= head dim (8 here), so same-shape smaller values.
    if mrope:
        ww.add_array(f"{K}.rope.dimension_sections", [3, 3, 2, 0])
    else:
        ww.add_array(f"{K}.rope.dimension_sections", [2, 2, 2, 2])
    ww.add_uint32(f"{K}.ssm.conv_kernel", SSM_D_CONV)
    ww.add_uint32(f"{K}.ssm.inner_size", SSM_D_STATE * SSM_DT_RANK)
    ww.add_uint32(f"{K}.ssm.state_size", SSM_D_STATE)
    ww.add_uint32(f"{K}.ssm.time_step_rank", SSM_DT_RANK)
    ww.add_uint32(f"{K}.ssm.group_count", SSM_N_GROUP)
    ww.add_string("general.name", f"tiny-qwen35-{flavor}")

    # minimal tokenizer so llama-cli can load the file. tokens must be valid
    # UTF-8 strings (gpt2 BPE decodes via unicode maps); use printable two-char
    # tokens derived from the id.
    ww.add_string("tokenizer.ggml.model", "gpt2")
    tok = [f"{chr(97 + (i // 26) % 26)}{chr(97 + i % 26)}" for i in range(VOCAB)]
    scores = [-float(i) for i in range(VOCAB)]
    ww.add_array("tokenizer.ggml.tokens", tok)
    ww.add_array("tokenizer.ggml.scores", scores)
    ww.add_array("tokenizer.ggml.token_type", [1] * VOCAB)  # all normal
    merges = [f"{tok[i]} {tok[(i + 1) % VOCAB]}" for i in range(VOCAB - 1)]
    ww.add_array("tokenizer.ggml.merges", merges)

    if flavor == "looped":
        # master C1 keys, tiny-scaled loop window, contract ranks
        ww.add_uint32(f"{ARCH_KEY_PREFIX}.start", CORE_START)
        ww.add_uint32(f"{ARCH_KEY_PREFIX}.end", CORE_END)
        ww.add_uint32(f"{ARCH_KEY_PREFIX}.count", T_MAX)
        ww.add_uint32(f"{ARCH_KEY_PREFIX}.max_passes", 8)
        ww.add_uint32(f"{ARCH_KEY_PREFIX}.mixer_rank", 16)
        ww.add_uint32(f"{ARCH_KEY_PREFIX}.entry_rank", 16)
        ww.add_uint32(f"{ARCH_KEY_PREFIX}.lora_rank", 16)
        ww.add_float32(f"{ARCH_KEY_PREFIX}.lora_alpha", 32.0)
        ww.add_string(f"{ARCH_KEY_PREFIX}.lora_targets", "routing_and_out")
        ww.add_uint32(f"{ARCH_KEY_PREFIX}.coda_lora_rank", 16)
        ww.add_uint32(f"{ARCH_KEY_PREFIX}.coda_lora_layers", 2)
        ww.add_float32(f"{ARCH_KEY_PREFIX}.think_omega_t2", 0.25)
        ww.add_float32(f"{ARCH_KEY_PREFIX}.think_omega_t3", 0.15)
        ww.add_bool(f"{ARCH_KEY_PREFIX}.rms_match", True)
        # gh #69: opt-in coda attach at T=1. Off by default (omitted key);
        # --coda-t1 writes the key so a designated fixture attaches coda at T=1.
        if coda_t1:
            ww.add_bool(f"{ARCH_KEY_PREFIX}.coda_attach_at_t1", True)

    def add(name, arr):
        ww.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))

    # embedding + output (tied via duplication in the loader when output absent)
    tok = rng.standard_normal((VOCAB, N_EMBD)).astype(np.float32) * 0.05
    add("token_embd.weight", tok)
    add("output_norm.weight", np.ones((N_EMBD,), dtype=np.float32))

    # per-layer weights; GDN conv/dt/a/beta/alpha shapes follow qwen35.cpp
    key_dim = SSM_D_STATE * SSM_N_GROUP            # 32
    val_dim = SSM_D_STATE * SSM_DT_RANK            # 64
    conv_dim = key_dim * 2 + val_dim               # 128
    qkv_full = N_EMBD_HEAD * N_HEAD * 2            # attention qkv width w/ q gate
    for il in range(N_PHYS):
        p = f"blk.{il}."
        add(p + "attn_norm.weight", np.ones((N_EMBD,), dtype=np.float32))
        add(p + "post_attention_norm.weight", np.ones((N_EMBD,), dtype=np.float32))
        if rec[il]:
            # gguf-py writes numpy dims reversed (numpy (a,b) -> GGUF ne [b,a]);
            # C++ create_tensor pairs {a,b} need numpy (b,a).
            add(p + "attn_qkv.weight", w((key_dim * 2 + val_dim, N_EMBD)))
            add(p + "attn_gate.weight", w((val_dim, N_EMBD)))
            add(p + "ssm_conv1d.weight", w((conv_dim, SSM_D_CONV)))
            add(p + "ssm_dt.bias", np.zeros((SSM_DT_RANK,), dtype=np.float32))
            add(p + "ssm_a", np.ones((SSM_DT_RANK,), dtype=np.float32))
            add(p + "ssm_beta.weight", w((SSM_DT_RANK, N_EMBD)))
            add(p + "ssm_alpha.weight", w((SSM_DT_RANK, N_EMBD)))
            add(p + "ssm_norm.weight", np.ones((SSM_D_STATE,), dtype=np.float32))
            add(p + "ssm_out.weight", w((N_EMBD, val_dim)))
        else:
            # full-attn qkv = q(with 2x gate) + k_gqa + v_gqa = 128 + 16 + 16 = 160
            add(p + "attn_qkv.weight", w((qkv_full + 4 * N_EMBD_HEAD, N_EMBD)))
            add(p + "attn_output.weight", w((N_EMBD, N_EMBD_HEAD * N_HEAD)))
            add(p + "attn_q_norm.weight", np.ones((N_EMBD_HEAD,), dtype=np.float32))
            add(p + "attn_k_norm.weight", np.ones((N_EMBD_HEAD,), dtype=np.float32))
        add(p + "ffn_gate.weight", w((N_FF, N_EMBD)))
        add(p + "ffn_down.weight", w((N_EMBD, N_FF)))
        add(p + "ffn_up.weight", w((N_FF, N_EMBD)))

    if flavor == "looped":
        if mtp:
            # issue #21 sidecar fixture: one MTP/nextn block at slot n_slots
            # (matches convert_looped_qwen35.py nl = phys + (T_max-1)*span and
            # the looped loader's creation at il = n_layer_all - 1)
            ww.add_uint32(f"{K}.nextn_predict_layers", 1)
        # zero loop adapters: gate/mixer math is identity at any T
        # (spec section 1 zero-init: tanh(0)=0, gm=0 -> out == anchor)
        add("loop_ws.entry_a", np.zeros((16, 2 * N_EMBD), dtype=np.float32))
        add("loop_ws.entry_b", np.zeros((N_EMBD, 16), dtype=np.float32))
        add("loop_ws.norm_a.weight", np.ones((N_EMBD,), dtype=np.float32))
        add("loop_ws.norm_s.weight", np.ones((N_EMBD,), dtype=np.float32))
        add("loop_ws.g_mix_base", np.zeros((N_EMBD,), dtype=np.float32))
        add("loop_ws.g_mix_pass", np.zeros((3, N_EMBD), dtype=np.float32))
        add("loop_ws.g_mix_rem", np.zeros((3, N_EMBD), dtype=np.float32))
        add("loop_ws.g_state_base", np.zeros((N_EMBD,), dtype=np.float32))
        add("loop_ws.g_state_pass", np.zeros((3, N_EMBD), dtype=np.float32))
        add("loop_ws.g_state_rem", np.zeros((3, N_EMBD), dtype=np.float32))

        # per-core mixers + core LoRA (all zero = identity at any T)
        S = N_EMBD
        R = 16
        for i in range(CORE_END - CORE_START):
            p = f"loop_core.{i}.mixer."
            add(p + "mix_a", np.zeros((R, S), dtype=np.float32))
            add(p + "mix_b", np.zeros((S, R), dtype=np.float32))
            add(p + "norm.weight", np.ones((S,), dtype=np.float32))
            add(p + "gamma", np.zeros((S,), dtype=np.float32))
            add(p + "gamma_pass", np.zeros((3, S), dtype=np.float32))
            add(p + "gamma_rem", np.zeros((3, S), dtype=np.float32))
            add(p + "delta_kappa", np.zeros((S,), dtype=np.float32))
            add(p + "dkappa_pass", np.zeros((3, S), dtype=np.float32))
            add(p + "dkappa_rem", np.zeros((3, S), dtype=np.float32))
        # core LoRA projections: module segment follows the slot type as the
        # graph probes it (linear_attn on GDN slots, self_attn on attention
        # slots, mlp on every slot); shapes mirror the ckpt families
        q_dim = N_EMBD_HEAD * N_HEAD * 2
        kv_dim = N_EMBD_HEAD * N_HEAD_KV
        for i in range(CORE_END - CORE_START):
            phys = CORE_START + i
            if rec[phys]:
                groups = [("linear_attn", [
                    ("in_proj_a", S, SSM_DT_RANK), ("in_proj_b", S, SSM_DT_RANK),
                    ("in_proj_qkv", S, key_dim * 2 + val_dim), ("out_proj", val_dim, S)])]
            else:
                groups = [("self_attn", [
                    ("q_proj", S, q_dim), ("k_proj", S, kv_dim),
                    ("v_proj", S, kv_dim), ("o_proj", N_EMBD_HEAD * N_HEAD, S)])]
            groups.append(("mlp", [("up_proj", S, N_FF), ("down_proj", N_FF, S)]))
            for mod, projs in groups:
                for proj, d_in, d_out in projs:
                    base = f"loop_core.{i}.layer.{mod}.{proj}."
                    add(base + "lora_a", np.zeros((R, d_in), dtype=np.float32))
                    add(base + "lora_b", np.zeros((d_out, R), dtype=np.float32))
                    add(base + "pass_delta", np.zeros((3, R), dtype=np.float32))
                    add(base + "rem_delta", np.zeros((3, R), dtype=np.float32))
        # coda lora families (loop_coda.N.<module>.<proj>.{lora_a,lora_b} - no
        # .layer. segment, per the tensor name table; NOT pass-gated), on exit
        # slots end..end+lora_layers-1
        for j in range(2):
            phys_exit = CORE_END + j
            if rec[phys_exit]:
                groups = [("linear_attn", [
                    ("in_proj_a", S, SSM_DT_RANK), ("in_proj_b", S, SSM_DT_RANK),
                    ("in_proj_qkv", S, key_dim * 2 + val_dim), ("out_proj", val_dim, S)])]
            else:
                groups = [("self_attn", [
                    ("q_proj", S, q_dim), ("k_proj", S, kv_dim),
                    ("v_proj", S, kv_dim), ("o_proj", N_EMBD_HEAD * N_HEAD, S)])]
            groups.append(("mlp", [("up_proj", S, N_FF), ("down_proj", N_FF, S)]))
            for mod, projs in groups:
                for proj, d_in, d_out in projs:
                    base = f"loop_coda.{j}.{mod}.{proj}."
                    add(base + "lora_a", np.zeros((R, d_in), dtype=np.float32))
                    add(base + "lora_b", np.zeros((d_out, R), dtype=np.float32))

    if flavor == "stock" and mtp:
        # stock qwen35 MTP block: n_layer() = block_count - nextn = N_PHYS - 1,
        # so the MTP block IS blk.(N_PHYS-1) - the trunk loop already wrote its
        # attn/ffn tensors (layer 7 is full-attn); add only the nextn.* trio.
        # For the issue #21 graph_mtp bit-unchanged proof.
        ww.add_uint32(f"{K}.nextn_predict_layers", 1)
        p = f"blk.{N_PHYS - 1}.nextn."
        add(p + "eh_proj.weight", w((N_EMBD, 2 * N_EMBD)))
        add(p + "enorm.weight", np.ones((N_EMBD,), dtype=np.float32))
        add(p + "hnorm.weight", np.ones((N_EMBD,), dtype=np.float32))

    if flavor == "looped" and mtp:
        # near-zero head columns beyond tokens 0/1: every argmax (target and
        # draft) lands in {0,1}, so the acceptance leg is a fair coin per draft
        # instead of 1/vocab on random weights - acceptance > 0 is then
        # overwhelming, and losslessness still compares draft vs target argmax
        outw = w((2, N_EMBD)) * 4.0
        outw = np.vstack([outw, np.full((VOCAB - 2, N_EMBD), -0.5, dtype=np.float32)])
        add("output.weight", outw)
        # MTP/nextn block tensors at slot n_slots (15-tensor vendor head minus the
        # optional shared_head_norm): what qwen35-looped.cpp load_arch_tensors
        # creates when nextn_predict_layers is 1. Names follow the converter's
        # MTP_MAP targets (attn_output -> wo reads blk.N.attn_output.weight).
        nl = N_PHYS + (T_MAX - 1) * (CORE_END - CORE_START)
        p = f"blk.{nl}."
        add(p + "attn_norm.weight", np.ones((N_EMBD,), dtype=np.float32))
        add(p + "post_attention_norm.weight", np.ones((N_EMBD,), dtype=np.float32))
        add(p + "attn_q_norm.weight", np.ones((N_EMBD_HEAD,), dtype=np.float32))
        add(p + "attn_k_norm.weight", np.ones((N_EMBD_HEAD,), dtype=np.float32))
        # fused qkv like a full-attn trunk block (q w/ gate + k_gqa + v_gqa)
        add(p + "attn_qkv.weight", w((qkv_full + 4 * N_EMBD_HEAD, N_EMBD)))
        add(p + "attn_output.weight", w((N_EMBD, N_EMBD_HEAD * N_HEAD)))
        add(p + "ffn_gate.weight", w((N_FF, N_EMBD)))
        add(p + "ffn_down.weight", w((N_EMBD, N_FF)))
        add(p + "ffn_up.weight", w((N_FF, N_EMBD)))
        # pass-through eh_proj (numpy (n, 2n) -> GGUF ne [2n, n]): the draft head
        # reproduces the target distribution of the staged hidden, so a correctly
        # wired draft accepts. This is an oracle for the WIRING proof (leaf 04:
        # acceptance > 0 on the tiny fixture), not a calibration claim.
        add(p + "nextn.eh_proj.weight",
            np.hstack([np.zeros((N_EMBD, N_EMBD), dtype=np.float32),
                       np.eye(N_EMBD, dtype=np.float32)]))
        add(p + "nextn.enorm.weight", np.ones((N_EMBD,), dtype=np.float32))
        add(p + "nextn.hnorm.weight", np.ones((N_EMBD,), dtype=np.float32))

    ww.write_header_to_file()
    ww.write_kv_data_to_file()
    ww.write_tensors_to_file()
    ww.close()
    print(f"wrote {flavor}: {out_path} ({out_path.stat().st_size} bytes)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output GGUF path")
    ap.add_argument("--flavor", choices=["stock", "looped", "both"], default="both")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mtp", action="store_true",
                    help="looped flavor: add nextn_predict_layers=1 + a 12-tensor "
                         "MTP sidecar block at blk.<n_slots> (issue #21 fixture)")
    ap.add_argument("--mrope", action="store_true",
                    help="posmask C6 fixture: ship rope_sections [11, 11, 10, 0]")
    ap.add_argument("--coda-t1", action="store_true",
                    help="looped flavor: write loop.coda_attach_at_t1=1 (gh #69)")
    args = ap.parse_args()

    out = Path(args.out)
    if args.flavor in ("stock", "both"):
        build("stock", out.with_name(out.stem + "-stock.gguf"), args.seed, args.mrope, args.mtp)
    if args.flavor in ("looped", "both"):
        build("looped", out.with_name(out.stem + "-looped.gguf"), args.seed, args.mrope, args.mtp,
              coda_t1=args.coda_t1)


if __name__ == "__main__":
    main()
