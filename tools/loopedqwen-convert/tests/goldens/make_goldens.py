#!/usr/bin/env python3
"""Issue #20 golden harness generator (scoped).

Two golden layers, one script:

  Layer 1 (oracle): the loop-OVERLAY math formulas from the reference
    looped_qwen38.py (workspace gate, cross-pass mixer, LoopCD-hidden,
    LoRA-apply) evaluated by this script in double precision over fixed
    seeded f32 vectors -> overlay_goldens.json. The C++ test
    (tests/test-looped-golden.cpp) re-runs the same chains through the
    engine's pure helpers and compares. Pure helpers: rel tol 1e-6;
    matvec compositions: rel tol 1e-5 (f32 accumulation vs f64 oracle).

  Layer 2 (regression pin, NO oracle): final logits of the real engine on
    the tiny looped GGUF fixtures at T=1/2/3 (see the --pins-from flow in
    README.md). These are pins of current-HEAD behaviour, not reference
    parity claims. Stored as raw f32 row files + top-8 + sha256 summary.

Stdlib only (no numpy, no torch): a fixed LCG + Box-Muller generate every
vector, so inputs are identical on any machine/Python.

Usage:
  python3 make_goldens.py                     # regenerate layer-1 goldens
  python3 make_goldens.py --pins-from DIR     # also fold engine dumps in
  python3 make_goldens.py --source-rev REV    # record rev in manifest
"""
import argparse
import hashlib
import json
import math
import platform
import struct
import sys
from pathlib import Path

GOLDENS_DIR = Path(__file__).resolve().parent


def norm_arch(a: str) -> str:
    # issue #38: same key space as the C++ test (tests/CMakeLists.txt)
    return {"arm64": "aarch64", "AMD64": "x86_64"}.get(a, a)

N = 64          # synthetic hidden width (matches tiny fixture n_embd)
RANK = 16       # synthetic adapter rank (matches R in make_tiny_gguf.py)
D_OUT = 128     # synthetic mlp width (matches N_FF)
SPAN = 4        # core span (matches tiny fixture core [2,6): mixer runs per core layer)
EPS_MATCH = 1e-6   # rms_match / inv_rms eps (qwen35-looped.cpp:67,99)
EPS_NORM = 1e-5    # rmsnorm eps (tiny fixture layer_norm_rms_epsilon)
T_MAX = 4          # tiny fixture loop.count
N_GEN = 8          # greedy continuation length in layer-2 pins

# ---------------------------------------------------------------------------
# deterministic RNG: LCG -> uniforms -> gaussian (stdlib only)
# ---------------------------------------------------------------------------

class Rng:
    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFF

    def u(self):
        # Numerical Recipes LCG, values in (0,1)
        self.s = (1664525 * self.s + 1013904223) & 0xFFFFFFFF
        return (self.s + 1) / 0x100000000

    def gauss(self, scale=1.0):
        u1 = max(self.u(), 1e-12)
        u2 = self.u()
        return scale * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def vec(self, n, scale=1.0):
        return [f32(self.gauss(scale)) for _ in range(n)]

    def mat(self, rows, cols, scale=1.0):
        return [self.vec(cols, scale) for _ in range(rows)]


def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def vec(rng, scale=0.05):
    return rng.vec(N, scale)


def rvec(rng, n, scale=0.05):
    return rng.vec(n, scale)


# ---------------------------------------------------------------------------
# reference formula chains (double precision over f32-rounded inputs)
# looped_qwen38.py: _rms_match 61-66, WorkspaceEntry 460-492,
# CrossPassMixer 520-541, LoRALinear 397-425, _apply_loop_cd 1298-1313
# ---------------------------------------------------------------------------

def rms_eps(v, eps):
    s = 0.0
    for x in v:
        s += x * x
    return math.sqrt(s / len(v) + eps)


def rms_match(src, ref, eps=EPS_MATCH):
    scale = rms_eps(ref, eps) / rms_eps(src, eps)
    return [f32(x * scale) for x in src]


def inv_rms(v, eps=EPS_MATCH):
    return f32(1.0 / rms_eps(v, eps))


def rmsnorm(v, w, eps=EPS_NORM):
    r = rms_eps(v, eps)
    return [f32((v[i] / r) * w[i]) for i in range(len(v))]


def matvec(A, x):
    # A: [rows][cols] row-major, returns [rows]: y_r = sum_j A[r][j] * x[j]
    out = []
    for row in A:
        s = 0.0
        for a, xv in zip(row, x):
            s += a * xv
        out.append(f32(s))
    return out


def clamp_idx(idx, rows, max_slot):
    # looped_qwen38.py:384-388 / llama-graph.cpp slot clamp
    cap = rows - 1
    if max_slot is not None:
        cap = min(cap, max(0, max_slot))
    return max(0, min(idx, cap))


def workspace_gate(anchor, s_prev, W, p_idx, rem_idx, max_slot):
    """spec section 1: s_hat=rms_match(ns,anchor); gs_eff=tanh(base+rows);
    out = anchor + gs_eff*(s_hat-anchor) + gm_eff*delta."""
    ns = rmsnorm(s_prev, W["norm_s"])
    na = rmsnorm(anchor, W["norm_a"])
    s_hat = rms_match(ns, anchor)
    cat = ns + na                                   # state first, anchor second
    delta = matvec(W["entry_b"], matvec(W["entry_a"], cat))
    gs = [W["g_state_base"][i] + W["g_state_pass"][p_idx][i] + W["g_state_rem"][rem_idx][i]
          for i in range(N)]
    gs_eff = [f32(math.tanh(g)) for g in gs]
    gm = [W["g_mix_base"][i] + W["g_mix_pass"][p_idx][i] + W["g_mix_rem"][rem_idx][i]
          for i in range(N)]
    out = [f32(anchor[i] + gs_eff[i] * (s_hat[i] - anchor[i]) + gm[i] * delta[i])
           for i in range(N)]
    return out, s_hat


def cross_pass_mixer(x, m_prev, W, p_idx, rem_idx, max_slot):
    """spec section 2: u=norm(m_prev); out = x*(1+dk) + g*delta."""
    u = rmsnorm(m_prev, W["mix_norm"])
    delta = matvec(W["mix_b"], matvec(W["mix_a"], u))
    g = [W["gamma"][i] + W["gamma_pass"][p_idx][i] + W["gamma_rem"][rem_idx][i]
         for i in range(N)]
    dk = [W["dkappa"][i] + W["dkappa_pass"][p_idx][i] + W["dkappa_rem"][rem_idx][i]
          for i in range(N)]
    out = [f32(x[i] * (1.0 + dk[i]) + g[i] * delta[i]) for i in range(N)]
    return out


def loopcd_hidden(m_last, m_ref, omega, do_rms_match=True):
    """spec section 4 / _apply_loop_cd: h = m + w*(m-ref); rms_match(h, m)."""
    h = [f32(m_last[i] + omega * (m_last[i] - m_ref[i])) for i in range(N)]
    if do_rms_match and omega != 0.0:
        h = rms_match(h, m_last)
    return h


def lora_apply(base_y, x, A, B, pass_delta, rem_delta, p, r, max_slot, scale, gated):
    """LoRALinear eval path (looped_qwen38.py:397-425) / loop_lora_apply:
    h = A(x); if gated: h *= 1+pd[pi]+rd[ri]; y += scale * B(h)."""
    rank = len(A)
    h = matvec(A, x)
    if gated and p is not None and r is not None:
        pi = clamp_idx(p, len(pass_delta), max_slot)
        ri = clamp_idx(r, len(rem_delta), max_slot)
        h = [f32(h[k] * (1.0 + pass_delta[pi][k] + rem_delta[ri][k])) for k in range(rank)]
    d = matvec(B, h)
    if scale != 1.0:
        d = [f32(v * scale) for v in d]
    return [f32(base_y[i] + d[i]) for i in range(len(base_y))]


def lora_scale(rank, d_in, d_out, alpha):
    eff = min(rank, d_in, d_out) if rank > 0 else 0
    if eff <= 0:
        return 0.0
    return alpha / float(eff) if alpha > 0.0 else 1.0


# ---------------------------------------------------------------------------
# layer-1 fixture emission
# ---------------------------------------------------------------------------

def make_gate_weights(rng):
    oneish = lambda: [f32(1.0 + rng.gauss(0.05)) for _ in range(N)]
    return {
        "eps_norm": EPS_NORM,
        "norm_s": oneish(), "norm_a": oneish(),
        "entry_a": rng.mat(RANK, 2 * N, 0.05), "entry_b": rng.mat(N, RANK, 0.001),
        "g_state_base": rvec(rng, N, 0.02), "g_mix_base": rvec(rng, N, 0.02),
        "g_state_pass": rng.mat(T_MAX - 2, N, 0.05), "g_state_rem": rng.mat(T_MAX - 2, N, 0.05),
        "g_mix_pass": rng.mat(T_MAX - 2, N, 0.05), "g_mix_rem": rng.mat(T_MAX - 2, N, 0.05),
    }


def make_mixer_weights(rng):
    return {
        "eps_norm": EPS_NORM,
        "mix_norm": [f32(1.0 + rng.gauss(0.05)) for _ in range(N)],
        "mix_a": rng.mat(RANK, N, 0.05), "mix_b": rng.mat(N, RANK, 0.001),
        "gamma": rvec(rng, N, 0.02), "dkappa": rvec(rng, N, 0.02),
        "gamma_pass": rng.mat(T_MAX - 2, N, 0.05), "gamma_rem": rng.mat(T_MAX - 2, N, 0.05),
        "dkappa_pass": rng.mat(T_MAX - 2, N, 0.05), "dkappa_rem": rng.mat(T_MAX - 2, N, 0.05),
    }


def build_overlay_goldens():
    rng = Rng(20)
    goldens: dict = {"meta": {
        "oracle": "python double-precision math over f32-rounded inputs, "
                  "formulas from looped_qwen38.py sections 1/2/4/5 (see README)",
        "seed": 20, "n": N, "rank": RANK, "t_max": T_MAX,
        "eps_rms_match": EPS_MATCH, "eps_rmsnorm": EPS_NORM,
        "tol_pure": 1e-6, "tol_composed": 1e-5,
    }}

    # -- pure helper cases ------------------------------------------------
    rms_cases = []
    for name, mk in [("gauss", lambda: vec(rng, 0.5)),
                     ("wide", lambda: vec(rng, 8.0)),
                     ("zero_row", lambda: [0.0] * N)]:
        m = mk() if name != "zero_row" else [0.0] * N
        ref = vec(rng, 0.5)
        rms_cases.append({"case": name, "m": m, "ref": ref, "out": rms_match(m, ref)})
    # zero m: scale floors to finite (eps), out must be all-zero
    goldens["rms_match"] = rms_cases

    inv_cases = []
    for name in ("gauss", "wide", "zero"):
        v = vec(rng, 0.5) if name == "gauss" else vec(rng, 4.0) if name == "wide" else [0.0] * N
        inv_cases.append({"case": name, "v": v, "inv": inv_rms(v)})
    goldens["inv_rms"] = inv_cases

    mix_cases = []
    xf, dk, g, delta = vec(rng, 0.5), vec(rng, 0.03), vec(rng, 0.03), vec(rng, 0.5)
    out = [f32(xf[i] * (1.0 + dk[i]) + g[i] * delta[i]) for i in range(N)]
    mix_cases.append({"case": "full", "xf": xf, "dk": dk, "g": g, "delta": delta, "out": out})
    zero = [0.0] * N
    out_id = [f32(xf[i] * (1.0 + 0.0) + 0.0 * 0.0) for i in range(N)]
    mix_cases.append({"case": "identity_dk0_g0", "xf": xf, "dk": zero, "g": zero,
                      "delta": vec(rng, 0.5), "out": out_id})
    goldens["cross_pass_mixer"] = mix_cases

    # extrapolate/LoopCD: omega in {0, 0.15, 0.25}, ref = m_0 vs m_penult variant
    ext_cases = []
    m_last = vec(rng, 0.5)
    m_ref_first = vec(rng, 0.5)     # stands in for m_0
    m_ref_penult = vec(rng, 0.5)    # stands in for m_{T-2}
    for w, ref, tag in [(0.0, m_ref_first, "omega0_identity"),
                        (0.25, m_ref_first, "T2_ref_m0_omega0.25"),
                        (0.15, m_ref_penult, "T3_ref_m_penult_omega0.15")]:
        ext_cases.append({"case": tag, "m_last": m_last, "m_ref": ref,
                          "omega": w, "out": loopcd_hidden(m_last, ref, w)})
    goldens["loopcd_extrapolate"] = ext_cases

    # -- LoRA scale grid (looped_lora_scale) --------------------------------
    grid = []
    for rank, d_in, d_out, alpha, tag in [
            (16, 64, 128, 32.0, "alpha_over_rank"),
            (16, 64, 128, 0.0, "alpha0_unscaled"),
            (16, 64, 128, -1.0, "alpha_neg_unscaled"),
            (0, 64, 128, 32.0, "rank0_dead"),
            (64, 32, 128, 32.0, "eff_rank_d_in"),
            (256, 64, 32, 32.0, "eff_rank_d_out"),
            (4, 4, 4, 8.0, "eff_rank_min4")]:
        grid.append({"case": tag, "rank": rank, "d_in": d_in, "d_out": d_out,
                     "alpha": alpha, "scale": lora_scale(rank, d_in, d_out, alpha)})
    goldens["lora_scale_grid"] = grid

    # -- LoRA apply cases ---------------------------------------------------
    lora_cases = []
    x = vec(rng, 0.5)
    A = rng.mat(RANK, N, 0.05)
    B = rng.mat(D_OUT, RANK, 0.001)
    pd = rng.mat(T_MAX - 2, RANK, 0.10)
    rd = rng.mat(T_MAX - 2, RANK, 0.10)
    base_y = rvec(rng, D_OUT, 0.5)
    sc = lora_scale(RANK, N, D_OUT, 32.0)   # 2.0
    lora_cases.append({"case": "core_gated_p0r1", "gated": True, "p": 0, "r": 1,
                       "max_slot": 2, "scale": sc, "x": x, "A": A, "B": B,
                       "pd": pd, "rd": rd, "base_y": base_y,
                       "out": lora_apply(base_y, x, A, B, pd, rd, 0, 1, 2, sc, True)})
    # pass index beyond rows: clamp to cap=min(rows-1,max_slot)=2
    lora_cases.append({"case": "core_gated_p_clamped", "gated": True, "p": 5, "r": 9,
                       "max_slot": 2, "scale": sc, "x": x, "A": A, "B": B,
                       "pd": pd, "rd": rd, "base_y": base_y,
                       "out": lora_apply(base_y, x, A, B, pd, rd, 5, 9, 2, sc, True)})
    # coda / ungated (pass-0 style: no gate rows)
    lora_cases.append({"case": "coda_ungated", "gated": False, "p": None, "r": None,
                       "max_slot": 0, "scale": sc, "x": x, "A": A, "B": B,
                       "pd": pd, "rd": rd, "base_y": base_y,
                       "out": lora_apply(base_y, x, A, B, None, None, None, None, 0, sc, False)})
    # T=1 coda inactive: hook never runs -> output is base_y bit-exact
    # T=1 coda-inactive: the hook never runs (reference windows); expressed
    # for the formula chain as scale=0 -> delta exactly zero, out == base_y.
    lora_cases.append({"case": "t1_coda_inactive", "gated": False, "p": None, "r": None,
                       "max_slot": 0, "scale": 0.0, "x": x, "A": A, "B": B,
                       "pd": pd, "rd": rd, "base_y": base_y, "out": base_y,
                       "note": "delta zero: reference windows keep T=1 LoRA-free"})
    goldens["lora_apply"] = lora_cases

    # -- full pass chains (gate + 4 mixers + LoopCD), T=2 / T=3 / T3 no-think --
    anchor = vec(rng, 0.5)
    m0 = vec(rng, 0.5)                     # output of pass-0 core span (opaque layer)
    max_slot = T_MAX - 2
    omega_t2, omega_t3 = 0.25, 0.15        # tiny fixture think_omega_t2/t3
    chains = []
    for T, omega, think in [(2, omega_t2, True), (3, omega_t3, True), (3, omega_t3, False)]:
        gW = make_gate_weights(rng)
        cW = [make_mixer_weights(rng) for _ in range(SPAN)]  # one per core_i
        m_list = [m0]
        stages = []
        cur = None
        for p in range(1, T):
            p_idx = min(p - 1, max_slot)
            rem_idx = min(T - 1 - p, max_slot)
            g_out, s_hat = workspace_gate(anchor, m_list[-1], gW, p_idx, rem_idx, max_slot)
            stages.append({"stage": f"gate_p{p}", "p_idx": p_idx, "rem_idx": rem_idx,
                           "in_m_prev": m_list[-1], "s_hat": s_hat, "out": g_out})
            cur = g_out
            for i in range(SPAN):
                in_x = cur
                cur = cross_pass_mixer(cur, m_list[-1], cW[i], p_idx, rem_idx, max_slot)
                stages.append({"stage": f"mixer_p{p}_i{i}", "core_i": i,
                               "p_idx": p_idx, "rem_idx": rem_idx,
                               "in_x": in_x, "out": cur, "in_m_prev": m_list[-1]})
            m_list.append(cur)
        m_ref = m_list[0] if T == 2 else m_list[-2]
        w_eff = omega if think else 0.0
        final = loopcd_hidden(m_list[-1], m_ref, w_eff)
        stages.append({"stage": "loopcd", "omega": w_eff, "thinking": think,
                       "in_m_last": m_list[-1], "in_m_ref": m_ref, "out": final})
        chains.append({"T": T, "thinking": think, "anchor": anchor, "m0": m0,
                       "gate_W": gW, "mixer_W": cW, "max_slot": max_slot,
                       "stages": stages, "final": final})
    goldens["pass_chains"] = chains
    return goldens


# ---------------------------------------------------------------------------
# layer-2 pins: fold raw dumps from test-looped-golden --gen-dumps
# ---------------------------------------------------------------------------

PIN_CASES = [
    ("nz_t1", 1, False, True),        # (name, T, disable_lora, thinking)
    ("nz_t2", 2, False, True),
    ("nz_t3", 3, False, True),
    ("nz_t3_nothink", 3, False, False),
    ("mix_t2", 2, False, True),       # mixer fixture (zero-LoRA), nonzero mixer
    ("loop_t2", 2, False, True),      # all-zero overlay fixture
]


def fold_pins(pins_from: Path, arch: str):
    cases = []
    rows_dir = GOLDENS_DIR / f"rows-{arch}"
    rows_dir.mkdir(exist_ok=True)
    for name, T, dis, think in PIN_CASES:
        raw = pins_from / f"{name}.f32"
        if not raw.exists():
            raise SystemExit(f"missing dump {raw}; run test-looped-golden --gen-dumps first")
        blob = raw.read_bytes()
        n_vocab = struct.unpack_from("<i", blob, 0)[0]
        logits = list(struct.unpack_from(f"<{n_vocab}f", blob, 4))
        toks = list(struct.unpack_from(f"<{N_GEN}i", blob, 4 + 4 * n_vocab))
        order = sorted(range(n_vocab), key=lambda i: -logits[i])[:8]
        fixture = {"nz_t1": "nonzero", "nz_t2": "nonzero", "nz_t3": "nonzero",
                   "nz_t3_nothink": "nonzero", "mix_t2": "mixer", "loop_t2": "looped"}[name]
        cases.append({"name": name, "fixture": fixture, "T": T,
                      "disable_lora": dis, "thinking": think,
                      "n_vocab": n_vocab, "top8_ids": order,
                      "top8_vals": [f32(logits[i]) for i in order],
                      "sha256_row": hashlib.sha256(blob[4:4 + 4 * n_vocab]).hexdigest(),
                      "gen_tokens": toks})
        (rows_dir / f"{name}.f32").write_bytes(blob[4:4 + 4 * n_vocab])
    return cases


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(GOLDENS_DIR), help="goldens directory")
    ap.add_argument("--pins-from", help="directory with engine --gen-dumps .f32 files")
    ap.add_argument("--arch", default=platform.machine(),
                    help="CPU arch tag for the folded pins (issue #38; default platform.machine())")
    ap.add_argument("--source-rev", default="unknown", help="git rev of engine build used for pins")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    goldens = build_overlay_goldens()
    (out / "overlay_goldens.json").write_text(json.dumps(goldens) + "\n")

    (out / "inputs.json").write_text(json.dumps({
        "purpose": "fixed engine inputs for layer-2 pins",
        "prompt_tokens": [1, 2, 3, 4],
        "n_ctx": 64, "n_batch": 32, "n_gpu_layers": 0,
        "greedy_gen": N_GEN,
        "tiny_fixture": {"n_phys": 8, "core": [2, 6], "t_max": T_MAX,
                         "n_embd": N, "omega_t2": 0.25, "omega_t3": 0.15,
                         "lora_rank": 16, "lora_alpha": 32.0,
                         "ssm_head_dim": 16},
        "pin_cases": [{"name": n, "T": T, "thinking": th} for n, T, d, th in PIN_CASES],
    }, indent=1) + "\n")

    pins = None
    if args.pins_from:
        arch = norm_arch(args.arch)
        cases = fold_pins(Path(args.pins_from), arch)
        # issue #38: merge into the per-arch manifest; other arches' sets stay
        pins_path = out / "engine_pins.json"
        doc = json.loads(pins_path.read_text()) if pins_path.exists() else {}
        doc.setdefault("meta", {"kind": "engine regression pins (NOT a reference oracle)",
                                "generated_by": "test-looped-golden --dump + make_goldens.py --pins-from",
                                "dtype": "float32", "endian": "little", "n_gen": N_GEN})
        doc.setdefault("arches", {})[arch] = {"source_rev": args.source_rev,
                                              "generated_on": platform.platform(),
                                              "cases": cases}
        pins = doc
        (out / "engine_pins.json").write_text(json.dumps(doc) + "\n")

    manifest = {"files": {}, "python": sys.version.split()[0],
                "oracle": "stdlib-only double-precision python (no numpy/torch)"}
    for f in ("overlay_goldens.json", "inputs.json", "engine_pins.json"):
        p = out / f
        if p.exists():
            manifest["files"][f] = {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size}
    for rd in sorted(out.glob("rows-*")):
        for f in sorted(rd.glob("*.f32")):
            manifest["files"][f"{rd.name}/{f.name}"] = {
                "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                "bytes": f.stat().st_size}
    if args.pins_from:
        manifest["source_rev"] = args.source_rev
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {out}: overlay_goldens.json"
          + (" + engine_pins.json" if pins else "") + " + manifest.json + inputs.json")


if __name__ == "__main__":
    main()
