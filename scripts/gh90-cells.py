#!/usr/bin/env python3
"""gh90 cells: prefix-reuse gate verification on one booted server.

order: IL interleave (ws40-class contamination probe) -> C2 re-send -> C6 append.
Each request row records timings + cache_n + output sha; log markers capture the
server's reuse decisions. A crash mid-arm is caught and recorded as CRASH.
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

ARM   = os.environ["G9_ARM"]
PORT  = int(os.environ["G9_PORT"])
OUT   = os.environ["G9_OUT"]
BASE  = f"http://127.0.0.1:{PORT}"
LOG   = f"{OUT}/server.{ARM}.log"
TSV   = f"{OUT}/results.tsv"

def row(cell, metric, value, note=""):
    ts = time.strftime("%FT%TZ", time.gmtime())
    note = note.replace("\t", " ").replace("\n", " ")[:300]
    with open(TSV, "a") as f:
        f.write(f"{ts}\t{cell}\t{metric}\t{value}\t{note}\n")
    print(f"{cell} {metric} {value}", flush=True)

def post(path, payload, timeout=2400):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0

def sha(t):
    return hashlib.sha256(t.encode("utf-8", "replace")).hexdigest()[:16]

def logsize():
    try: return os.path.getsize(LOG)
    except OSError: return 0

def newlog(off):
    with open(LOG) as f:
        f.seek(off); return f.read()

def alive():
    try:
        pid = int(open(f"{OUT}/server.pid").read().strip())
        os.kill(pid, 0)
        return True
    except Exception:
        return False

MARKERS = ("forcing full prompt", "after context reuse", "gh90 experiment",
           "selected slot by LCP", "rewound recurrent state", "cached n_tokens")

def chat(messages, cache, tag, ngen=32):
    off = logsize()
    payload = {"messages": messages, "temperature": 0, "seed": 42,
               "max_tokens": ngen, "cache": cache, "stream": False}
    d, wall = post("/v1/chat/completions", payload)
    delta = newlog(off)
    ch = d["choices"][0]["message"]
    text = (ch.get("content") or "") + "\n" + (ch.get("reasoning_content") or "")
    t = d.get("timings", {})
    row(tag, "result", f"wall_s={wall:.1f}",
        f"prompt_n={t.get('prompt_n','?')} prompt_ms={t.get('prompt_ms','?')} "
        f"cache_n={t.get('cache_n','?')} predicted_n={t.get('predicted_n','?')} "
        f"tg_tps={t.get('predicted_per_second','?')} out_sha={sha(text)}")
    for mk in MARKERS:
        for line in delta.splitlines():
            if mk in line:
                row(tag, "logmarker", mk.upper().replace(" ", "_"), line.strip()[:200])
                break
    return text, t.get("prompt_ms", -1)

def guard(fn, name):
    try:
        return fn()
    except Exception as e:
        row(name, "error", repr(e)[:150], "server_alive=" + str(alive()))
        if not alive():
            row(ARM, "status", "CRASH", f"died during {name}")
            return "CRASHED"
        return None

def erase_all():
    try:
        post("/slots?action=erase", {}, timeout=120)
    except Exception:
        pass

prefix = open(os.environ["G9_PREFIX"]).read()
SUF = "\n\nGiven the records above, state in one short paragraph what was tracked. Answer:"
P = prefix + SUF

# ---------- IL: 8-request interleave, distinct prompts, cache on (ws40-class probe) ----------
def do_il():
    msgs_all = json.load(open(os.environ["G9_LCB"]))
    order = sorted(msgs_all.keys())[:8]
    shas = {}
    for q in order:
        off = logsize()
        d, wall = post("/v1/chat/completions",
                       {"messages": msgs_all[q], "max_tokens": 256, "temperature": 0,
                        "seed": 42, "cache_prompt": True, "stream": False}, timeout=3600)
        ch = d["choices"][0]["message"]
        text = (ch.get("content") or "") + "\n" + (ch.get("reasoning_content") or "")
        s = sha(text)
        shas[q] = s
        row(f"IL.{q}", "result", f"wall_s={wall:.1f}",
            f"sha={s} len={len(text)} comp_n={d.get('usage',{}).get('completion_tokens',-1)}")
        for line in newlog(off).splitlines():
            if "forcing full prompt" in line:
                row(f"IL.{q}", "logmarker", "FORCING", line.strip()[:160]); break
    vals = list(shas.values())
    dup = len(vals) != len(set(vals))
    row("IL", "contamination", "FAIL-POISON" if dup else "PASS",
        f"{len(shas)} reqs, {len(set(vals))} distinct shas")
    json.dump(shas, open(f"{OUT}/il-shas.{ARM}.json", "w"))

# ---------- C2: same 16K prompt re-sent 3x (the #90 symptom cell) ----------
def do_c2():
    erase_all(); time.sleep(1)
    out = {}
    r1, ms1 = chat([{"role": "user", "content": P}], True, f"C2.r1-cold")
    out["r1"] = (sha(r1), ms1)
    r2, ms2 = chat([{"role": "user", "content": P}], True, f"C2.r2-same")
    out["r2"] = (sha(r2), ms2)
    r3, ms3 = chat([{"role": "user", "content": P}], True, f"C2.r3-same")
    out["r3"] = (sha(r3), ms3)
    if "r2" in out and "r3" in out:
        row("C2", "byte_identity_r2r3", "PASS" if out["r2"][0] == out["r3"][0] else "FAIL",
            f"r2={out['r2'][0]} r3={out['r3'][0]}")
    if "r1" in out and "r2" in out:
        row("C2", "byte_identity_cold_warm", "PASS" if out["r1"][0] == out["r2"][0] else "FAIL",
            f"cold={out['r1'][0]} warm={out['r2'][0]}")
    if "r1" in out and "r2" in out and out["r1"][1] > 0:
        ratio = out["r1"][1] / max(out["r2"][1], 0.001)
        row("C2", "ttft_ratio_cold_warm", f"{ratio:.2f}",
            f"cold_ms={out['r1'][1]:.0f} warm_ms={out['r2'][1]:.0f}")

# ---------- C6: true same-seq continuation (messages + assistant turn + new user msg) ----------
def do_c6():
    erase_all(); time.sleep(1)
    r1, ms1 = chat([{"role": "user", "content": P}], True, "C6.r1-first")
    # continuation: replay history verbatim (assistant content = what r1 returned)
    msgs2 = [{"role": "user", "content": P},
             {"role": "assistant", "content": r1.split("\n")[-1] if r1 else "recorded data"},
             {"role": "user", "content": "Now name the single most likely source dataset these notes came from. Answer:"}]
    r2, ms2 = chat(msgs2, True, "C6.r2-append")
    r3, ms3 = chat(msgs2, True, "C6.r3-append-again")
    if ms1 > 0:
        row("C6", "ttft_ratio_r1_r2", f"{ms1/max(ms2,0.001):.2f}",
            f"r1_ms={ms1:.0f} r2_ms={ms2:.0f}")
    row("C6", "byte_identity_r2r3", "PASS" if sha(r2) == sha(r3) else "FAIL",
        f"r2={sha(r2)} r3={sha(r3)}")
    # cold reference for determinism: erase, send msgs2 in one fresh prefill
    erase_all(); time.sleep(2)
    rc, msc = chat(msgs2, True, "C6.r4-cold-ref")
    row("C6", "byte_identity_warm_cold", "PASS" if sha(r2) == sha(rc) else "FAIL",
        f"warm={sha(r2)} cold={sha(rc)}")

guard(do_il, "IL")
if alive() and guard(do_c2, "C2") != "CRASHED":
    pass
if alive():
    guard(do_c6, "C6")

row(ARM, "status", "ALIVE" if alive() else "CRASHED")
print("cells done", flush=True)
