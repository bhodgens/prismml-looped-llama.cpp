#!/usr/bin/env python3
# pf-rearm run3 canaries (plans/kvq-pf-rearm leaf 02): prove re-arm line +
# filter activity at tight caps, no crash. Parent-orchestrated. Prompt
# protocol matches pipeline_ladder.py (same filler construction).
import json, subprocess, sys, time, re, os, urllib.request

WT = "/home/caimlas/arc-sc3-wt"
BIN = WT + "/build86-cuda128/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
LOGDIR = "/home/caimlas/kvq-ladder/pf-rearm/run3"
PORT = 47837

filler_word = ("The quick brown fox jumps over the lazy dog near the riverbank while the "
               "sun sets slowly behind the distant mountains and the birds fly home. ")
filler = filler_word * 16000

def wait_health(proc):
    for _ in range(300):
        time.sleep(2)
        if proc.poll() is not None:
            return False, "server exited early rc=%s" % proc.returncode
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return True, "ok"
        except Exception:
            pass
    return False, "health timeout"

def run_server(name, cap, rearm, arc):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["LLAMA_LOOPED_PASSES"] = "1"
    env["LLAMA_ATTN_POS_MASK_DISABLE"] = "1"
    if rearm: env["LLAMA_KVQ_PF_REARM"] = "1"
    else: env.pop("LLAMA_KVQ_PF_REARM", None)
    if arc: env["LLAMA_KVQ_ARC"] = "1"
    else: env.pop("LLAMA_KVQ_ARC", None)
    log = open(f"{LOGDIR}/{name}-server.log", "w")
    if cap != 8192:
        # enable() refuses prefetch_n (1024) > resident_cap; the geometry
        # knob sets chunk_rows/prefetch_n/cap together (arc-sc3 ladder
        # pattern LLAMA_KVQ_TEST_GEOM=8192,<cap>,<cap>)
        env["LLAMA_KVQ_TEST_GEOM"] = f"8192,{cap},{cap}"
    proc = subprocess.Popen(
        [BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "48000",
         "--parallel", "1", "--threads", "8", "--host", "127.0.0.1",
         "--port", str(PORT), "--kvq", "--kvq-tier", "2",
         "--kvq-bits-k", "2", "--kvq-bits-v", "1",
         "--kvq-resident-cap", str(cap)],
        stdout=log, stderr=subprocess.STDOUT, env=env)
    ok, note = wait_health(proc)
    if not ok:
        proc.terminate()
        try: proc.wait(15)
        except Exception: proc.kill()
        log.close()
        return {"note": note, "crash": True}
    # 40K-token prompt via /tokenize trim (pipeline protocol), completion
    toks = urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{PORT}/tokenize",
        data=json.dumps({"content": filler}).encode(),
        headers={"Content-Type": "application/json"}), timeout=120).read()
    n = len(json.loads(toks)["tokens"])
    text = filler
    if n > 40000:
        text = filler[: int(40000 * (len(filler) / n))]
    body = json.dumps({"prompt": text, "n_predict": 64, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout=2400)
        out = json.loads(resp.read())
        note = "timings=%s" % json.dumps(out.get("timings", {}))[:160]
    except Exception as e:
        note = "completion error: %s" % str(e)[:120]
    wall = time.time() - t0
    proc.terminate()
    try: proc.wait(30)
    except Exception: proc.kill()
    log.close()
    return {"note": note, "wall": round(wall)}

def scan_log(name):
    s = open(f"{LOGDIR}/{name}-server.log", errors="ignore").read()
    m = re.search(r"kvq: arc stats pf=(-?\d+)/(-?\d+) miss=(-?\d+)/(-?\d+) adm=(-?\d+)/(-?\d+) ghost=(-?\d+)", s)
    res = {
        "rearm_line": bool(re.search(r"kvq: pf re-arm: n_coarse 0 -> \d+", s)),
        "pf_placed": bool(re.search(r"pf anchor placed|kvq_trig2-", s)) or "pf_placed=" in s,
        "kind0_hits": len(re.findall(r"kvq-dbg: copy hit layer \d+ kind 0", s)),
        "crash": "GGML_ASSERT" in s,
        "stats": m.groups() if m else None,
        "residency": (re.search(r"residency stats: pf_placed=(\d+) pf_fires=(\d+)", s).groups()
                      if re.search(r"residency stats: pf_placed=", s) else None),
    }
    return res

if __name__ == "__main__":
    results = {}
    # canary 1: cap 8192, rearm+arc: re-arm line fires, no crash
    results["canary1_run"] = run_server("canary1-c8192", 8192, True, True)
    r = scan_log("canary1-c8192")
    results["canary1"] = {k: r[k] for k in ("rearm_line", "pf_placed", "kind0_hits", "crash", "residency")}
    print("canary1:", json.dumps(results["canary1"]))
    # canary 2: cap 128, rearm+arc: filter fires, no crash
    results["canary2_run"] = run_server("canary2-c128", 128, True, True)
    r = scan_log("canary2-c128")
    fired = False
    if r["stats"]:
        admitted, denied, ghost = int(r["stats"][4]), int(r["stats"][5]), int(r["stats"][6])
        fired = (admitted + denied + ghost) > 0
    results["canary2"] = {"stats": r["stats"], "filter_fired": fired,
                          "pf_placed": r["pf_placed"], "kind0_hits": r["kind0_hits"],
                          "crash": r["crash"]}
    print("canary2:", json.dumps(results["canary2"]))
    json.dump(results, open(f"{LOGDIR}/canary-results.json", "w"), indent=1)
    ok = (results["canary1"]["rearm_line"] and not results["canary1"]["crash"]
          and results["canary2"]["filter_fired"] and not results["canary2"]["crash"])
    print("CANARIES:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
