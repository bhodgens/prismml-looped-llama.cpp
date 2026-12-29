#!/usr/bin/env python3
# pf-rearm run3 GRID (gh#40 parity + SC3 overflow). Protocol: prompt 127,561
# tok (filler, trimmed), decode 512, 4 requests per cell (run 0 warmup
# discarded, median of 1..3), paired same-session, tier-2 K2V1, window=1
# default, LLAMA_KVQ_PF_REARM / LLAMA_KVQ_ARC per cell, port 47838.
import json, subprocess, time, os, threading, urllib.request, statistics

WT = "/home/caimlas/arc-sc3-wt"
BIN = WT + "/build86-cuda128/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
PORT = 47838
D = "/home/caimlas/kvq-ladder/pf-rearm/run3"

filler_unit = ("The quick brown fox jumps over the lazy dog near the riverbank while the "
               "sun sets slowly behind the distant mountains and the birds fly home. ")
filler = filler_unit * 16000

BASE_ENV = {
    "CUDA_VISIBLE_DEVICES": "0",
    "LLAMA_LOOPED_PASSES": "1",
    "LLAMA_ATTN_POS_MASK_DISABLE": "1",
}

# (name, cap, geom, rearm, arc)
CELLS = [
    ("a8192-rm0-arc0", 8192, None,          False, False),
    ("b8192-rm1-arc0", 8192, None,          True,  False),
    ("c8192-rm1-arc1", 8192, None,          True,  True),
    ("d512-rm1-arc0",  512,  "8192,512,512", True,  False),
    ("e512-rm1-arc1",  512,  "8192,512,512", True,  True),
    ("f256-rm1-arc0",  256,  "8192,256,256", True,  False),
    ("g256-rm1-arc1",  256,  "8192,256,256", True,  True),
    ("h128-rm1-arc0",  128,  "8192,128,128", True,  False),
    ("i128-rm1-arc1",  128,  "8192,128,128", True,  True),
]

def http(path, obj, timeout=7200):
    data = json.dumps(obj).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

def wait_port(timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return True
        except Exception:
            time.sleep(3)
    return False

def parse_stats_and_counts(logpath):
    stats = None
    kind0 = 0
    placed = 0
    with open(logpath, "rb") as f:
        txt = f.read().replace(b"\x00", b"").decode("utf-8", "replace")
    for line in txt.splitlines():
        if "kvq: arc stats pf=" in line:
            stats = line.split("I ", 1)[-1].strip()
        if "kvq-dbg: copy hit layer" in line and " kind 0 " in line:
            kind0 += 1
        if "pf anchor placed" in line or "kvq_trig2-" in line:
            placed += 1
    kind0 += txt.count("kvq_trig2-")
    placed = max(placed, txt.count("kvq_trig2-"))
    return stats, kind0, placed

def vram_sampler(v):
    try:
        v["mi"] = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                  "--format=csv,noheader,nounits", "-i", "0"],
                                 capture_output=True, text=True).stdout.strip()
    except Exception:
        pass

results = {}
for name, cap, geom, rearm, arc in CELLS:
    env = dict(os.environ)
    env.update(BASE_ENV)
    if rearm: env["LLAMA_KVQ_PF_REARM"] = "1"
    else: env.pop("LLAMA_KVQ_PF_REARM", None)
    if arc: env["LLAMA_KVQ_ARC"] = "1"
    else: env.pop("LLAMA_KVQ_ARC", None)
    if geom: env["LLAMA_KVQ_TEST_GEOM"] = geom
    log = open(f"{D}/{name}-server.log", "w")
    args = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "135000",
            "--parallel", "1", "--threads", "8", "--host", "127.0.0.1",
            "--port", str(PORT), "--kvq", "--kvq-tier", "2",
            "--kvq-bits-k", "2", "--kvq-bits-v", "1",
            "--kvq-resident-cap", str(cap)]
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env)
    if not wait_port():
        proc.terminate(); proc.wait(15); log.close()
        results[name] = {"status": "server-fail"}
        print(name, "SERVER-FAIL", flush=True)
        continue
    toks = http("/tokenize", {"content": filler})["tokens"]
    if len(toks) > 127500:
        approx = len(toks) / len(filler)
        filler_trim = filler[: int(127500 / approx)]
        toks = http("/tokenize", {"content": filler_trim})["tokens"]
        prompt_text = filler_trim
    else:
        prompt_text = filler
    body = {"messages": [{"role": "user", "content": prompt_text + "\n\nSummarize in one word."}],
            "max_tokens": 512, "temperature": 0, "cache_prompt": False}
    runs = []
    vram = {"mi": None}
    def sampler():
        try:
            vram["mi"] = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                         "--format=csv,noheader,nounits", "-i", "0"],
                                        capture_output=True, text=True).stdout.strip()
        except Exception:
            pass
    for i in range(4):
        th = threading.Thread(target=sampler)
        th.start()
        t0 = time.time()
        try:
            u = http("/v1/chat/completions" if False else "/completion",
                     {"prompt": prompt_text + "\n\nSummarize in one word.",
                      "n_predict": 512, "temperature": 0, "cache_prompt": False})
            runs.append(dict(prompt_n=u.get("timings", {}).get("prompt_n"),
                             pred_n=u.get("timings", {}).get("predicted_n"),
                             pp_tps=u.get("timings", {}).get("prompt_per_second"),
                             tg_tps=u.get("timings", {}).get("predicted_per_second"),
                             wall=round(time.time() - t0)))
        except Exception as e:
            runs.append(dict(error=str(e)[:100]))
        th.join()
    proc.terminate()
    try: proc.wait(30)
    except Exception: proc.kill()
    time.sleep(3)
    stats, kind0, placed = parse_stats_and_counts(f"{D}/{name}-server.log")
    tgs = [r["tg_tps"] for r in runs if "tg_tps" in r and r["tg_tps"]]
    pps = [r["pp_tps"] for r in runs if "pp_tps" in r and r["pp_tps"]]
    med_tg = statistics.median(tgs[1:]) if len(tgs) > 3 else (statistics.median(tgs) if tgs else None)
    med_pp = statistics.median(pps[1:]) if len(pps) > 3 else (statistics.median(pps) if pps else None)
    results[name] = {"status": "ok", "runs": runs, "tg_med": med_tg, "pp_med": med_pp,
                     "vram_mib": vram["mi"], "arc_stats": stats,
                     "kind0_lines": kind0, "pf_placed_evidence": placed}
    print(name, "tg_med", med_tg, "pp_med", med_pp, "kind0", kind0, "stats", stats, flush=True)

json.dump(results, open(f"{D}/results.json", "w"), indent=1)
print("GRID DONE")
