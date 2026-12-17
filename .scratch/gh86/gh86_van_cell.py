#!/usr/bin/env python3
"""GH86 vanilla-anchor cell: stock Bonsai-PTQ1_0 on tip build, exact depth-arm protocol.

One script, three tiers via TIER arg:
  medium40 = ws63_cell clone   (-c 16384, maxtok 8192)
  hard40   = ws82_cell clone   (-c 32768, maxtok 24576)
  easy75   = ws59_cell clone   (-c 8192,  maxtok 4096)
Deltas vs the clones: BIN -> ~/git/gh86-eval build, MODEL -> stock gguf,
no LLAMA_LOOPED_* knobs (stock arch=qwen35, trunk path; loop lora line absent by
design), think=on/free, greedy temp 0 seed 42, BI=1, -fa on, --jinja.
usage: gh86_van_cell.py <port> <tier:medium40|hard40|easy75> [gpu:0]
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

argv = sys.argv[1:]
DRY = "--dry-run" in argv
if DRY:
    argv.remove("--dry-run")
if len(argv) < 2:
    print(__doc__.split("usage:")[-1].strip())
    sys.exit(2)

PORT = int(argv[0])
TIER = argv[1]                      # medium40 / hard40 / easy75
GPU = argv[2] if len(argv) > 2 else "0"

SEED = 42
BIN = "/home/caimlas/git/gh86-eval/build/bin/llama-server"
MODEL = "/home/caimlas/models/Bonsai-PTQ1_0-stock.gguf"
RES = "/home/caimlas/llm-benchmarks/results/gh86"
BASE = "http://127.0.0.1:%d" % PORT
TAG = "gh86-van-%s" % TIER
JF = "%s/%s.jsonl" % (RES, TAG)
RF = "%s/%s-raw.jsonl" % (RES, TAG)
CF = "%s/%s-candidates.json" % (RES, TAG)
LOG = "%s/%s-server.log" % (RES, TAG)
POISON_SHA = "29067356b968f9e2"

TIERCFG = {
    "medium40": dict(CTX="16384", MAXTOK=8192,
                     MSGS="/home/caimlas/ws63-prompts/lcb_msgs_medium40.json",
                     QIDS="/home/caimlas/llm-benchmarks/scripts/lcb-harness/medium40.json"),
    "hard40": dict(CTX="32768", MAXTOK=24576,
                   MSGS="/home/caimlas/ws82-prompts/lcb_msgs_hard40.json",
                   QIDS="/home/caimlas/llm-benchmarks/scripts/lcb-harness/hard40.json"),
    "easy75": dict(CTX="8192", MAXTOK=4096,
                   MSGS="/home/caimlas/ws59-prompts/lcb_msgs_easy75.json",
                   QIDS="/home/caimlas/llm-benchmarks/scripts/lcb-harness/easy75.json"),
}
CFG = TIERCFG[TIER]

def log(msg):
    print("%s %s" % (time.strftime("%F %T"), msg), flush=True)

def http(path, data=None, timeout=3600):
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if data is not None else None
    if body:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

def extract_code(text):
    outputlines = text.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1 : indexlines[-1]])

def foreign_servers():
    out = []
    try:
        r = subprocess.run(["pgrep", "-af", "llama-server"], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            pid = line.split()[0]
            if "gh86-eval" in line or "build/bin/llama-server" in line:
                continue
            out.append(pid)
    except Exception:
        pass
    return out

msgs = json.load(open(CFG["MSGS"]))
qids = json.load(open(CFG["QIDS"]))["picked"]

if DRY:
    print("DRYRUN OK port=%d tier=%s bin=%s model=%s msgs=%d qids=%d" % (
        PORT, TIER,
        "OK" if os.path.exists(BIN) else "MISSING",
        "OK" if os.path.exists(MODEL) else "MISSING",
        len(msgs), len(qids)))
    sys.exit(0)

os.makedirs(RES, exist_ok=True)

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = GPU
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
env.pop("LLAMA_LOOPED_DISABLE_LORA", None)
env.pop("LLAMA_LOOPED_PASSES", None)

srv_cmd = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", CFG["CTX"],
           "--parallel", "1", "--jinja", "--reasoning-format", "deepseek",
           "-lv", "5", "--metrics", "--host", "127.0.0.1", "--port", str(PORT)]
log("SRV CMD: " + " ".join(srv_cmd) + " (MAXTOK=%s SEED=%s TIER=%s)" % (CFG["MAXTOK"], SEED, TIER))

srv = subprocess.Popen(srv_cmd, stdout=open(LOG, "w"), stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(240):
        try:
            http("/health", timeout=5); break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("server never came up")

    # VANILLA-PROOF: build line + exact model path + qwen35 (not qwen35_looped) arch
    blob = open(LOG).read()
    build = re.findall(r"build \d+ \([0-9a-f]{8,9}\)", blob)
    if "loading model '%s'" % MODEL not in blob:
        raise RuntimeError("ARM VOID: stock model path not in server log")
    arch = set(re.findall(r"general\.architecture str\s+= (\S+)", blob))
    if arch != {"qwen35"}:
        raise RuntimeError("ARM VOID: expected vanilla qwen35 arch, got %r" % arch)
    with open("%s/%s.proof" % (RES, TAG), "w") as f:
        f.write("\n".join(build) + "\n")
        f.write("CMD: " + " ".join(srv_cmd) + "\n")
        f.write("MODEL: %s  TIER: %s  SEED: %s  MAXTOK: %s  CTX: %s  think=on free\n" % (
            MODEL, TIER, SEED, CFG["MAXTOK"], CFG["CTX"]))
        f.write("file_sha16: %s\n" % hashlib.sha256(open(MODEL, "rb").read(64)).hexdigest()[:16])
    log("VANILLA-PROOF OK: %s %s" % (MODEL, build))

    done_q = set()
    if os.path.exists(RF):
        for _l in open(RF):
            try: done_q.add(json.loads(_l)["q"])
            except Exception: pass
        if done_q: print("resume: %d cells done" % len(done_q), flush=True)
    outj = open(JF, "a"); outr = open(RF, "a")
    cands = {}
    for qi, q in enumerate(qids):
        if q in done_q: continue
        others = [p for p in foreign_servers() if p != str(srv.pid)]
        if others:
            log("FOREIGN llama-server %s on host - pausing 15min x4 (never kill)" % others)
            for attempt in range(4):
                time.sleep(900)
                others = [p for p in foreign_servers() if p != str(srv.pid)]
                if not others:
                    log("FOREIGN cleared after %d x15min" % (attempt + 1)); break
            else:
                log("FOREIGN still %s after 60min - continuing anyway" % others)
        body = {"messages": msgs[q], "max_tokens": CFG["MAXTOK"], "seed": SEED,
                "temperature": 0.0, "stream": False, "cache_prompt": False}
        t0 = time.time()
        r = json.loads(http("/v1/chat/completions", body))
        ch = r["choices"][0]
        msg = ch["message"]
        raw = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
        finish = ch.get("finish_reason", "")
        sha16 = hashlib.sha1(raw.encode()).hexdigest()[:16]
        m = re.search(r"(.)\1{40,}", raw)
        code = extract_code(raw)
        cands[q] = [code]
        outj.write(json.dumps({"q": q, "tag": TAG, "seed": SEED, "finish": finish,
                               "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
                               "poison_sha": (sha16 == POISON_SHA),
                               "pos0_poison": bool(m and m.start() < 8),
                               "sha16": sha16, "sec": round(time.time() - t0, 1),
                               "tok": r.get("usage", {}).get("completion_tokens", 0)}) + "\n")
        outr.write(json.dumps({"q": q, "text": raw, "finish": finish, "sha16": sha16}) + "\n")
        outj.flush(); outr.flush()
    json.dump(cands, open(CF, "w"))
finally:
    srv.terminate()
    try:
        srv.wait(timeout=30)
    except Exception:
        srv.kill()
print("DONE", TAG, "tier=%s seed=42 think=on free greedy" % TIER)
