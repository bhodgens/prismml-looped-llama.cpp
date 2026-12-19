#!/usr/bin/env python3
"""WSX vanilla+budget control cell: clone of ws79_cell.py with deltas:
  - stock Bonsai-PTQ1_0 (arch qwen35, NO loop, NO LoRA) + --reasoning-budget;
  - proof gate INVERTED: loop-lora line must be ABSENT, arch must be vanilla
  - MAXTOK 24576 always (ws79 head-room geometry); -c 32768
  - results dir wsx-vanbudget, tag prefix wsx
usage: wsx_cell.py <port> <tag> <passes:1> <think:on> <budget> <seed> <dataset:medium40> [gpu:0]
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

PORT = int(sys.argv[1])
TAG = sys.argv[2]
PASSES = sys.argv[3]
THINK = sys.argv[4]
BUDGET = int(sys.argv[5])
SEED = int(sys.argv[6])
DATASET = sys.argv[7] if len(sys.argv) > 7 else "medium40"
GPU = sys.argv[8] if len(sys.argv) > 8 else "0"

BIN = "/home/caimlas/lcb-gh/repo/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/Bonsai-PTQ1_0-stock.gguf"
RES = "/home/caimlas/llm-benchmarks/results/wsx-vanbudget"
BASE = "http://127.0.0.1:%d" % PORT
JF = "%s/wsx-%s.jsonl" % (RES, TAG)
RF = "%s/wsx-%s-raw.jsonl" % (RES, TAG)
CF = "%s/wsx-%s-candidates.json" % (RES, TAG)
LOG = "%s/wsx-%s-server.log" % (RES, TAG)
POISON_SHA = "29067356b968f9e2"
MAXTOK = 24576  # vanilla control: ws79 head-room geometry at every budget

if DATASET == "easy75":
    MSGS_F = "/home/caimlas/ws59-prompts/lcb_msgs_easy75.json"
    QIDS_F = "/home/caimlas/llm-benchmarks/scripts/lcb-harness/easy75.json"
else:
    MSGS_F = "/home/caimlas/ws63-prompts/lcb_msgs_medium40.json"
    QIDS_F = "/home/caimlas/llm-benchmarks/scripts/lcb-harness/medium40.json"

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

SRV = None

def foreign_servers():
    try:
        r = subprocess.run(["pgrep", "-f", "bin/llama-server"],
                           capture_output=True, text=True, timeout=10)
        pids = []
        for x in r.stdout.split():
            try:
                if int(x) != SRV.pid and int(x) != SRV.pid + 1:
                    pids.append(int(x))
            except ValueError:
                pass
        return pids
    except Exception:
        return []

msgs = json.load(open(MSGS_F))
qids = json.load(open(QIDS_F))["picked"]

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = GPU
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
env.pop("LLAMA_LOOPED_PASSES", None)  # vanilla: no loop knob at all
env.pop("LLAMA_LOOPED_DISABLE_LORA", None)

srv_cmd = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "32768",
           "--parallel", "1", "--jinja", "--reasoning-format", "deepseek",
           "-lv", "5", "--metrics", "--host", "127.0.0.1", "--port", str(PORT)]
if BUDGET > 0:
    srv_cmd += ["--reasoning-budget", str(BUDGET)]
log("SRV CMD: " + " ".join(srv_cmd) + " (env VANILLA MAXTOK=%s SEED=%s DATASET=%s)" % (MAXTOK, SEED, DATASET))

os.makedirs(RES, exist_ok=True)
SRV = subprocess.Popen(srv_cmd, stdout=open(LOG, "w"), stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(360):
        try:
            if json.loads(http("/health", timeout=5)).get("status") == "ok":
                break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("server never came up")

    time.sleep(3)
    blob = open(LOG).read()
    proof = re.findall(r"loop lora:.*", blob)
    arches = re.findall(r"general\.architecture str\s+= (\S+)", blob)
    if not arches or set(arches) != {"qwen35"}:
        raise RuntimeError("ARM VOID: expected vanilla qwen35 arch, got %r" % arches)
    if proof:
        raise RuntimeError("ARM VOID: loop lora line present on VANILLA arm: %r" % proof)
    with open("%s/wsx-%s.proof" % (RES, TAG), "w") as f:
        f.write("ARCH: %s\n" % sorted(set(arches)))
        f.write("LOOP-LORA-LINES: none (vanilla by design)\n")
        f.write("CMD: " + " ".join(srv_cmd) + "\n")
        f.write("BUDGET: %s  THINK: %s  SEED: %s  DATASET: %s  MAXTOK: %s\n" % (BUDGET, THINK, SEED, DATASET, MAXTOK))
        f.write("MODEL: %s\n" % MODEL)
        f.write("file_head_sha16: %s\n" % hashlib.sha256(open(MODEL, "rb").read(64)).hexdigest()[:16])
    log("PROOF OK: vanilla qwen35, no loop-lora line, budget=%s" % BUDGET)

    outj = open(JF, "w"); outr = open(RF, "w")
    cands = {}
    for qi, q in enumerate(qids):
        others = [p for p in foreign_servers() if p not in (SRV.pid, SRV.pid + 1)]
        if others:
            log("FOREIGN llama-server %s on host - pausing 15min x4" % others)
            for attempt in range(4):
                time.sleep(900)
                others = [p for p in foreign_servers() if p not in (SRV.pid, SRV.pid + 1)]
                if not others:
                    log("FOREIGN cleared after %d x15min" % (attempt + 1)); break
            else:
                log("FOREIGN still %s after 60min - continuing anyway" % others)
        body = {"messages": msgs[q], "max_tokens": MAXTOK, "seed": SEED,
                "temperature": 0.0, "stream": False, "cache_prompt": False}
        if THINK == "off":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        r = json.loads(http("/v1/chat/completions", body))
        ch = r["choices"][0]
        msg = ch["message"]
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        if THINK == "off" and (reasoning or "<think" in content):
            raise RuntimeError("ARM VOID thinkoff: think token present on q=%s (kwarg no-op)" % q)
        raw = reasoning + "||" + content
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
        if qi == 0 and BUDGET > 0:
            log("BUDGET-PROOF first cell ok q=%s tok=%s finish=%s" %
                (q, r.get("usage", {}).get("completion_tokens", 0), finish))
    json.dump(cands, open(CF, "w"))
finally:
    SRV.terminate()
    try:
        SRV.wait(timeout=30)
    except Exception:
        SRV.kill()
print("DONE", TAG, "VANILLA passes=%s think=%s budget=%s seed=%s dataset=%s" % (PASSES, THINK, BUDGET, SEED, DATASET))
