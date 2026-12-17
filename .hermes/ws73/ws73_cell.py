#!/usr/bin/env python3
"""WS73: staged-MTP anomaly triage + tau sweep + thinking token-economics cell.

Clone of ws64_cell.py with deltas:
  - ship FA: -fa on for ALL arms (ws64 used fa off at T>=2; this resolves the
    fa-interaction hypothesis).
  - tg leg: 128-tok greedy x3 (task spec), median t/s.
  - nmax knob passed in (tau sweep).
  - second mode "medium": medium40 msgs, tg256 per prompt, tokens-out recorded,
    optional chat_template_kwargs enable_thinking=false (mechanism proven at
    ws64-eval server-common.cpp:1479-1502).
Proof doctrine: flash_attn=enabled line + loop lora line always; staged arms
require the staged proof line, legacy arms must NOT have it (post-leg check).
usage: ws73_cell.py <port> <tag> <T> <staged:on|off|na> <nmax> <mode:speed|medium> <think:on|off>
"""
import json, os, re, signal, statistics, subprocess, sys, time, urllib.request

PORT = int(sys.argv[1])
TAG = sys.argv[2]
T = sys.argv[3]
STAGED = sys.argv[4]          # on | off | na (na = mtp off)
NMAX = sys.argv[5]            # "2".."5", "-" = mtp off
MODE = sys.argv[6]            # speed (long_1 tg128x3 + 1024 curve) | medium
THINK = sys.argv[7]           # on | off (medium mode only)

MTP = STAGED != "na"
BIN = "/home/caimlas/git/ws64-eval/build/bin/llama-server"   # 121ee65a3
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results/ws73"
BASE = "http://127.0.0.1:%d" % PORT
LOGP = "%s/ws73-%s-server.log" % (RES, TAG)
TG = 128 if MODE == "speed" else 256
SPEC = (["--spec-type", "draft-mtp", "--spec-draft-n-max", NMAX,
         "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"] if MTP else [])

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = T
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
env["LLAMA_MTP_STAGED"] = "0" if STAGED in ("off", "na") or MODE == "medium" else "1"
# medium mode pins the legacy route (ws63 parity: binary at ws63 predates staged)

def http(path, data=None, timeout=1800):
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if data is not None else None
    if body:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

os.makedirs(RES, exist_ok=True)
log = open(LOGP, "w")
args = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "8192",
        "--parallel", "1", "--temp", "0", "--jinja",
        "--reasoning-format", "deepseek", "-lv", "5", "--no-warmup",
        "--host", "127.0.0.1", "--port", str(PORT)] + SPEC
proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                        env=env, preexec_fn=os.setsid)
try:
    ok = 0
    t0 = time.time()
    while time.time() - t0 < 420:
        if proc.poll() is not None:
            raise SystemExit(TAG + ": server died")
        try:
            if json.loads(http("/health", timeout=3)):
                ok = 1
                break
        except Exception:
            pass
        time.sleep(3)
    if not ok:
        raise SystemExit(TAG + ": unhealthy")

    t1 = time.time()
    while time.time() - t1 < 300:
        if "model loaded" in open(LOGP, errors="ignore").read():
            break
        if proc.poll() is not None:
            raise SystemExit(TAG + ": server died during load")
        time.sleep(3)
    else:
        raise SystemExit(TAG + ": model never finished loading")

    vals, toks, walls, reasons_len, think_hits = [], [], 0, [], 0

    if MODE == "speed":
        PROMPT = open("/home/caimlas/ws28-prompts/long_1.txt").read()
        for rep in range(3):
            body = {"messages": [{"role": "user", "content": PROMPT}],
                    "max_tokens": TG, "temperature": 0,
                    "cache_prompt": False, "stream": False}
            r = json.loads(http("/v1/chat/completions", body))
            m = r["choices"][0]["message"]
            txt = (m.get("reasoning_content") or "") + (m.get("content") or "")
            if re.search(r"(.)\1{40,}", txt):
                walls += 1
            t = r.get("timings") or {}
            if t.get("predicted_ms"):
                ct = r.get("usage", {}).get("completion_tokens", 0)
                toks.append(ct)
                vals.append(ct / (t["predicted_ms"] / 1000))
        body = {"messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": 1024, "temperature": 0,
                "cache_prompt": False, "stream": False}
        rc = json.loads(http("/v1/chat/completions", body))
        curve_tok = rc.get("usage", {}).get("completion_tokens", 0)
    else:  # medium: 40 LCB prompts, tg256 each, tokens-out economics
        msgs = json.load(open("/home/caimlas/ws63-prompts/lcb_msgs_medium40.json"))
        qids = json.load(open("/home/caimlas/llm-benchmarks/scripts/lcb-harness/medium40.json"))["picked"]
        curve_tok = 0
        for i in range(min(40, len(qids))):
            body = {"messages": msgs[qids[i]], "max_tokens": TG, "temperature": 0,
                    "cache_prompt": False, "stream": False}
            if THINK == "off":
                body["chat_template_kwargs"] = {"enable_thinking": False}
            r = json.loads(http("/v1/chat/completions", body))
            m = r["choices"][0]["message"]
            rc_len = len(m.get("reasoning_content") or "")
            reasons_len.append(rc_len)
            if rc_len > 20:
                think_hits += 1
            t = r.get("timings") or {}
            if t.get("predicted_ms"):
                ct = r.get("usage", {}).get("completion_tokens", 0)
                toks.append(ct)
                vals.append(ct / (t["predicted_ms"] / 1000))

    time.sleep(2)
    log.flush()
    blob = open(LOGP, errors="ignore").read()

    staged = re.findall(r"mtp draft: staged looped hidden.*", blob)
    lora = re.findall(r"loop lora:.*", blob)
    faon = re.findall(r"flash_attn\s+= enabled", blob)
    with open("%s/ws73-%s.proof" % (RES, TAG), "w") as f:
        f.write("staged=%s mtp=%s T=%s nmax=%s mode=%s think=%s "
                "staged_lines=%d lora_lines=%d faon_lines=%d\n"
                % (STAGED, MTP, T, NMAX, MODE, THINK,
                   len(staged), len(lora), len(faon)))
        f.write("\n".join((staged + lora)[:6]) + "\n")
    if not faon:
        raise SystemExit(TAG + ": ARM VOID - no flash_attn=enabled proof")
    if not lora:
        raise SystemExit(TAG + ": ARM VOID - no 'loop lora:' activation line")
    if MTP and STAGED == "on" and not staged:
        raise SystemExit(TAG + ": ARM VOID - no staged proof line for staged-on arm")
    if MTP and STAGED == "off" and staged:
        raise SystemExit(TAG + ": ARM VOID - staged proof line in legacy arm")

    # authoritative per-generation acceptance line
    acc = re.findall(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len = \s*([0-9.]+)", blob)
    pt = [float(x.group(1)) for x in re.finditer(
        r"\|\s+eval time =.*?([0-9.]+) tokens per second\)", blob)]
    pt = [v for v in pt if v > 0]
    out = {"tag": TAG, "T": int(T), "fa": "on", "mtp": "on" if MTP else "off",
           "staged": STAGED, "nmax": (int(NMAX) if MTP else 0), "mode": MODE,
           "think": THINK if MODE == "medium" else "na",
           "commit": "121ee65a3",
           "timings_tps": [round(v, 1) for v in vals],
           "median_tps": round(statistics.median(vals), 2) if vals else None,
           "tokens_out": toks,
           "mean_tokens_out": round(statistics.mean(toks), 1) if toks else None,
           "median_tokens_out": statistics.median(toks) if toks else None,
           "print_timing_last4": [round(v, 1) for v in pt[-4:]],
           "curve_tokens": curve_tok, "walls": walls,
           "draft_acceptance_last": [list(a) for a in acc[-2:]],
           "mean_len_last": (acc[-1][3] if acc else None),
           "reasoning_lens_med": (round(statistics.median(reasons_len), 1)
                                  if reasons_len else None),
           "think_on_generations": think_hits,
           "n_generations": len(reasons_len) if MODE == "medium" else len(vals),
           "proof_staged_lines": len(staged), "proof_lora_lines": len(lora),
           "proof_faon_lines": len(faon)}
    print(json.dumps(out), flush=True)
    with open("%s/ws73-speed.jsonl" % RES, "a") as rec:
        rec.write(json.dumps(out) + "\n")
finally:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=60)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    log.close()
print("DONE", TAG)
