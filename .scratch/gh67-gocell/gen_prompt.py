#!/usr/bin/env python3
# gh67 GO cell: generate filler prompts measured to token bands with the build's own tokenizer.
import subprocess, sys, random, re

TOK = "/home/caimlas/git/kvq-go-wt/build-gohip/bin/llama-tokenize"
M = "/home/caimlas/models/looped-omega0-socrates.gguf"

BASE = ["alpha","bravo","charlie","delta","echo","foxtrot","golf","hotel","india","juliet",
        "kilo","lima","mike","november","oscar","papa","quebec","romeo","sierra","tango",
        "uniform","victor","whiskey","xray","yankee","zulu","vector","matrix","signal","kernel",
        "buffer","latency","token","prompt","cache","stream","window","median","sample","branch",
        "ledger","harbor","meadow","raven","summit","canyon","glacier","orbit","quartz","thunder"]

def measure(f):
    r = subprocess.run([TOK, "-m", M, "-f", f, "--show-count"],
                       capture_output=True, text=True, timeout=600)
    m = re.search(r"Total number of tokens: (\d+)", r.stdout + r.stderr)
    return int(m.group(1)) if m else None

def gen(f, nwords, seed=1867):
    rnd = random.Random(seed)
    with open(f, "w") as fh:
        written = 0
        while written < nwords:
            fh.write(" ".join(rnd.choice(BASE) for _ in range(24)) + "\n")
            written += 24

def fill(lo, hi, f):
    nwords = int(lo * 0.8)
    for it in range(8):
        gen(f, nwords)
        n = measure(f)
        if n is None:
            sys.exit("tokenize failed for " + f)
        if lo <= n <= hi:
            print("DONE %s tokens=%d iters=%d" % (f, n, it), flush=True)
            return
        if n < lo:
            nwords = int(nwords * ((lo + hi) / 2.0) / n)
        else:
            nwords = int(nwords * (hi - 2000) / float(n))
    sys.exit("band fail for " + f)

fill(30500, 31500, sys.argv[1])
fill(123000, 126000, sys.argv[2])
print("GEN_ALL_DONE", flush=True)
