#!/usr/bin/env python3
"""WS73: per-draft-position acceptance from -lv 5 slot logs.

Extracts 'accepted A/D draft tokens' lines, reports per-draft-index
acceptance p_k = P(accepted >= k) for k=1..D, steps, overall token
acceptance = sum(A)/sum(D), and mean accepted length.
usage: ws73_accept.py file.log [file.log ...]
"""
import json, re, sys

for path in sys.argv[1:]:
    hist = {}
    tot_a = tot_d = 0
    blob = open(path, errors="ignore").read()
    for m in re.finditer(r"accepted (\d)/(\d) draft tokens", blob):
        a, d = int(m.group(1)), int(m.group(2))
        hist[(a, d)] = hist.get((a, d), 0) + 1
        tot_a += a
        tot_d += d
    steps = sum(hist.values())
    out = {"file": path.split("/")[-1], "steps": steps,
           "token_acceptance": round(tot_a / tot_d, 4) if tot_d else None,
           "mean_accepted_len": round((tot_a + steps) / steps, 3) if steps else None}
    if steps:
        for k in (1, 2, 3, 4, 5):
            acc_k = sum(c for (a, d), c in hist.items() if a >= k)
            drafted_k = sum(c for (a, d), c in hist.items() if d >= k)
            if drafted_k:
                out["p_pos%d" % (k - 1)] = round(acc_k / drafted_k, 3)
    print(json.dumps(out))
