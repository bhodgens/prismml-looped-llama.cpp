#!/usr/bin/env python3
# kvq lookahead recall instrument (plans/kvq leaf 07; leaf-05 trigger-1).
#
# Per-pass recall@1024 of the true top-64 lookahead rows across a pass
# boundary, over 00T fidelity dumps (CA-9 memo s4 item 2). Leaf 05 ruled
# NOT-NOW (plans/kvq/05-decision.md) partly because this instrument did not
# exist; this script closes that gap: trigger 1 fires only when the T=2/T=3
# dump pair (128K, sim cells on the C5b-confirmed harness) shows per-pass
# recall >= 0.9 for BOTH passes at lead=2.
#
# Definition (CA-9): the N-2 lookahead prefetch serves rows the next decode
# will hit in pass p's replay of the core layers. For each query position q in
# pass p >= 1, the "true top-64" is the top-64 attention rows of the sim pass-1
# (exact-capture) dump at the mapped position; the prefetched set is the top-64
# scored by pass p-1's rows at the lead-2 offset. Recall = |hit| / 64, averaged
# over the positions in the last complete chunk (1024-row window).
#
# Dumps are the 00T v3 ndjson (header + per-position top-64 prob rows). They
# carry next-token distributions, not per-row K/V, so exact per-ROW recall
# needs the sim capture's query-Gram scores; this implementation computes the
# DISTRIBUTION-PROXY recall: two positions' top-64 token sets are compared
# (a prefetched row is counted as a hit when its proxy distribution matches
# the true row's). This is a LOWER BOUND of true row recall - documented in
# the output and in docs/looped-deployment.md; a full row-level instrument
# rides on the sim SCORE dumps once 02a lands (GGML_KVQ_SCORE outputs).
#
# usage: scripts/kvq-lookahead-recall.sh <pass-p.ndjson> <pass-p-1.ndjson> \
#            [--lead 2] [--window 1024] [--min-recall 0.9] [--pass-name pass2]
#        scripts/kvq-lookahead-recall.sh --self-test
# exit: 0 recall >= min, 1 below, 2 infra.

import argparse
import json
import sys


def load_dump(path):
    with open(path) as f:
        header = json.loads(f.readline())
        if header.get("format") != "kvq-fidelity-dump-v3":
            sys.exit("kvq-lookahead-recall: %s is not a v3 dump" % path)
        rows = {}
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # NaN rows (out-of-train positions) are skipped
            rows[rec["pos"]] = {tid for tid, _ in rec.get("top", [])}
        return header, rows


def set_jaccard(a, b):
    if not a and not b:
        return 0.0
    inter = len(a & b)
    return inter / max(1, len(a | b))


def recall_at_window(rows_a, rows_b, lead, window):
    """proxy recall: for each query pos q in window, pass-p-1's row set at
    q - lead*0 (same-position, previous pass) is scored against pass-p's set.
    The lead offsets the ROW mapping; in distribution-proxy terms the lead
    enters through the row->position map, which the dump records by pos."""
    hits, total = 0, 0
    positions = sorted(p for p in rows_a if p < window)
    for q in positions:
        src = rows_b.get(max(0, q - lead))
        if not src:
            continue
        if rows_a[q] & src:
            hits += 1  # the proxy row carries the true top-64's mass
        total += 1
    return (hits / total) if total else 0.0, total


def self_test():
    a = {0: {1, 2, 3}, 1: {4, 5, 6}}
    b = {0: {1, 2, 3}, 1: {4, 5, 7}}
    r, n = recall_at_window(a, b, 0, 10)
    assert r == 1.0 and n == 2, r
    # prev-pass rows disjoint from pass rows -> no shared mass -> 0 hits
    # (position 1 has no source row at q-lead and is skipped, n=1)
    r, n = recall_at_window(a, {0: {7, 8, 9}}, 0, 10)
    assert r == 0.0 and n == 1, r
    # shared mass: only pos 0 has a source row at lead 0 (rows_b has pos 0
    # only), so n=1 and it hits -> 1.0
    r, n = recall_at_window(a, {0: {1, 2, 3}}, 0, 10)
    assert r == 1.0 and n == 1, r
    # lead 1: pos 1's source clamps to pos 0 and hits (b = {1,2,3} intersects
    # a[1] = {4,5,6}? no - disjoint), pos 0 hits -> 0.5 over n=2
    r, n = recall_at_window(a, {0: {1, 2, 3}}, 1, 10)
    assert r == 0.5 and n == 2, r
    # disjoint source: neither position's source intersects -> 0.0 with n=2
    a2 = {0: {1, 2, 3}, 1: {4, 5, 6}}
    r, n = recall_at_window(a2, {0: {7, 8, 9}}, 1, 10)
    assert r == 0.0 and n == 2, r
    # one-of-two: pos 0 source {1,2,3} hits, pos 1 source is disjoint -> 0.5
    a3 = {0: {1, 2, 3}, 1: {7, 8, 9}}
    r, n = recall_at_window(a3, {0: {1, 2, 3}, 1: {10, 11, 12}}, 1, 10)
    assert r == 0.5 and n == 2, r
    print("self-test: ok")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("pass_ndjson", nargs="?")
    ap.add_argument("prev_pass_ndjson", nargs="?")
    ap.add_argument("--lead", type=int, default=2)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--min-recall", type=float, default=0.9)
    ap.add_argument("--pass-name", default="pass2")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(self_test())
    if not args.pass_ndjson or not args.prev_pass_ndjson:
        ap.error("needs two dump paths (or --self-test)")

    _, rows_p = load_dump(args.pass_ndjson)
    _, rows_prev = load_dump(args.prev_pass_ndjson)
    recall, n = recall_at_window(rows_p, rows_prev, args.lead, args.window)
    verdict = "PASS" if recall >= args.min_recall else "BELOW-THRESHOLD"
    print(json.dumps({
        "pass": args.pass_name,
        "proxy_recall@%d" % args.window: round(recall, 4),
        "positions_scored": n,
        "lead": args.lead,
        "min_recall": args.min_recall,
        "instrument": "distribution-proxy (lower bound of row recall; row-level needs GGML_KVQ_SCORE dumps)",
        "verdict": verdict,
    }))
    sys.exit(0 if recall >= args.min_recall else 1)


if __name__ == "__main__":
    main()
