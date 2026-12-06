#!/usr/bin/env python3
"""Sign-test comparator between two lcb-harness v2 graded jsons.

Paired per-qid outcome comparison. A cell CHANGED when its outcome string
differs. Wins = qids where B passes and A does not; losses = reverse
(A/B labels chosen so exit-code semantics match: first file is the baseline).
Binomial exact p for wins vs losses among changed cells (two-sided), stdlib
only (math.comb).

Outcome-level detail: pass->fail_extract flips print differently from
pass->fail_exec or *->wall flips; flips where either side is fail_extract or
wall are labelled extraction/truncation artifacts, NOT model-quality flips.

--strict: exit 1 unless every changed qid is listed in --declared (comma list).
Default exit: 0 always (informational), 1 only on --fail-on-flip and flips>0.

usage: python3 lcb_compare.py A.json B.json [--strict --declared q1,q2]
"""
import argparse
import json
import math
import sys

PASS = "pass"
ARTIFACT = ("fail_extract", "wall")  # non-execution outcomes


def two_sided_sign_p(w, l):
    """Exact two-sided binomial p under H0: P(change dir)=0.5, n=w+l."""
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def load(path):
    d = json.load(open(path))
    if d.get("grader_version") is None:
        print("WARNING: %s has no grader_version pin (v1 file?)" % path)
    return d


def classify_flip(a, b):
    if b == PASS:
        return "win"
    if a == PASS:
        return "loss"
    # neither side passes: a quality-neutral exec<->artifact swap or similar
    return "neutral"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 unless all changed qids are in --declared")
    ap.add_argument("--declared", default="",
                    help="comma-separated qids expected to change")
    ap.add_argument("--fail-on-flip", action="store_true")
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    qa, qb = list(A["per_q"].keys()), list(B["per_q"].keys())
    common = [q for q in qa if q in set(qb)]
    only_a = [q for q in qa if q not in set(qb)]
    only_b = [q for q in qb if q not in set(qa)]

    print("A: tag=%s n=%s pass=%s (%s)" % (A.get("tag"), A.get("n"),
          A.get("pass_count"), A.get("grader_version", "UNPINNED")))
    print("B: tag=%s n=%s pass=%s (%s)" % (B.get("tag"), B.get("n"),
          B.get("pass_count"), B.get("grader_version", "UNPINNED")))
    if A.get("qid_file_sha256") != B.get("qid_file_sha256"):
        print("PROVENANCE MISMATCH: qid-file sha256 differs - comparing arms "
              "on different problem sets is invalid")
    if only_a or only_b:
        print("qid sets differ: onlyA=%s onlyB=%s" % (only_a, only_b))

    changed = []
    wins = losses = neutral = ties = 0
    artifact_flips = 0
    for q in common:
        a = A["per_q"][q]
        b = B["per_q"][q]
        if a == b:
            ties += 1
            continue
        kind = classify_flip(a, b)
        detail = ""
        if a in ARTIFACT or b in ARTIFACT:
            detail = "  [ARTIFACT: extraction/truncation, not exec quality]"
            artifact_flips += 1
        changed.append((q, a, b, kind))
        print("FLIP %-10s %s -> %s  [%s]%s" % (q, a, b, kind, detail))

    wins = sum(1 for _, _, _, k in changed if k == "win")
    losses = sum(1 for _, _, _, k in changed if k == "loss")
    neutral = sum(1 for _, _, _, k in changed if k == "neutral")
    p = two_sided_sign_p(wins, losses)

    print("---- sign test (%s baseline vs %s) ----" % (A.get("tag"), B.get("tag")))
    print("ties=%d changed=%d (wins=%d losses=%d neutral=%d)" % (
        ties, len(changed), wins, losses, neutral))
    print("two-sided binomial p (wins vs losses) = %.4f" % p)

    nq = len(common)
    if len(changed) and all(abs(w - l) <= 2 for (w, l) in [(wins, losses)]):
        if nq <= 30:
            print("NOTE quality-vs-jitter: only single-qid flips (%d changed of %d); "
                  "at n=%d the aggregate /%d count CANNOT resolve +-1 effects - "
                  "deterministic tie-jitter (numeric perturbation across build/"
                  "backend/kernel routing) produces identical-looking flips. "
                  "Treat as jitter unless p is small AND flips are all fail_exec-class."
                  % (len(changed), nq, nq, nq))
        if artifact_flips:
            print("NOTE %d flip(s) involve fail_extract/wall: these are extraction/"
                  "truncation artifacts and must NOT be read as model-quality "
                  "differences." % artifact_flips)

    declared = set(x.strip() for x in args.declared.split(",") if x.strip())
    rc = 0
    if args.strict:
        unexpected = [q for q, _, _, _ in changed if q not in declared]
        undeclared = [q for q in declared if q not in
                      set(x for x, _, _, _ in changed)]
        if unexpected:
            print("STRICT FAIL: undeclared changes: %s" % unexpected)
            rc = 1
        if undeclared:
            print("STRICT FAIL: declared but unchanged: %s" % undeclared)
            rc = 1
        if rc == 0:
            print("STRICT PASS: all %d changes declared" % len(changed))
    if args.fail_on_flip and changed:
        rc = 1
    sys.exit(rc)


if __name__ == "__main__":
    main()
