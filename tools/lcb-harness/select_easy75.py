#!/usr/bin/env python3
"""Deterministic easy-tier 75-problem selection from LiveCodeBench release_latest.

No randomness: filter difficulty==easy, drop 0-test problems, sort by
(contest_date, question_id), take 75 evenly-spaced indices across the sorted
pool so the sample spans the whole release window.

Run on socrates: ~/bench-venv/bin/python select_easy75.py [--out easy75.json]
Offline mode (no lcb checkout): --from-pool pool.json (list of {question_id,
contest_date}) produced by a prior online run.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys

DATASET = "LiveCodeBench@381aa0b release_latest"
N_PICK = 75
SELECTION_RULE = (
    "LiveCodeBench release_latest @381aa0b: filter difficulty==easy, drop "
    "problems with 0 test cases, sort by (contest_date, question_id), pick "
    "75 problems at indices int(k * pool_size / 75) for k in 0..74 "
    "(even stride across the release window). No randomness; rerunning "
    "reproduces byte-identical json."
)


def git_commit(path):
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def build_pool_from_lcb(root):
    sys.path.insert(0, root)
    from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
    bm = load_code_generation_dataset("release_latest")
    pool = []
    for q in bm:
        if q.difficulty.value != "easy":
            continue
        n_tests = len(q.get_evaluation_sample()["input_output"])
        pool.append({"question_id": q.question_id,
                     "contest_date": str(q.contest_date)[:10],
                     "n_tests": n_tests,
                     "zero_tests": n_tests == 0})
    return pool


def select(pool):
    usable = [p for p in pool if not p["zero_tests"]]
    usable.sort(key=lambda p: (p["contest_date"], p["question_id"]))
    n = len(usable)
    idxs = [int(k * n / N_PICK) for k in range(N_PICK)]
    picked = [usable[i]["question_id"] for i in idxs]
    assert len(set(picked)) == N_PICK, "stride produced duplicates"
    return usable, picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lcb-root", default=os.path.expanduser("~/git/LiveCodeBench"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "easy75.json"))
    ap.add_argument("--ws25", default=os.path.expanduser("~/ws25-qids.json"))
    ap.add_argument("--from-pool", help="offline: json list of {question_id,contest_date[,n_tests]}")
    args = ap.parse_args()

    if args.from_pool:
        pool = json.load(open(args.from_pool))
        for p in pool:
            p.setdefault("n_tests", 1)
            p["zero_tests"] = p["n_tests"] == 0
        commit = "381aa0b93cc71119741f5ece970fc19e27c5b076"
    else:
        pool = build_pool_from_lcb(args.lcb_root)
        commit = git_commit(args.lcb_root)

    usable, picked = select(pool)
    picked_set = set(picked)
    ws25 = []
    if os.path.exists(args.ws25):
        ws25 = json.load(open(args.ws25))
    overlap = [q for q in ws25 if q in picked_set]

    sha = hashlib.sha256(("\n".join(picked) + "\n").encode()).hexdigest()
    dates = {p["question_id"]: p["contest_date"] for p in usable}
    out = {
        "selection_rule": SELECTION_RULE,
        "dataset": DATASET,
        "dataset_commit": commit,
        "pool": len(usable),
        "picked": picked,
        "picked_dates": {q: dates[q] for q in picked},
        "overlap_with_ws25": overlap,
        "sha256_of_picked_list": sha,
        "date": datetime.date.today().isoformat(),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=False)
        f.write("\n")
    print("POOL", len(usable), "PICKED", len(picked), "SHA256", sha)
    print("overlap_with_ws25:", overlap)
    print("date spread:", min(dates[q] for q in picked), "->", max(dates[q] for q in picked))


if __name__ == "__main__":
    main()
