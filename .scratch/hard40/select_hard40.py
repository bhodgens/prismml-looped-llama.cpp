#!/usr/bin/env python3
"""Deterministic hard-tier 40-problem selection from LiveCodeBench release_latest.

Mirror of select_medium40.py with difficulty==hard and N_PICK=40.
Run on socrates: ~/bench-venv/bin/python select_hard40.py [--out hard40.json]
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys

DATASET = "LiveCodeBench@381aa0b93cc71119741f5ece970fc19e27c5b076 release_latest"
N_PICK = 40
SELECTION_RULE = (
    "LiveCodeBench release_latest @381aa0b: filter difficulty==hard, drop "
    "problems with 0 test cases, sort by (contest_date, question_id), pick "
    "40 problems at indices int(k * pool_size / 40) for k in 0..39 "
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
        if q.difficulty.value != "hard":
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
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "hard40.json"))
    args = ap.parse_args()

    pool = build_pool_from_lcb(args.lcb_root)
    commit = git_commit(args.lcb_root)
    usable, picked = select(pool)
    sha = hashlib.sha256(("\n".join(picked) + "\n").encode()).hexdigest()
    dates = {p["question_id"]: p["contest_date"] for p in usable}
    out = {
        "selection_rule": SELECTION_RULE,
        "dataset": DATASET,
        "dataset_commit": commit,
        "pool": len(usable),
        "picked": picked,
        "picked_dates": {q: dates[q] for q in picked},
        "sha256_of_picked_list": sha,
        "date": datetime.date.today().isoformat(),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=False)
        f.write("\n")
    print("POOL", len(usable), "PICKED", len(picked), "SHA256", sha)
    print("date spread:", min(dates[q] for q in picked), "->", max(dates[q] for q in picked))

if __name__ == "__main__":
    main()
