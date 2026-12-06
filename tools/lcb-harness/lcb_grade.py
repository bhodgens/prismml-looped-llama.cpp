#!/usr/bin/env python3
"""LCB harness v2 grader: 4-outcome classification + multi-strategy extraction
+ pinned provenance.

Outcomes per qid (priority order):
  wall         runaway char-run detected in raw text ((.).{40,}, same regex as
               the campaign drivers). NOT folded into fail_exec.
  fail_extract no usable code block under any extraction strategy.
  fail_exec    code extracted, LCB tests failed (incl runtime error).
  pass         code extracted, all testcases True (same pass def as v1).

Extraction strategies (first usable wins, recorded per cell):
  last_fence   code between the LAST pair of ``` fence lines (v1 behavior)
  first_fence  code between the FIRST pair of ``` fence lines
  raw_heuristic strip markdown fence/prose lines from whole text; accept only
               if compile() passes AND text contains def/import
  none         fail_extract

Inputs (pick one raw source):
  --raw RAW.jsonl        NEW format, one json per line: {"q": qid, "text": raw}
                         (preferred; future arms must record raw text here)
  --candidates C.json --jsonl J.jsonl [--raw-log S.log]
                         legacy ws55/ws56 fixtures: candidates.json holds v1
                         extracted code; the jsonl holds per-cell sha16/wall/
                         finish; --raw-log is the llama-server log and the
                         grader recovers exact raw text by matching
                         sha256(reasoning+"||"+content)[:16] against the jsonl
                         sha16 pins. Candidates-only (no raw-log) still works
                         but forces strategy=last_fence and cannot recover
                         fail_extract cells.

usage (socrates):
  ~/bench-venv/bin/python lcb_grade.py --tag stocknofa \
    --candidates ~/llm-benchmarks/results/ws56van/van-stocknofa-candidates.json \
    --jsonl      ~/llm-benchmarks/results/ws56van/van-stocknofa.jsonl \
    --raw-log    ~/llm-benchmarks/results/ws56van/van-stocknofa-server.log \
    --qids       ~/ws25-qids.json \
    --out        /tmp/van-stocknofa-v2.json
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

GRADER_VERSION = "lcb-harness-v2/2026-12-06"
DATASET = "LiveCodeBench@381aa0b release_latest"
WALL_RE = re.compile(r"(.)\1{40,}")


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def git_commit(root):
    try:
        r = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def fence_blocks(text):
    """Return (last_block, first_block) code candidates from ``` fence pairs."""
    lines = text.split("\n")
    idx = [i for i, l in enumerate(lines) if "```" in l]
    if len(idx) < 2:
        return None, None
    last = "\n".join(lines[idx[-2] + 1: idx[-1]])
    first = "\n".join(lines[idx[0] + 1: idx[1]])
    return last, first


PROSE_HEAD_RE = re.compile(
    r"^(Need|We |Let'|Let |This |That |But |So |Also |Note|First|Next|Finally|"
    r"Wait|Hmm|OK|Now |Given |Check|Test|Edge|Problem:|Answer|Output|Input|"
    r"Complexity|Approach|Implementation|Correctness|Reason|Therefore|Thus|"
    r"Alternatively|Could|Should|Must |I |You )")


def strip_prose(text):
    """Strategy iii: drop markdown fences + prose lines from whole raw text."""
    kept = []
    for l in text.split("\n"):
        s = l.strip()
        if not s:
            kept.append("")
            continue
        if "```" in s:
            continue
        if PROSE_HEAD_RE.match(s):
            continue
        if re.match(r"^\*\*.*\*\*$", s):
            continue
        if s.endswith(":") and "://" not in s:
            continue
        if s.endswith("."):
            continue
        kept.append(l)
    return "\n".join(kept)


def extract_multi(text):
    """Return (code, strategy) or (None, 'none')."""
    last, first = fence_blocks(text)
    for cand, name in ((last, "last_fence"), (first, "first_fence")):
        if cand is not None and cand.strip():
            return cand, name
    heur = strip_prose(text)
    if heur.strip() and ("def " in heur or "import " in heur):
        try:
            compile(heur, "<extract>", "exec")
            return heur, "raw_heuristic"
        except SyntaxError:
            pass
    return None, "none"


def load_raw_from_jsonl(path):
    raw = {}
    for l in open(path):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if "q" in r and "text" in r:
            raw[r["q"]] = r["text"]
    return raw


def load_jsonl_records(path):
    recs = {}
    for l in open(path):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("q") and r["q"] != "SESSION" and "err" not in r:
            recs[r["q"]] = r
    return recs


def load_raw_from_server_log(path, jsonl_recs):
    """Recover raw text per qid by sha16-matching assistant parsed messages."""
    want = {r.get("sha16") for r in jsonl_recs.values() if r.get("sha16")}
    by_sha = {}
    for l in open(path, errors="ignore"):
        if "D Parsed message:" not in l:
            continue
        m = re.search(r"D Parsed message: (\{.*\})\s*$", l)
        if not m:
            continue
        try:
            d = json.loads(m.group(1))
        except Exception:
            continue
        if d.get("role") != "assistant":
            continue
        txt = (d.get("reasoning_content") or "") + "||" + (d.get("content") or "")
        s = hashlib.sha256(txt.encode()).hexdigest()[:16]
        if s in want:
            by_sha[s] = txt
    raw = {}
    for q, r in jsonl_recs.items():
        t = by_sha.get(r.get("sha16"))
        if t is not None:
            raw[q] = t
    return raw


def load_qids(path):
    d = json.load(open(path))
    if isinstance(d, dict) and "picked" in d:
        return d["picked"], sha256_file(path)
    return d, sha256_file(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--qids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", help="new-format jsonl with per-q raw 'text'")
    ap.add_argument("--candidates", help="legacy v1 candidates json {qid: [code]}")
    ap.add_argument("--jsonl", help="legacy per-cell jsonl (sha16/wall/finish pins)")
    ap.add_argument("--raw-log", help="legacy llama-server log for raw recovery")
    ap.add_argument("--lcb-root", default=os.path.expanduser("~/git/LiveCodeBench"))
    ap.add_argument("--time-limit", type=int, default=6,
                    help="per-testcase timeout (int; signal.alarm); 6 = v1 parity")
    args = ap.parse_args()

    qids, qid_sha = load_qids(args.qids)

    raw = {}
    recovery = "none"
    if args.raw:
        raw = load_raw_from_jsonl(args.raw)
        recovery = "raw-jsonl"
    jsonl_recs = load_jsonl_records(args.jsonl) if args.jsonl else {}
    if args.raw_log:
        recovered = load_raw_from_server_log(args.raw_log, jsonl_recs)
        recovered.update(raw)
        raw = recovered
        recovery = "server-log-sha16"
    cands = json.load(open(args.candidates)) if args.candidates else {}

    # ---- extraction / classification pass 1
    cells = {}
    to_grade = []  # (qid, code)
    for q in qids:
        txt = raw.get(q)
        wall = False
        wall_char = ""
        finish = jsonl_recs.get(q, {}).get("finish")
        sha16 = jsonl_recs.get(q, {}).get("sha16", "")
        if txt is not None:
            mw = WALL_RE.search(txt)
            wall = bool(mw)
            wall_char = mw.group(1) if mw else ""
            code, strategy = extract_multi(txt)
        elif q in cands:
            # candidates-only fallback: v1 code, strategy unverifiable
            code = cands[q][0] if cands.get(q) else ""
            strategy = "last_fence(v1)"
            # trust the driver's own wall flag from the jsonl
            wall_char = jsonl_recs.get(q, {}).get("wall", "") or ""
            wall = bool(wall_char)
        else:
            code, strategy = None, "none"
        if wall:
            outcome = "wall"
        elif code is None or not code.strip():
            outcome = "fail_extract"
        else:
            outcome = None  # needs execution
            to_grade.append((q, code))
        cells[q] = {"outcome": outcome or "PENDING",
                    "strategy": strategy, "wall": wall, "wall_char": wall_char,
                    "finish": finish, "sha16": sha16,
                    "code_chars": len(code) if code else 0}

    # ---- execution pass (only PENDING cells; pass def = all tests True)
    if to_grade:
        sys.path.insert(0, args.lcb_root)
        from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
        from lcb_runner.evaluation import codegen_metrics
        bm = load_code_generation_dataset("release_latest")
        by = {p.question_id: p for p in bm}
        missing = [q for q, _ in to_grade if q not in by]
        assert not missing, "qids not in dataset: %s" % missing
        samples = [by[q].get_evaluation_sample() for q, _ in to_grade]
        gens = [[code] for _, code in to_grade]
        metrics, results, _ = codegen_metrics(samples, gens,
                                              timeout=args.time_limit)
        for i, (q, _) in enumerate(to_grade):
            gen0 = results.get(i, [[False]])[0]
            ok = all(t is True for t in gen0)
            cells[q]["outcome"] = "pass" if ok else "fail_exec"
    else:
        metrics = {}

    agg = {"pass": 0, "fail_exec": 0, "fail_extract": 0, "wall": 0}
    tally = {}
    per_q = {}
    for q in qids:
        c = cells[q]
        agg[c["outcome"]] += 1
        tally[c["strategy"]] = tally.get(c["strategy"], 0) + 1
        per_q[q] = c["outcome"]

    out = {
        "grader_version": GRADER_VERSION,
        "dataset": DATASET,
        "dataset_commit": git_commit(args.lcb_root),
        "qid_file": os.path.basename(args.qids),
        "qid_file_sha256": qid_sha,
        "raw_recovery": recovery,
        "tag": args.tag,
        "n": len(qids),
        "pass_count": agg["pass"],
        "pass@1_compat": (agg["pass"] / len(qids)) if qids else 0.0,
        "aggregates": agg,
        "extraction_strategy_tally": tally,
        "per_q": per_q,
        "cells": cells,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("TAG", args.tag, "PASS", agg["pass"], "/", len(qids),
          "fail_exec", agg["fail_exec"], "fail_extract", agg["fail_extract"],
          "wall", agg["wall"])
    print("strategy tally:", tally)
    print("non-pass:", {q: o for q, o in per_q.items() if o != "pass"})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
