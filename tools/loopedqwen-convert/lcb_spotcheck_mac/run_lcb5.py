#!/usr/bin/env python3
"""Run the LCB v6 five-problem spot check against a llama-server endpoint.

Faithful to the socrates harness (lcb_spotcheck_looped_v3.sh):
  * same 5 problems (first 5 of release_latest: 1873_A, 1873_B, 1873_D,
    1883_B, 1883_C, recovered from the control run's output artifacts),
  * same model style (LMStyle.OpenAIChat -> system + generic question prompt),
  * same decoding (temperature 0, max_tokens 2048, n=1),
  * same code extraction and same pass@1 evaluation, both imported from the
    LiveCodeBench repo rather than re-implemented.

Usage:
  python run_lcb5.py --base-url http://127.0.0.1:18077/v1 --tag new_T2 --out out/new_T2.json
"""
import argparse
import json
import os
import sys
import time
import types
import urllib.request
from datetime import datetime
from pathlib import Path

# lcb_runner imports optional provider SDKs and its HF dataset loader at package
# import time. This harness uses none of them, so stub the missing ones.
if "datasets" not in sys.modules:
    _ds = types.ModuleType("datasets")
    _ds.load_dataset = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("datasets stub"))
    sys.modules["datasets"] = _ds
if "anthropic" not in sys.modules:
    _an = types.ModuleType("anthropic")
    _an.HUMAN_PROMPT = "\n\nHuman:"
    _an.AI_PROMPT = "\n\nAssistant:"
    sys.modules["anthropic"] = _an

LCB_REPO = Path("/Users/caimlas/wk/lcb-repo")
sys.path.insert(0, str(LCB_REPO))
# lcb_runner.prompts opens few-shot example files by relative path.
os.chdir(LCB_REPO)

from lcb_runner.benchmarks.code_generation import CodeGenerationProblem  # noqa: E402
from lcb_runner.evaluation.compute_code_generation_metrics import evaluate_generations  # noqa: E402
from lcb_runner.evaluation.pass_k_utils import compute_metrics_from_results  # noqa: E402
from lcb_runner.lm_styles import LMStyle  # noqa: E402
from lcb_runner.prompts.code_generation import format_prompt_generation  # noqa: E402
from lcb_runner.utils.extraction_utils import extract_code  # noqa: E402

DATA_DIR = Path("/Users/caimlas/wk/lcb_data")
CONTROL = Path("/Users/caimlas/wk/harness/per-T-output/T1/Scenario.codegeneration_1_0.0.json")
QUESTION_IDS = ["1873_A", "1873_B", "1873_D", "1883_B", "1883_C"]


def load_problems():
    """The 5 spot-check problems, streamed out of the release_latest shards."""
    want = set(QUESTION_IDS)
    found = {}
    files = sorted(DATA_DIR.glob("test*.jsonl"), key=lambda p: (len(p.name), p.name))
    for path in files:
        if len(found) == len(want):
            break
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = row.get("question_id")
                if qid in want and qid not in found:
                    found[qid] = row
    missing = want - set(found)
    if missing:
        raise SystemExit(f"problems missing from {DATA_DIR}: {sorted(missing)}")
    return [CodeGenerationProblem(**found[q]) for q in QUESTION_IDS]


def chat(base_url, messages, max_tokens, timeout=900):
    body = json.dumps({
        "model": "local",
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "n": 1,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--num-proc", type=int, default=4)
    args = ap.parse_args()

    problems = load_problems()
    style = LMStyle.OpenAIChat
    out = {"tag": args.tag, "problems": [], "started": datetime.now().isoformat()}
    generations = []
    samples = []

    for p in problems:
        msgs = format_prompt_generation(p, style)
        t0 = time.time()
        try:
            r = chat(args.base_url, msgs, args.max_tokens)
            ch = r["choices"][0]
            content = ch.get("message", {}).get("content") or ""
            reasoning = ch.get("message", {}).get("reasoning_content") or ""
            finish = ch.get("finish_reason")
            usage = r.get("usage") or {}
            n_tok = usage.get("completion_tokens")
        except Exception as exc:  # keep the row, mark the failure
            content, reasoning, finish, n_tok = "", "", f"ERROR:{type(exc).__name__}", 0
        code = extract_code(content, style)
        dt = time.time() - t0
        generations.append([code])
        samples.append(p.get_evaluation_sample())
        out["problems"].append({
            "question_id": p.question_id,
            "difficulty": p.difficulty.value if hasattr(p.difficulty, "value") else str(p.difficulty),
            "title": p.question_title,
            "content_chars": len(content),
            "reasoning_chars": len(reasoning),
            "extracted_code_chars": len(code),
            "completion_tokens": n_tok,
            "finish_reason": finish,
            "seconds": round(dt, 1),
            "prompt_chars": sum(len(m["content"]) for m in msgs),
            "code": code,
            "content_tail": content[-400:],
        })
        print(f"[{args.tag}] {p.question_id} {finish} tok={n_tok} code_chars={len(code)} "
              f"{dt:.0f}s", flush=True)

    results, metadata = evaluate_generations(
        samples, generations, num_process_evaluate=args.num_proc, timeout=6
    )
    metrics = compute_metrics_from_results(results, k_list=[1])
    # evaluate_generations returns {problem_index: [per-generation test lists]};
    # the per-problem verdict lives in metrics["detail"]["pass@1"].
    detail = metrics.get("detail", {}).get("pass@1", {})
    per_problem = [bool(detail.get(i, 0.0) == 1.0) for i in range(len(problems))]
    for i, row in enumerate(out["problems"]):
        row["pass"] = per_problem[i]
        gens = results.get(i, [])
        row["eval_tests_passed"] = (
            int(sum(1 for v in gens[0] if v > 0)) if gens and isinstance(gens[0], list) else None
        )
        row["eval_tests_total"] = len(gens[0]) if gens and isinstance(gens[0], list) else None
    out["pass@1"] = metrics["pass@1"]
    out["passed"] = sum(per_problem)
    out["n"] = len(per_problem)
    out["finished"] = datetime.now().isoformat()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"[{args.tag}] pass@1={metrics['pass@1']:.3f} ({sum(per_problem)}/{len(per_problem)})",
          flush=True)


if __name__ == "__main__":
    main()
