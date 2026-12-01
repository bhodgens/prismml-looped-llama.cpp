"""Re-attribute per-problem pass/fail for a matrix JSON from its saved code.

The first matrix runs stored the aggregate pass@1 correctly but attributed
per-problem verdicts from the wrong return shape. Re-run the official
evaluator on the saved code and write pass + per-test counts back.

Usage: python attribute.py /abs/path/out/*.json
"""
import json
import sys
import types
from pathlib import Path

if "datasets" not in sys.modules:
    _ds = types.ModuleType("datasets")
    _ds.load_dataset = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))
    sys.modules["datasets"] = _ds
if "anthropic" not in sys.modules:
    _an = types.ModuleType("anthropic")
    _an.HUMAN_PROMPT, _an.AI_PROMPT = "\n\nHuman:", "\n\nAssistant:"
    sys.modules["anthropic"] = _an

sys.path.insert(0, "/Users/caimlas/wk/lcb-repo")
sys.path.insert(0, "/Users/caimlas/wk")

from run_lcb5 import load_problems  # noqa: E402
from lcb_runner.evaluation.compute_code_generation_metrics import evaluate_generations  # noqa: E402
from lcb_runner.evaluation.pass_k_utils import compute_metrics_from_results  # noqa: E402


def run(paths):
    problems = load_problems()
    samples = [p.get_evaluation_sample() for p in problems]
    for arg in paths:
        path = Path(arg)
        d = json.loads(path.read_text())
        assert [p.question_id for p in problems] == [r["question_id"] for r in d["problems"]]
        gens = [[r["code"]] for r in d["problems"]]
        results, _ = evaluate_generations(samples, gens, num_process_evaluate=4, timeout=6)
        metrics = compute_metrics_from_results(results, k_list=[1])
        detail = metrics["detail"]["pass@1"]
        passed = 0
        for i, row in enumerate(d["problems"]):
            ok = detail.get(i, 0.0) == 1.0
            row["pass"] = bool(ok)
            passed += int(ok)
            cell = results.get(i, [[]])[0]
            if isinstance(cell, list):
                row["eval_tests_passed"] = int(sum(1 for v in cell if v > 0))
                row["eval_tests_total"] = len(cell)
        d["pass@1"] = metrics["pass@1"]
        d["passed"] = passed
        path.write_text(json.dumps(d, indent=2))
        print(f"{path.name}: pass@1={metrics['pass@1']:.3f} ({passed}/5) "
              + " ".join(f"{r['question_id']}={'P' if r['pass'] else 'F'}"
                         f"[{r.get('eval_tests_passed')}/{r.get('eval_tests_total')}]"
                         for r in d["problems"]), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
