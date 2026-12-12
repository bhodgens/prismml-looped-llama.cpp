#!/usr/bin/env python3
# gh104 test: harness response-parity lib must (1) reject vacuous responses,
# (2) return the merged content+reasoning text, (3) hash identity stably,
# (4) trip the cell-level vacuity guard above 20%.
# Run: python3 tests/test-gh104-harness-parity.py
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LIB = os.path.join(ROOT, "scripts", "gh104-response-parity-lib.sh")

FIX_FULL = {
    "choices": [{"finish_reason": "stop", "message": {
        "role": "assistant",
        "content": "4",
        "reasoning_content": "2+2 is 4.\n"}}],
    "usage": {"completion_tokens": 30},
}
# Real gh104 shape: truncation inside <think>, content empty, reasoning full.
FIX_REASONING_ONLY = {
    "choices": [{"finish_reason": "length", "message": {
        "role": "assistant",
        "content": "",
        "reasoning_content": "x" * 100}}],
    "usage": {"completion_tokens": 444},
}
# The vacuous shape: both channels empty with completion_tokens > 0.
FIX_VACUOUS = {
    "choices": [{"finish_reason": "length", "message": {
        "role": "assistant", "content": ""}}],
    "usage": {"completion_tokens": 412},
}


def run_lib(fn, arg):
    # pass args via argv; JSON-encode only dicts/lists, pass strings raw
    payload = json.dumps(arg) if isinstance(arg, (dict, list)) else arg
    cmd = ["bash", "-c", 'source "$1" && "$2" "$3"', "_", LIB, fn, payload]
    return subprocess.run(cmd, capture_output=True, text=True)


def main():
    failures = []
    tmp = tempfile.mkdtemp(prefix="gh104-test-")

    # 1. full response: text = content + reasoning
    r = run_lib("chat_response_text", FIX_FULL)
    if r.returncode != 0 or "4" not in r.stdout or "2+2 is 4." not in r.stdout:
        failures.append("full response: rc=%d out=%r err=%r" % (r.returncode, r.stdout, r.stderr))

    # 2. reasoning-only response must NOT be treated as vacuous
    r = run_lib("chat_response_text", FIX_REASONING_ONLY)
    if r.returncode != 0 or not r.stdout.strip():
        failures.append("reasoning-only response rejected: rc=%d err=%r" % (r.returncode, r.stderr))

    # 3. vacuous response must be rejected with the GH104 marker
    r = run_lib("chat_response_text", FIX_VACUOUS)
    if r.returncode == 0:
        failures.append("vacuous response accepted (the gh104 bug itself)")
    if "GH104-VACUOUS" not in r.stderr:
        failures.append("vacuous rejection missing marker: err=%r" % r.stderr)

    # 4. identity hash stable and insensitive to created/id noise
    a = dict(FIX_FULL); a["created"] = 111; a["id"] = "x"
    b = dict(FIX_FULL); b["created"] = 222; b["id"] = "y"
    ha = run_lib("response_identity", a).stdout.strip()
    hb = run_lib("response_identity", b).stdout.strip()
    hc = run_lib("response_identity", FIX_FULL).stdout.strip()
    if not ha or ha != hb or ha != hc:
        failures.append("identity hash unstable: %r %r %r" % (ha, hb, hc))

    # 5. vacuity guard: cell with 30% vacuous rows fails
    cell = os.path.join(tmp, "cell"); os.mkdir(cell)
    for i in range(10):
        d = FIX_VACUOUS if i < 3 else FIX_FULL
        open(os.path.join(cell, "resp%d.json" % i), "w").write(json.dumps(d))
    r = run_lib("vacuity_guard", cell)
    if r.returncode != 1 or "VOID" not in r.stdout:
        failures.append("guard did not fail 30%% vacuous cell: rc=%d out=%r" % (r.returncode, r.stdout))

    # 6. vacuity guard: 10% vacuous cell passes
    cell2 = os.path.join(tmp, "cell2"); os.mkdir(cell2)
    for i in range(10):
        d = FIX_VACUOUS if i < 1 else FIX_FULL
        open(os.path.join(cell2, "resp%d.json" % i), "w").write(json.dumps(d))
    r = run_lib("vacuity_guard", cell2)
    if r.returncode != 0 or "OK" not in r.stdout:
        failures.append("guard failed 10%% vacuous cell: rc=%d out=%r" % (r.returncode, r.stdout))

    if failures:
        for f in failures:
            print("FAIL: %s" % f)
        sys.exit(1)
    print("PASS: 6/6 gh104 harness-parity checks")


if __name__ == "__main__":
    main()
