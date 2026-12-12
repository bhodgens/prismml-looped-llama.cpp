#!/usr/bin/env bash
# gh104: shared chat-response parsing + vacuity guard for bench harnesses.
#
# Root cause context (gh #104): /v1/chat/completions responses from reasoning
# models carry completion_tokens > 0 while message.content is empty because the
# text landed in message.reasoning_content (legal OAI-semantics when generation
# was truncated inside the reasoning channel). Any gate comparing only
# message.content then compares "" to "" = vacuous pass.
#
# Usage in harness scripts:
#   source "$(dirname "$0")/gh104-response-parity-lib.sh"
#   text=$(chat_response_text "$resp_json") || exit 1   # asserts non-empty
#   vacuity_guard "$cell_dir" 0.2 || exit 1             # >20% empty => nonzero
#
# chat_response_text: prints content + "\n" + reasoning_content (the two text
# channels), asserting at least one is non-empty. On empty text it also dumps
# the usage block so the caller can fall back to usage/response hashing.
#   Fallback when both channels are empty AND you only need an identity token:
#   hash the FULL response object (order-preserving json dump), see
#   response_identity() below. Never compare message.content alone.

chat_response_text() { # $1 = response JSON (string or @file)
    python3 - "$1" <<'PYEOF'
import sys, json

raw = sys.argv[1]
d = json.loads(open(raw[1:]).read() if raw.startswith("@") else raw)
msg = d["choices"][0]["message"]
content = msg.get("content") or ""
reasoning = msg.get("reasoning_content") or ""
text = (content + "\n" + reasoning).strip()
usage = d.get("usage", {})
n_ct = usage.get("completion_tokens", -1)
if not text:
    sys.stderr.write(
        "GH104-VACUOUS: content_len=0 reasoning_len=0 completion_tokens=%s - "
        "string-parity gate would be vacuous; fall back to response_identity() "
        "and flag this row\n" % n_ct)
    sys.exit(3)
print(text)
PYEOF
}

response_identity() { # $1 = response JSON; stable hash over the full object
    python3 - "$1" <<'PYEOF'
import sys, json, hashlib

raw = sys.argv[1]
d = json.loads(open(raw[1:]).read() if raw.startswith("@") else raw)
d.pop("created", None)      # epoch noise
d.pop("id", None)           # per-request id
d.get("system_fingerprint", None)
blob = json.dumps(d, sort_keys=True)
print(hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16])
PYEOF
}

# vacuity_guard: scan saved response JSON files in a cell dir; exit nonzero when
# the fraction of responses with empty text channels exceeds max_frac (default 0.2).
vacuity_guard() { # $1 = dir with *.json responses  [$2 = max_frac, default 0.2]
    python3 - "$1" "${2:-0.2}" <<'PYEOF'
import sys, json, glob, os

cell_dir = sys.argv[1]
max_frac = float(sys.argv[2])
files = sorted(glob.glob(os.path.join(cell_dir, "*.json")))
if not files:
    print("GH104-GUARD: no response files in %s" % cell_dir)
    sys.exit(2)
empty = 0
for path in files:
    try:
        d = json.loads(open(path).read())
        msg = d["choices"][0]["message"]
        text = ((msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")).strip()
        if not text:
            empty += 1
    except Exception as e:
        print("GH104-GUARD: unparseable %s: %s" % (path, e))
        empty += 1
frac = empty / len(files)
print("GH104-GUARD: %d/%d empty-text responses (%.0f%%) in %s" % (empty, len(files), 100 * frac, cell_dir))
if frac > max_frac:
    print("GH104-GUARD: FAIL - vacuity above %.0f%% threshold; identity claims from this cell are VOID" % (100 * max_frac))
    sys.exit(1)
print("GH104-GUARD: OK")
PYEOF
}
