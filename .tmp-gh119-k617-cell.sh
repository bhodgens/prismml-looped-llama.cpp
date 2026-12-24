#!/bin/bash
# gh119-k617: tier-2 publish-crossing cell on 6.17.0-1033-oem kernel (dkms amdgpu 7.2.3)
# gh66-remeasure protocol: external llama-server, PTQ1_0, T=1 forced, tier-2, -c 33600, -lv 4
set -u
export HIP_VISIBLE_DEVICES=0
export LLAMA_LOOPED_PASSES=1
cd /home/caimlas/git/kvq-fix-eval-clone
BIN=build-hip2tip/bin/llama-server
MODEL=/home/caimlas/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
FILLER=/tmp/gh119-filler.txt
PORT=8127

echo "=== kernel $(uname -r) gpu $(rocminfo 2>/dev/null | grep -c gfx1201) cell start $(date -Is) ==="

# filler: ~205KB varied text ~= 31K tokens for this tokenizer (same seed as upgrade lane)
if [ ! -f $FILLER ]; then
python3 - <<'EOF'
import random
random.seed(20261215)
words = [w + str(i % 97) for i, w in enumerate(
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
    "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
    "xray yankee zulu north south east west river mountain forest desert cloud".split())]
out = []
total = 0
i = 0
while total < 195000:
    i += 1
    line = f"row {i}: " + " ".join(random.choice(words) for _ in range(14))
    out.append(line)
    total += len(line) + 1
open("/tmp/gh119-filler.txt", "w").write("\n".join(out))
print("filler bytes:", total)
EOF
fi
wc -c $FILLER

# bootstrap a server for the tokenizer, trim filler, then kill it
$BIN -m $MODEL --kvq --kvq-tier 2 -c 33600 -fa on --parallel 1 --temp 0 \
  -lv 4 --port $PORT > /tmp/gh119-k617-boot.log 2>&1 &
BOOT=$!
for i in $(seq 1 90); do sleep 2; curl -s http://127.0.0.1:$PORT/health | grep -q '"ok"' && break; done

# trim filler to 30-32K tokens using the server's own tokenizer
TARGET_LO=30000; TARGET_HI=32500
NC=80000  # chars of filler used
while [ $NC -gt 1000 ] && [ $NC -lt 400000 ]; do
  head -c $NC $FILLER > /tmp/gh119-k617-filler-use.txt
  TOK=$(python3 -c "
import json,sys,urllib.request
body=json.dumps({'content':open('/tmp/gh119-k617-filler-use.txt').read()}).encode()
req=urllib.request.Request('http://127.0.0.1:$PORT/tokenize',data=body,headers={'Content-Type':'application/json'})
print(json.loads(urllib.request.urlopen(req,timeout=30).read())['tokens'].__len__())" 2>/dev/null)
  echo "filler chars=$NC tokens=${TOK:-ERR}"
  [ -n "$TOK" ] && [ "$TOK" -ge $TARGET_LO ] && [ "$TOK" -le $TARGET_HI ] && break
  [ -z "$TOK" ] && break
  NC=$(( NC * 31500 / TOK ))
done
kill $BOOT 2>/dev/null; sleep 3; kill -9 $BOOT 2>/dev/null
pkill -9 -f "[l]lama-server" 2>/dev/null

for rep in 1 2 3; do
  echo "=== REP $rep start $(date -Is) ==="
  $BIN -m $MODEL --kvq --kvq-tier 2 -c 33600 -fa on --parallel 1 --temp 0 \
    -lv 4 --port $PORT > /tmp/gh119-k617-r$rep.log 2>&1 &
  SPID=$!
  for i in $(seq 1 60); do
    sleep 2
    curl -s http://127.0.0.1:$PORT/health | grep -q '"ok"' && break
    kill -0 $SPID 2>/dev/null || break
  done
  if ! curl -s http://127.0.0.1:$PORT/health | grep -q '"ok"'; then
    echo "rep$rep SERVER-FAILED rc=NA end $(date -Is)"
    kill -9 $SPID 2>/dev/null
    continue
  fi
  python3 - "$PORT" > /tmp/gh119-k617-r$rep.req.log 2>&1 <<'EOF'
import json, sys, urllib.request
port = sys.argv[1]
filler = open("/tmp/gh119-k617-filler-use.txt").read()
body = json.dumps({
    "messages": [{"role": "user", "content": filler + "\n\nQuestion: What is 2+2? Answer with the number only."}],
    "max_tokens": 1024, "temperature": 0,
}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
try:
    r = urllib.request.urlopen(req, timeout=600)
    d = json.loads(r.read())
    txt = d["choices"][0]["message"]["content"]
    print("HTTP_OK gen_chars:", len(txt))
    print("GEN_TEXT:", txt[:400].replace("\n", " "))
except Exception as e:
    print("HTTP_FAIL:", repr(e))
EOF
  echo "rep$rep curl done end $(date -Is)"
  kill $SPID 2>/dev/null; sleep 3
  kill -9 $SPID 2>/dev/null
done
echo "cell done $(date -Is)"
pgrep -af llama-server | grep -v pgrep || echo "no servers left"
