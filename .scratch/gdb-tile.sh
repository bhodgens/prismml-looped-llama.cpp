#!/bin/bash
# gdb batch on the kvq f16-tile repro: catch the host SIGSEGV and dump backtraces
set -u
D=/home/caimlas/git/kvq-3090-verify
export CUDA_VISIBLE_DEVICES=0
export LLAMA_LOOPED_PASSES=1
export LLAMA_KVQ_F16_TILES=1
[ -f /tmp/gh71-prompt.txt ] || python3 -c "sent = 'The quick brown fox jumps over the lazy dog while the sun sets behind the hills. A careful engineer reads the log file and finds the failing kernel launch and reports the finding. '; open('/tmp/gh71-prompt.txt','w').write(sent * 580)"
cat > $D/jobs/gdb-cmds.txt <<'GEOF'
set pagination off
set confirm off
handle SIGPIPE nostop noprint pass
run -m /home/caimlas/models/looped-omega0-socrates.gguf -f /tmp/gh71-prompt.txt --temp 0 -n 64 -c 33024 -fa on --kvq -v
echo \n===== CRASH HIT =====\n
bt
echo \n===== INFO THREADS =====\n
info threads
echo \n===== FRAME LOCALS =====\n
frame 0
info locals
frame 1
info locals
frame 2
info locals
frame 3
info locals
echo \n===== FULL BT =====\n
thread apply all bt
quit
GEOF
cd $D/cells-3090
timeout 600 gdb -batch -x $D/jobs/gdb-cmds.txt $D/build-cuda/bin/llama-cli > $D/cells-3090/gdb-tile.log 2>&1
echo "GDBEXIT=$?"
tail -5 $D/cells-3090/gdb-tile.log
