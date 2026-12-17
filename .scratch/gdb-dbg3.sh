#!/bin/bash
# gdb the dbg3 build, dump fault + maps around the staging region
set -u
D=/home/caimlas/git/kvq-3090-verify
cd $D/cells-3090
CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=1 LLAMA_KVQ_F16_TILES=1 timeout 400 gdb -batch \
  -ex "set pagination off" -ex "set confirm off" -ex "handle SIGPIPE nostop noprint pass" \
  -ex "run -m /home/caimlas/models/looped-omega0-socrates.gguf -f /tmp/gh71-prompt.txt --temp 0 -n 64 -c 33024 -fa on --kvq -v" \
  -ex "p \$_siginfo._sifields._sigfault.si_addr" -ex "bt 5" -ex "info proc mappings" -ex quit --args $D/build-cuda/bin/llama-cli > gdb-dbg3.log 2>&1
echo RC=$?
grep -E "kvq-dbg: pub layer li=28|kvq-dbg: pub layer li=0 " gdb-dbg3.log | head -2
grep -E "\\\$1|^#0|^#1|^#2" gdb-dbg3.log | head -4
grep -E "0x7ffa[a-f0-9]+ +0x7ffa[a-f0-9]+ +0x[0-9a-f]+ +0x0 +rw-p" gdb-dbg3.log | tail -8
