#!/bin/bash
# gdb on the final fix build: where does it crash now?
set -u
D=/home/caimlas/git/kvq-3090-verify
cd $D/cells-3090
CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=1 LLAMA_KVQ_F16_TILES=1 timeout 400 gdb -batch \
  -ex "set pagination off" -ex "set confirm off" -ex "handle SIGPIPE nostop noprint pass" \
  -ex "run -m /home/caimlas/models/looped-omega0-socrates.gguf -f /tmp/gh71-prompt.txt --temp 0 -n 64 -c 33024 -fa on --kvq -v" \
  -ex "bt 10" -ex "p \$_siginfo._sifields._sigfault.si_addr" -ex quit --args $D/build-cuda/bin/llama-cli > gdb-final.log 2>&1
echo RC=$?
grep -nE "SIGSEGV|SIGABRT|^#[0-9]|not set|\\\$1" gdb-final.log | grep -vE "New Thread|exited" | tail -16
