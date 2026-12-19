#!/bin/bash
export PATH=/home/caimlas/ws71-venv/bin:$PATH
export HIP_VISIBLE_DEVICES=0
cd /home/caimlas/git/kvq-gh67-wt/build-hip2 && ctest -L kvq --output-on-failure 2>&1 | tail -8; echo CTEST_DONE; ./bin/test-kvq-f16tiles 2>&1 | tail -12; echo F16T_DONE
