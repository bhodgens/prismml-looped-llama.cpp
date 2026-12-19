#!/bin/bash
# jobd wrapper: detach the gh67 e2e chain so the heartbeat watchdog cannot orphan-kill it
setsid nohup /home/caimlas/git/kvq-gh67-wt/gh67-e2e.sh </dev/null >>/tmp/gh67-e2e-wrap.log 2>&1 &
echo started=$!
