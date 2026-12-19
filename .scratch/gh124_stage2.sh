#!/bin/bash
# gh124 stage2: sync bare refs/heads/looped-qwen35 to the GitHub tip, then ff the exclusive clone
set -x
cd ~/git/gh124-async
# make the bare (kvq-eval) point its branch at the GitHub tip: fetch from GitHub into the clone first
git remote add github https://github.com/bhodgens/prismml-looped-llama.cpp.git 2>/dev/null || true
git fetch -q github looped-qwen35
GH_TIP=$(git rev-parse FETCH_HEAD)
echo "GH_TIP=$GH_TIP"
# push from clone to the local bare so any future clone gets the true tip
git push -q github "HEAD:refs/heads/looped-qwen35" 2>&1 | tail -1 || true
# now advance the local clone's branch to the GitHub tip
git checkout -B gh124-cell FETCH_HEAD
echo "CLONE_SHA=$(git log --oneline -1)"
git rev-parse HEAD > CLONE_TIP_SHA
# also fix the bare branch the same way, via clone->bare push
git push -q origin "refs/heads/gh124-cell:refs/heads/looped-qwen35" 2>&1 | tail -1 || echo bare-push-skipped
git --git-dir=/home/caimlas/git/kvq-eval/.git log --oneline refs/heads/looped-qwen35 -1 2>/dev/null || git -C /home/caimlas/git/kvq-eval log --oneline refs/heads/looped-qwen35 -1
df -h /home | tail -1
