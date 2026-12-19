#!/bin/bash
# gh124: stage a fresh exclusive clone of origin/looped-qwen35 for the async-publish A/B
set -x
cd ~/git/kvq-eval
git worktree prune
rm -rf ~/git/gh124-async
git clone -q --branch looped-qwen35 ~/git/kvq-eval ~/git/gh124-async 2>&1 || exit 1
cd ~/git/gh124-async
git fetch origin looped-qwen35 2>&1 | tail -1
git checkout -q looped-qwen35 || exit 1
git merge --ff-only origin/looped-qwen35 2>&1 | tail -1
echo "CLONE_SHA=$(git log --oneline -1)"
git rev-parse HEAD > ~/git/gh124-async/CLONE_TIP_SHA
df -h /home | tail -1
