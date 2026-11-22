#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
test -f attempts/attempt3/proposal.json
test ! -e attempts/attempt3/delta.pt
if test -e runs/attempt3.pid && kill -0 "$(cat runs/attempt3.pid)" 2>/dev/null; then
    echo 'Attempt 3 is already queued or running.' >&2
    exit 1
fi
nohup bash scripts/wait_and_run_attempt3.sh > runs/attempt3.log 2>&1 < /dev/null &
echo "$!" > runs/attempt3.pid
echo "Independent attempt 3 queued with PID $!."
