#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
mkdir -p attempts/attempt2 runs/attempt2
test ! -e attempts/attempt2/delta.pt
if test -e runs/attempt2.pid && kill -0 "$(cat runs/attempt2.pid)" 2>/dev/null; then
    echo 'Attempt 2 is already queued or running.' >&2
    exit 1
fi
nohup bash scripts/wait_and_run_attempt2.sh > runs/attempt2.log 2>&1 < /dev/null &
echo "$!" > runs/attempt2.pid
echo "Independent attempt 2 queued with PID $!."
