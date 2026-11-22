#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
if test -e runs/attempt1.pid && kill -0 "$(cat runs/attempt1.pid)" 2>/dev/null; then
    echo 'Attempt 1 is already queued or running.' >&2
    exit 1
fi
test ! -e attempts/attempt1/delta.pt
nohup bash scripts/wait_and_run_attempt1.sh > runs/attempt1.log 2>&1 < /dev/null &
echo "$!" > runs/attempt1.pid
echo "Attempt 1 queued behind baseline replication and harness freeze, PID $!."
