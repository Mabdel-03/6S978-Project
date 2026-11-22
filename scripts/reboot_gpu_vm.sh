#!/usr/bin/env bash
set -euo pipefail
cd /root
echo 'Reboot requested for the rented GPU VM only; persistent storage is retained.'
nohup bash -c 'sleep 2; systemctl reboot' > /root/bioreason_reboot.log 2>&1 < /dev/null &
