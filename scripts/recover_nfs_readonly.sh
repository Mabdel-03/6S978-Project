#!/usr/bin/env bash
set -euo pipefail
# PID 1929 is the read-only recovery directory scan, not model inference.
if test -e /proc/1929/comm && test "$(cat /proc/1929/comm)" = python3; then kill -KILL 1929; fi
mkdir -p /mnt/bioreason-readonly
if ! mountpoint -q /mnt/bioreason-readonly; then
    timeout -k 2s 15s mount -t nfs -o ro,vers=4.1,soft,timeo=50,retrans=1,nosharecache nfs.fin-02.datacrunch.io:/bioreason-wsp-20261111-cache-ZDCPFAM0CBB5 /mnt/bioreason-readonly
fi
findmnt -no SOURCE,FSTYPE,OPTIONS /mnt/bioreason-readonly
timeout -k 2s 12s stat /mnt/bioreason-readonly/bioreason-wsp/cache/evo2_raw/identity.json
timeout -k 2s 12s cat /mnt/bioreason-readonly/bioreason-wsp/cache/evo2_raw/identity.json
