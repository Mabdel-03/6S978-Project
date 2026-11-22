#!/usr/bin/env bash
set -euo pipefail
cd /root
# Model inference has not started on this replacement instance.
test ! -f /data/bioreason-wsp/runs/a100_runtime_restored.json
findmnt -no SOURCE,FSTYPE,OPTIONS /data
umount /data
if test -w /sys/module/nfs/parameters/nfs4_unique_id; then
    cat /sys/module/nfs/parameters/nfs4_unique_id > /root/bioreason_previous_nfs_client_id.txt
    printf '%s' 'bioreason-b51a895053d14d25859b239f0759ff43-recovery' > /sys/module/nfs/parameters/nfs4_unique_id
fi
timeout -k 2s 20s mount -t nfs4 -o rw,vers=4.1,proto=tcp,nconnect=4,nosharecache,timeo=100,retrans=2 nfs.fin-02.datacrunch.io:/bioreason-wsp-20261111-cache-ZDCPFAM0CBB5 /data
findmnt -no SOURCE,FSTYPE,OPTIONS /data
timeout -k 2s 8s cat /data/bioreason-wsp/cache/evo2_raw/identity.json
timeout -k 2s 8s stat /data/bioreason-wsp/checkpoints/runtime/config.json
