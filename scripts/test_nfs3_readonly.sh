#!/usr/bin/env bash
set -euo pipefail
cd /root
mkdir -p /mnt/bioreason-nfs3
timeout -k 2s 15s mount -t nfs -o ro,vers=3,proto=tcp,soft,timeo=30,retrans=1,nosharecache,nordirplus,nolock nfs.fin-02.datacrunch.io:/bioreason-wsp-20261111-cache-ZDCPFAM0CBB5 /mnt/bioreason-nfs3
findmnt -no SOURCE,FSTYPE,OPTIONS /mnt/bioreason-nfs3
timeout -k 2s 8s cat /mnt/bioreason-nfs3/bioreason-wsp/cache/evo2_raw/identity.json
timeout -k 2s 8s stat /mnt/bioreason-nfs3/bioreason-wsp/checkpoints/runtime/config.json
