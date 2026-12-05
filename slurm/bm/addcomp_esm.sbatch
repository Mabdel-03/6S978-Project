#!/bin/bash
# Family D atom-probe features: ESM2 masked-marginals for MegaScale's 870 mutated sites.
# CPU only and deliberately so -- ~1,059 forward passes of a 70-token sequence, so this never needs
# to queue behind a GPU job. Family D's probe-stage gate is blocked on `atom_probe` until it lands.
#   sbatch slurm/bm/addcomp_esm.sbatch
#SBATCH -J addcomp-esm
#SBATCH -p mit_normal
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/addcomp_esm_%j.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO/src DNAH_ROOT=$R
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
export TMPDIR="/tmp/dnah-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"
echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?}"
$R/envs/bm-brp/bin/python -m dnaharness.bm.families.addcomp.esm_atoms --batch 8 --device cpu
echo "=== re-running the probe-stage gate with the ESM atom probe ==="
$R/envs/bm-brp/bin/python -m dnaharness.bm.families.addcomp.probes gate || true
