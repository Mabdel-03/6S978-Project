#!/bin/bash
#SBATCH -J pe-cw-lock
#SBATCH -p ou_bcs_normal,ou_bcs_low,mit_preemptable
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-cw-lock-%j.out
#
# Builds the content-addressed CellWhisperer v1 snapshot ($PE/models/cellwhisperer_v1/{blobs,snapshot}) from the
# hash-verified release copies and writes locks/models/cellwhisperer_v1*.json (models/cw_lock.py). CPU only;
# refuses to overwrite a lock whose files_digest would change.
#   sbatch slurm/pe_cw_lock.sbatch
set -euo pipefail
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
"$PE/envs/pe-orch/bin/python" -m perturb_eval.models.cw_lock build
