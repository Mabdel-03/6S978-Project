#!/bin/bash
#SBATCH -J pe-tables
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-tables-%j.out
# G2: feature/construct/QC tables for every built store of the given sources.
#   sbatch slurm/pe_tables.sbatch "--only D02 --only D03"
set -euo pipefail
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
# shellcheck disable=SC2086
"$PE/envs/pe-orch/bin/perturb-eval" data tables $1
