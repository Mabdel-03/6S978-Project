#!/bin/bash
#SBATCH --job-name=bm-medea-tfcge
#SBATCH --partition=pi_manoli,ou_bcs_low,ou_bcs_normal
#SBATCH --requeue
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# TF-Sapiens CGE recomputation (resumable: groups already written are skipped).
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export PYTHONPATH=$REPO/src DNAH_ROOT=$R HF_HOME=$R/hf_cache
cd $R/bm/medea
nvidia-smi --query-gpu=name --format=csv
$R/envs/bm-tf/bin/python -m dnaharness.bm.families.medea_tfcge "$@"
