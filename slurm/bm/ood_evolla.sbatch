#!/bin/bash
# OOD compositional suite: Evolla-10B (base | dpo) on the single-protein splits of the fixed comparison sample.
#   sbatch --export=ALL,EM=dpo slurm/bm/ood_evolla.sbatch        EXTRA="--limit 8" for a smoke run
#SBATCH -J bm-ood-evolla
#SBATCH -p pi_manoli,pi_tpoggio,ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/ood_evolla_%j.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=$REPO/src DNAH_ROOT=$R
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $R/logs/bm
$R/envs/serve/bin/python -u -m dnaharness.bm.models.evolla_ood --model ${EM:-dpo} \
    ${DATASETS:+--datasets $DATASETS} --batch_size ${BS:-16} ${EXTRA:-}
