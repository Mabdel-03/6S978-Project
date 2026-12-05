#!/bin/bash
# OOD compositional suite, family R: the bio-posttrain Qwen3-1.7B series (base | cpt | sft | rl) on the sample.
#   sbatch --export=ALL,M=rl,EVO2=blocked slurm/bm/ood_bpt_dna.sbatch      EXTRA="--limit 4" for a smoke run
#SBATCH -J bm-ood-bptdna
#SBATCH -p pi_manoli,pi_tpoggio,ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/ood_bptdna_%j.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=$REPO/src DNAH_ROOT=$R
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export TMPDIR="/tmp/dnah-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $R/logs/bm
$R/envs/serve/bin/python -u -m dnaharness.bm.models.bioposttrain_dna_ood --model ${M:-rl} --evo2 ${EVO2:-blocked} ${EXTRA:-}
