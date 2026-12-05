#!/bin/bash
# bm-goprot OOD-family native arm: BioReason-Pro over R/datasets/bm-goprot-oodfam.
# Answers go to R/bm_runs/goprot-oodfam/<model>/<condition>/ (--run_family), so the main study's runs
# are untouched. BRP_NO_OVERRIDES keeps R/bm/goprot/runner_overrides.json (written for the main study's
# conditions and subsets) out of this run; batch size / memory are passed explicitly.
#   sbatch --array=0-3 --export=ALL,MT=rl,NSHARD=4,CONDS="wt shuf_esm3 no_gogpt no_gogpt_shuf_esm3" \
#          slurm/bm/goprot_oodfam_brp.sbatch
#SBATCH -J bm-goprot-oodbrp
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/goprot_oodfam_brp_%x_%A_%a.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH=$REPO/src BRP_NO_OVERRIDES=1
MT=${MT:-rl}
NSHARD=${NSHARD:-1}
CONDS=${CONDS:-"wt shuf_esm3 no_gogpt no_gogpt_shuf_esm3"}
DS=$R/datasets/bm-goprot-oodfam
dirs=""
for c in $CONDS; do dirs="$dirs $DS/$c"; done
SH=""
if [ "$NSHARD" -gt 1 ]; then SH="--shard ${SLURM_ARRAY_TASK_ID:-0}/$NSHARD"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -f $DS/_meta/READY ] || { echo "tasks not ready"; exit 1; }
cd $R/logs/bm
$R/envs/bm-brp/bin/python -u -m dnaharness.bm.models.bioreason_pro --model_type $MT --run_family goprot-oodfam \
    --dataset $dirs $SH --batch_size ${BS:-64} --gpu_memory_utilization ${GMU:-0.62} ${CLAIM:+--claim}
