#!/bin/bash
#SBATCH -J pe-models
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 6:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-models-%j.out
# Fetch non-gated parent checkpoints at pinned revisions, then lock every registered snapshot (per-file sha256).
set -euo pipefail
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
REPO_PE=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
export HF_HOME="$PE/hf_cache" XDG_CACHE_HOME="$PE/cache" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_ENABLE_HF_TRANSFER=0
cd "$REPO_PE"
"$PE/envs/pe-orch/bin/perturb-eval" models fetch --system gemma4_e4b_it --system pythia_410m --system mistral_7b_instruct_v0p2
"$PE/envs/pe-orch/bin/perturb-eval" models resolve
