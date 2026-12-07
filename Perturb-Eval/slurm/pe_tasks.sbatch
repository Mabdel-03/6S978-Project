#!/bin/bash
#SBATCH -J pe-tasks
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 8:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-tasks-%j.out
#
# G4 task generation.
#   sbatch slurm/pe_tasks.sbatch assets                 # matched-control assets (control cells only)
#   sbatch slurm/pe_tasks.sbatch programs [--only D02]  # P05 program definitions + eps_prog (control cells only)
#   sbatch slurm/pe_tasks.sbatch support P06            # TRAIN-only measured support exports (policy-enforced)
#   sbatch slurm/pe_tasks.sbatch legacy-index           # T-D01 inventory + label-free legacy row index (private step)
#   sbatch slurm/pe_tasks.sbatch family P03             # public phase under the private-read guard, then gold
set -euo pipefail
MODE="$1"; shift
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
ENV="$PE/envs/pe-orch"
export XDG_CACHE_HOME="$PE/cache" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
echo "[pe-tasks] $MODE $* node $(hostname) job ${SLURM_JOB_ID:-local} $(date -u +%FT%TZ)"
case "$MODE" in
  assets) "$ENV/bin/perturb-eval" tasks assets --root "$PE" "$@" ;;
  programs) "$ENV/bin/perturb-eval" tasks programs --root "$PE" "$@" ;;
  support) "$ENV/bin/perturb-eval" tasks support --root "$PE" --family "$1" ;;
  legacy-index) "$ENV/bin/python" -m perturb_eval.tasks.build legacy-index --root "$PE" ;;
  family) FAM="$1"; shift
          "$ENV/bin/python" -I -m perturb_eval.tasks.build public --root "$PE" --family "$FAM" "$@"
          "$ENV/bin/python" -m perturb_eval.tasks.build private --root "$PE" --family "$FAM" ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
echo "[pe-tasks] done $(date -u +%FT%TZ)"
