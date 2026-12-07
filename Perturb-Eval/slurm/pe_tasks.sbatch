#!/bin/bash
#SBATCH -J pe-tasks
#SBATCH -p ou_bcs_normal,ou_bcs_low,mit_preemptable
#SBATCH --requeue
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
#   sbatch slurm/pe_tasks.sbatch family P03 --view metadata_only   # DGN01 paired view -> task set v0.1.0-view-metadata_only
#   sbatch slurm/pe_tasks.sbatch synthetic              # S01-S03 (dev 150 / test 600 each), public + gold
#   sbatch slurm/pe_tasks.sbatch i01-index              # I01 private step: GSE lock + inventory, label-free index
#   sbatch slurm/pe_tasks.sbatch m04-index              # M04 private step: D07 lock, allowlist index, DR-018 audit
#   sbatch slurm/pe_tasks.sbatch mechanism              # M01/M02 (D05 UPR): readout assets, labels, support, public, gold
#   sbatch slurm/pe_tasks.sbatch i02                    # I02: train/dev class design, train-only signature export, public, gold
#   sbatch slurm/pe_tasks.sbatch regold                 # after a SCORER_VERSION bump: gold-only rebuild + diff check
#   sbatch slurm/pe_tasks.sbatch release <name> <F>...  # immutable release: validation, oracle via the real grader
#                                                       # (<F> may be F@<task-set>, e.g. P03@v0.1.0-view-metadata_only)
set -euo pipefail
MODE="$1"; shift
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
ENV="$PE/envs/pe-orch"
export XDG_CACHE_HOME="$PE/cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"  # DR-017: 1 BLAS thread + numpy SIMD pin
unset OPENBLAS_CORETYPE  # DR-017 amendment 2: a forced core type is forbidden
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
echo "[pe-tasks] $MODE $* node $(hostname) job ${SLURM_JOB_ID:-local} $(date -u +%FT%TZ)"
case "$MODE" in
  assets) "$ENV/bin/perturb-eval" tasks assets --root "$PE" "$@" ;;
  programs) "$ENV/bin/perturb-eval" tasks programs --root "$PE" "$@" ;;
  support) "$ENV/bin/perturb-eval" tasks support --root "$PE" --family "$1" ;;
  legacy-index) "$ENV/bin/python" -m perturb_eval.tasks.build legacy-index --root "$PE" ;;
  i01-index|m04-index) "$ENV/bin/python" -m perturb_eval.tasks.build "$MODE" --root "$PE" ;;
  synthetic) "$ENV/bin/python" -m perturb_eval.tasks.build synthetic --root "$PE" "$@" ;;
  family) FAM="$1"; shift
          "$ENV/bin/python" -I -m perturb_eval.tasks.build public --root "$PE" --family "$FAM" "$@"
          "$ENV/bin/python" -m perturb_eval.tasks.build private --root "$PE" --family "$FAM" "$@" ;;
  mechanism) M="$ENV/bin/python -m perturb_eval.tasks.mechanism"; MI="$ENV/bin/python -I -m perturb_eval.tasks.mechanism"
          $MI public-assets --root "$PE"; $M labels --root "$PE"; $M support --root "$PE"
          for F in M01 M02; do $MI public --root "$PE" --family $F; $M gold --root "$PE" --family $F; done ;;
  i02)      M="$ENV/bin/python -m perturb_eval.tasks.signatures"; MI="$ENV/bin/python -I -m perturb_eval.tasks.signatures"
          $M classes --root "$PE"; $M signatures --root "$PE"; $MI public --root "$PE"; $M gold --root "$PE" ;;
  regold)   # scorer-version bump: snapshot, rebuild gold only, prove only scorer.version changed (exit 3 otherwise)
          SNAP="$PE/derived/gold/_regold/${SLURM_JOB_ID:-local}"; mkdir -p "$SNAP"
          for F in P01 P02 I01 M04 M01 M02 I02 S01 S02 S03; do D="$PE/derived/tasks/v0.1.0/$F"
            cp -p "$D/private/gold.jsonl" "$SNAP/$F.gold.jsonl"; cp -p "$D/public/episodes.jsonl" "$SNAP/$F.episodes.jsonl"; done
          for F in P01 P02 I01 M04; do "$ENV/bin/python" -m perturb_eval.tasks.build private --root "$PE" --family $F; done
          for F in M01 M02; do "$ENV/bin/python" -m perturb_eval.tasks.mechanism gold --root "$PE" --family $F; done
          "$ENV/bin/python" -m perturb_eval.tasks.signatures gold --root "$PE"
          "$ENV/bin/python" -m perturb_eval.tasks.build synthetic --root "$PE"
          "$ENV/bin/python" -m perturb_eval.release_build regold-check --root "$PE" --snapshot "$SNAP" ;;
  release)  # sbatch slurm/pe_tasks.sbatch release <name> <F> [<F> ...]
          REL="$1"; shift; FA=(); for F in "$@"; do FA+=(--family "$F"); done
          "$ENV/bin/perturb-eval" tasks build --root "$PE" --release "$REL" "${FA[@]}" ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
echo "[pe-tasks] done $(date -u +%FT%TZ)"
