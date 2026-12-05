#!/bin/bash
# Resubmit rendered job dirs (by name) through serve_and_run.sbatch; an existing job resumes and re-runs
# infrastructure failures (default DNAH_RESUME_FILTER in the sbatch). Updates logs/sweep_jobs.tsv.
#   bash scripts/resubmit.sh exp_a_shared-c2of8 [more job names...]
# Partitions / exclusions / wall time: DNAH_PARTITIONS, DNAH_EXCLUDE (default: none), DNAH_TIME (ou_bcs_high: 04:00:00).
# Jobs whose name contains "qwen32b" get 2 A100s (Qwen3-32B, tensor parallel 2).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="${DNAH_ROOT:-$(sed -n 's/^root: *//p' configs/paths.yaml | sed 's/ *#.*//')}"
EXC="${DNAH_EXCLUDE-}"   # was node3904 during the 2026-11-21 sandbox-leak recovery; excluding a pi_* partition's only node makes jobs BadConstraints
for name in "$@"; do
  d="$ROOT/jobs/$name"; [ -d "$d" ] || { echo "no job dir $d"; exit 2; }
  case "$name" in
    *qwen32b*)    P="${DNAH_PARTITIONS:-ou_bcs_normal,pi_tpoggio,pi_manoli}"; R=(--gres=gpu:a100:2 -c 28 --mem=160G --time="${DNAH_TIME:-20:00:00}") ;;
    sft_teacher*) P="${DNAH_PARTITIONS:-ou_bcs_low,pi_tpoggio,ou_bcs_normal}"; R=(--gres=gpu:2 -c 28 --mem=160G --time=12:00:00) ;;
    vep_sft_eval*) P="${DNAH_PARTITIONS:-ou_bcs_normal,pi_tpoggio,ou_bcs_low}"; R=(--gres=gpu:2 -c 28 --mem=160G --time="${DNAH_TIME:-20:00:00}") ;;  # 4 students + helper
    *)            P="${DNAH_PARTITIONS:-ou_bcs_normal,pi_tpoggio,ou_bcs_low}"; R=(--gres=gpu:1 -c 28 --mem=96G --time="${DNAH_TIME:-20:00:00}") ;;
  esac
  id=$(sbatch --parsable -J "dnah-$name" -p "$P" ${EXC:+--exclude=$EXC} "${R[@]}" -o "logs/slurm-%x-%j.out" slurm/serve_and_run.sbatch "$d")
  if grep -q -P "\t$name\$" logs/sweep_jobs.tsv; then sed -i -E "s/^[0-9]+\t$name\$/$id\t$name/" logs/sweep_jobs.tsv; else printf "%s\t%s\n" "$id" "$name" >> logs/sweep_jobs.tsv; fi
  echo "$name -> $id"
done
