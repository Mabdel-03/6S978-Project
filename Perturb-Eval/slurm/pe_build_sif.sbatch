#!/bin/bash
#SBATCH --job-name=pe-build-sif
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/compute/bcs/001/mabdel03/perturb-eval/logs/%x-%j.out
# Build the Perturb-Eval CPU sandbox SIF, content-address it, record the lock. Usage: sbatch pe_build_sif.sbatch <repo>
set -euo pipefail
REPO="${1:?repo path}"
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
export APPTAINER_CACHEDIR=$PE/cache/apptainer APPTAINER_TMPDIR=${TMPDIR:-/tmp}/pe-apptainer-$SLURM_JOB_ID
mkdir -p "$APPTAINER_TMPDIR" "$PE/sif"
source /etc/profile.d/modules.sh; module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
DEF="$REPO/Perturb-Eval/containers/perturb-eval-cpu.def"
TMP="$PE/sif/.build-$SLURM_JOB_ID.sif"
apptainer build --fakeroot "$TMP" "$DEF"
SHA=$(sha256sum "$TMP" | cut -d' ' -f1)
OUT="$PE/sif/perturb-eval-cpu-${SHA:0:12}.sif"
mv -n "$TMP" "$OUT"; chmod a-w "$OUT"
DEFSHA=$(sha256sum "$DEF" | cut -d' ' -f1)
printf '{"sif": "%s", "sha256": "%s", "def_sha256": "%s", "apptainer": "%s", "built_by_job": "%s"}\n' \
  "$OUT" "$SHA" "$DEFSHA" "$(apptainer --version)" "$SLURM_JOB_ID" > "$PE/sif/perturb-eval-cpu.lock.json"
cat "$PE/sif/perturb-eval-cpu.lock.json"
rm -rf "$APPTAINER_TMPDIR"
