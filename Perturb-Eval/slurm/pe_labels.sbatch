#!/bin/bash
#SBATCH -J pe-labels
#SBATCH -p ou_bcs_normal,ou_bcs_low,mit_preemptable
#SBATCH --requeue
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-labels-%j.out
#
# G3 split + label pipeline (private gold; nothing public is written).
#   sbatch slurm/pe_labels.sbatch splits                 # build every split profile (exit 3 = leakage hard stop)
#   sbatch slurm/pe_labels.sbatch responsiveness         # train-only responsiveness per (profile, context)
#   sbatch slurm/pe_labels.sbatch build D02 [FILE]       # K=48 panel labels for one source (or one file)
#   sbatch slurm/pe_labels.sbatch programs D02 [FILE]    # P05 program labels (controls-only margin)
#   sbatch slurm/pe_labels.sbatch contrasts [--pair ID]  # P06 contrast labels + label-free panels
#   sbatch slurm/pe_labels.sbatch interactions           # P08 interaction labels + P07/P08 panels (after build D04)
#   sbatch slurm/pe_labels.sbatch doses                  # P09 dose-series labels/shapes/panels (G08i, G08e)
#   sbatch slurm/pe_labels.sbatch summarize [--freeze]   # parity + NT-null + epsilon yield from train/dev only
#   sbatch slurm/pe_labels.sbatch baselines              # train-only baseline fits scored on DEV labels
#   sbatch slurm/pe_labels.sbatch repro D05 FILE         # byte-identical outcomes rerun into $PE/derived/repro/
set -euo pipefail
MODE="$1"; shift
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
ENV="$PE/envs/pe-orch"
export XDG_CACHE_HOME="$PE/cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"  # DR-017: 1 BLAS thread + numpy SIMD pin
unset OPENBLAS_CORETYPE  # DR-017 amendment 2: a forced core type is forbidden
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
echo "[pe-labels] $MODE $* node $(hostname) job ${SLURM_JOB_ID:-local} $(date -u +%FT%TZ)"
set +e
case "$MODE" in
  splits)         "$ENV/bin/perturb-eval" splits build --root "$PE" ;;
  responsiveness) "$ENV/bin/perturb-eval" labels responsiveness --root "$PE" ;;
  build)          SID="$1"; shift
                  if [ $# -gt 0 ]; then "$ENV/bin/perturb-eval" labels build --root "$PE" --only "$SID" --file "$1"
                  else "$ENV/bin/perturb-eval" labels build --root "$PE" --only "$SID"; fi ;;
  programs)       SID="$1"; shift
                  if [ $# -gt 0 ]; then "$ENV/bin/perturb-eval" labels programs --root "$PE" --only "$SID" --file "$1"
                  else "$ENV/bin/perturb-eval" labels programs --root "$PE" --only "$SID"; fi ;;
  contrasts)      "$ENV/bin/perturb-eval" labels contrasts --root "$PE" "$@" ;;
  interactions)   "$ENV/bin/perturb-eval" labels interactions --root "$PE" "$@" ;;
  doses)          "$ENV/bin/perturb-eval" labels doses --root "$PE" "$@" ;;
  summarize)      "$ENV/bin/perturb-eval" labels summarize --root "$PE" "$@" ;;
  baselines)      "$ENV/bin/perturb-eval" baselines evaluate --root "$PE" --partition dev "$@" ;;
  repro)          SID="$1"; FILE="$2"; OUT="$PE/derived/repro/${SLURM_JOB_ID:-local}"
                  "$ENV/bin/perturb-eval" data outcomes --root "$PE" --only "$SID" --file "$FILE" --out-root "$OUT"
                  rc=$?
                  [ $rc -eq 0 ] && "$ENV/bin/python" - "$PE" "$OUT" "$SID" <<'EOF'
import json, sys
from pathlib import Path
from perturb_eval.data.outcomes import npz_content_sha256
pe, out, sid = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
res = {}
for p in sorted((out / "derived" / "outcomes" / sid).glob("*.npz")):
    ref = pe / "derived" / "outcomes" / sid / p.name
    a, b = npz_content_sha256(p), npz_content_sha256(ref)
    res[p.name] = {"rerun_content_sha256": a, "stored_content_sha256": b, "identical": a == b}
if not res:  # nothing was rerun (e.g. --file did not match a bare file name): a usage error, not a mismatch
    print(json.dumps({"byte_identical": None, "n": 0, "error": "no outcomes file was rerun"}))
    sys.exit(2)
ok = all(v["identical"] for v in res.values())
(out / "repro.json").write_text(json.dumps({"source_id": sid, "files": res, "byte_identical": ok}, indent=1))
print(json.dumps({"byte_identical": ok, "n": len(res)}))
sys.exit(0 if ok else 3)
EOF
                  ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
rc=$?
set -e
echo "[pe-labels] exit $rc $(date -u +%FT%TZ)"
exit $rc
