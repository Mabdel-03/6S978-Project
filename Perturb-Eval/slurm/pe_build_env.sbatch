#!/bin/bash
#SBATCH -J pe-env
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-env-%x-%j.out
#
# Build a Perturb-Eval worker env from a committed input lock (never mutates an existing env):
#   sbatch -J pe-env-pe-vllm slurm/pe_build_env.sbatch pe-vllm 3.12 locks/env/pe-vllm.in.txt
set -euo pipefail
NAME="$1"; PY="$2"; LOCK="$3"
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
REPO_PE=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
export UV_CACHE_DIR="$PE/cache/uv" UV_PYTHON_INSTALL_DIR="$PE/cache/uv-python" XDG_CACHE_HOME="$PE/cache"
export TMPDIR="/tmp/pe-env-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
UV=/home/mabdel03/.local/bin/uv
DEST="$PE/envs/$NAME"
[ -e "$DEST" ] && { echo "refusing: $DEST exists (complete marker: $(ls $DEST/.pe_complete 2>/dev/null || echo none))"; exit 2; }
cd "$REPO_PE"
"$UV" venv --python "$PY" "$DEST"
"$UV" pip install --python "$DEST/bin/python" -r "$LOCK"
"$UV" pip install --python "$DEST/bin/python" --no-deps -e "$REPO_PE"
"$UV" pip freeze --python "$DEST/bin/python" | grep -v "^-e " > "$REPO_PE/locks/env/$NAME.resolved.txt"
"$DEST/bin/python" -c "import perturb_eval, sys; print('ok', sys.version)"
touch "$DEST/.pe_complete"
echo "[pe-env] built $DEST"
