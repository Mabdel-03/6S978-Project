#!/bin/bash
#SBATCH -J pe-env-pe-cw
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-env-pe-cw-%j.out
#
# CellWhisperer worker env (py3.10). The 6S978 bm-cw env is never mutated or copied: its package set is pinned in
# locks/env/pe-cw.in.txt, and its two editable checkouts are replaced by clean `git archive` mirrors at their pins
# (read-only on the source repo; nothing is built inside it). Geneformer is mirrored for its tokenizer dictionaries.
set -euo pipefail
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
REPO_PE=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
SRC_CW=/orcd/data/lhtsai/001/mabdel03/6S978/bm/cellwhisperer/repo
CW_PIN=29843cf308704e019048424b0c3b98179628358a
LLAVA_PIN=59a00c2bc9883c610206b82d33e8c8ce12d2cd80
GF_PIN=17203854502b6da7f730f5b8a61ed6bbdaef1ba4
export UV_CACHE_DIR="$PE/cache/uv" UV_PYTHON_INSTALL_DIR="$PE/cache/uv-python" XDG_CACHE_HOME="$PE/cache"
export TMPDIR="/tmp/pe-env-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
UV=/home/mabdel03/.local/bin/uv
DEST="$PE/envs/pe-cw"
MIR="$PE/src-mirror"
[ -e "$DEST" ] && { echo "refusing: $DEST exists"; exit 2; }
mkdir -p "$MIR"
mirror() {  # <git dir> <pin> <dest>
  local g="$1" pin="$2" d="$3"
  if [ ! -e "$d/.pe_mirror" ]; then
    rm -rf "$d.tmp"; mkdir -p "$d.tmp"
    git -C "$g" archive --format=tar "$pin" | tar -x -C "$d.tmp"
    echo "$pin" > "$d.tmp/.pe_mirror"; rm -rf "$d"; mv "$d.tmp" "$d"
  fi
  [ "$(cat "$d/.pe_mirror")" = "$pin" ] || { echo "mirror pin mismatch $d"; exit 3; }
}
mirror "$SRC_CW" "$CW_PIN" "$MIR/cellwhisperer-${CW_PIN:0:7}"
mirror "$SRC_CW/modules/LLaVA" "$LLAVA_PIN" "$MIR/LLaVA-${LLAVA_PIN:0:7}"
mirror "$SRC_CW/modules/Geneformer" "$GF_PIN" "$MIR/Geneformer-${GF_PIN:0:7}"
chmod -R a-w "$MIR/cellwhisperer-${CW_PIN:0:7}" "$MIR/LLaVA-${LLAVA_PIN:0:7}" "$MIR/Geneformer-${GF_PIN:0:7}"
cd "$REPO_PE"
"$UV" venv --python 3.10 "$DEST"
# exact clone of a complete freeze: --no-deps (bm-cw itself carries scgpt==0.1.9 whose metadata pins torch 1.13 next
# to the torch 2.1.2 actually used, so a resolver refuses the set); conflicts are recorded, not resolved away
"$UV" pip install --python "$DEST/bin/python" --no-deps -r locks/env/pe-cw.in.txt
"$UV" pip check --python "$DEST/bin/python" > "$REPO_PE/locks/env/pe-cw.pipcheck.txt" 2>&1 || true
# non-editable installs build in $TMPDIR from a writable copy (the mirrors are read-only)
for pkg in "cellwhisperer-${CW_PIN:0:7}" "LLaVA-${LLAVA_PIN:0:7}"; do
  cp -r "$MIR/$pkg" "$TMPDIR/$pkg"; chmod -R u+w "$TMPDIR/$pkg"
  "$UV" pip install --python "$DEST/bin/python" --no-deps "$TMPDIR/$pkg"
done
"$UV" pip install --python "$DEST/bin/python" --no-deps -e "$REPO_PE"
"$UV" pip freeze --python "$DEST/bin/python" | grep -v "^-e " > "$REPO_PE/locks/env/pe-cw.resolved.txt"
"$DEST/bin/python" -c "import perturb_eval, torch, transformers, sys; print('ok', sys.version.split()[0], torch.__version__, transformers.__version__)"
"$DEST/bin/python" -c "import cellwhisperer, llava; print('cw ok')" || echo "[pe-env] WARNING: cellwhisperer/llava import failed (engine will report unavailable)"
touch "$DEST/.pe_complete"
echo "[pe-env] built $DEST"
