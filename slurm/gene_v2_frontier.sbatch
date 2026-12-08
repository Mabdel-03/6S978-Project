#!/bin/bash
#SBATCH --job-name=gene-v2-frontier
#SBATCH --partition=pi_mghassem
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:30:00
#SBATCH --exclude=node3311,node1625
# Frontier models on gene track v2 (appendix F19), OpenRouter, CPU only. All arms in one process behind ONE shared limit
# of 4 requests in flight (gene_v2_frontier run-all), served in priority order: Sonnet 5.5 tool arm, Sonnet 5.5 no tool,
# GPT-6.2-sol no tool, Gemini 3.8 Flash no tool (its true-name condition last). Per-arm budgets sum to $14.30; each is
# also capped at $15 minus everything already recorded under $F (gene_v2_frontier.GLOBAL_CAP). Resumable.
#   sbatch -o ~/orcd/scratch/6S978/bench/v2_kd/frontier/logs/slurm-%j.out slurm/gene_v2_frontier.sbatch
set -u
export TMPDIR="$(mktemp -d /tmp/${USER}_gv2f_XXXXXX)"; trap 'rm -rf "$TMPDIR"' EXIT
cd ~/projects/6S978-Project
export PYTHONPATH="$PWD/src" OPENROUTER_KEY_FILE=~/.openrouter_key
PY=/orcd/pool/005/hmor/6S978/envs/main/bin/python
F=~/orcd/scratch/6S978/bench/v2_kd/frontier
$PY -m dnaharness.bench.gene_v2_frontier run-all --root $F --spec tool:anthropic/claude-sonnet-5.5:4.2 \
    --spec notool:anthropic/claude-sonnet-5.5:4.8 --spec notool:openai/gpt-6.2-sol:1.8 \
    --spec notool:google/gemini-3.8-flash:3.5 >> $F/logs/run_all.log 2>&1
$PY -m dnaharness.bench.gene_v2_frontier cost --root $F > $F/logs/cost.txt
echo done
