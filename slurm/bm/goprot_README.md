# bm-goprot pipeline (BioReason-Pro GO prediction)

Order of steps (R = /orcd/data/lhtsai/001/mabdel03/6S978; code in src/dnaharness/bm/families/goprot/):

    PY=$R/envs/serve/bin/python   # any env with requests; data steps run with python -I
    $PY -I .../build_data.py proteome        # 14,105 reviewed human proteins with curated GOA labels
    $PY -I .../build_data.py holdout         # UniProt reviewed, created >= 2026-03-20, non-IEA GO (325)
    $PY -I .../build_data.py pairs           # BioMirage pairs.py builders (raw)
    $PY -I .../build_data.py cap --max_per_family 5 --max_per_term 2 --max_organelle 250 --max_not 150
    $PY -I .../build_data.py sample          # 1,500 proteome eval proteins (seed 20261126+1), all holdout
    $PY -I .../build_data.py interpro        # InterPro API by accession (eval + pairs first, then pool)
    $PY -I .../build_data.py ia              # IA weights from the GOA snapshot
    $PY -I .../tasks.py jobs                 # feature_jobs.jsonl
    sbatch --array=0-3 --export=ALL,NSHARD=4 slurm/bm/goprot_features.sbatch   # GO-GPT + ESM3 (bm-brp env)
    $R/envs/bm-brp/bin/python .../tasks.py write   # manifest.parquet + Harbor tasks, R/datasets/bm-goprot
    sbatch --export=ALL,MT=rl,CONDS="wt shuf_esm3 ..." slurm/bm/goprot_brp.sbatch   # native arm
    $R/envs/bm-brp/bin/python -m dnaharness.bm.families.goprot.analysis merge --model bioreason-pro-rl
    $R/envs/bm-brp/bin/python -m dnaharness.bm.families.goprot.analysis score --model bioreason-pro-rl
    $R/envs/bm-brp/bin/python -m dnaharness.bm.families.goprot.probes family
    $R/envs/bm-brp/bin/python -m dnaharness.bm.families.goprot.probes go       # GPU or CPU job
    $PY -I .../sources.py
