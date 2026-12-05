"""bm family `cellwhisperer`: the released CellWhisperer chat model (LLaVA on Mistral-7B-Instruct-v0.2, Z_CW from
the CLIP checkpoint cellwhisperer_clip_v1.ckpt over Geneformer 12L-30M) on the same eval cells as `c2s`
(BioMirage App. A.1.3 / A.2, Figs. 2f, 3e; code: third_party/bio-mirage/input_use/models/cellwhisperer_driver).

  build.py     cell table, Z_CW embedding commands, pairs (BioMirage make_pairs), Harbor tasks
               R/datasets/bm-cellwhisperer/<condition>/<task>/
  analysis.py  1 - perplexity quantile, multiple-choice accuracy (per-token / summed / label-centred), conflicts,
               probes on Z_CW / Geneformer, summary
"""
