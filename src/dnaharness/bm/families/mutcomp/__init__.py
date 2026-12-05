"""bm family `mutcomp`: compositional generalization from single-mutation effects to multi-mutation
variants (ProteinGym v1, DMS_substitutions). docs/OOD_REASONING_TASKS.md, "Family M".

One item shows two variants of the same wild-type protein, each carrying the SAME number k of amino-acid
substitutions, plus a handle for every constituent single mutant, and asks which variant is fitter. The
substitutions are never named. The in-distribution pieces are single-mutation effects (k = 1) and one
level of composition (k = 2) on training proteins; the held-out test is k >= 3 on proteins whose
wild type shares < 30% identity with every training protein.

  common.py  paths, seeds, caps, assay text
  build.py   ProteinGym -> decomposable variants, homology-grouped assay split, the five corpora,
             ESM3 embedding jobs
  tasks.py   Harbor tasks R/datasets/bm-mutcomp-<split>/<condition>/<task>/ (bm.pairwise)
  probes.py  single-effect extractor, additive oracle, ceiling, flat interpolation baseline, gate inputs
"""
