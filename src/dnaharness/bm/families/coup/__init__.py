"""bm-coup: thermodynamic coupling (family T of the mechanism suite, docs/MECHANISM_EVAL_PLAN.md).

  common.py      paths, seeds, measurement-quality cuts, geometry cuts, matching tolerances, GATE
  build_data.py  MegaScale -> v1/triples.jsonl.gz -> mmseqs domain clusters + split -> matched pairs
  probes.py      the three reference predictors (W, R, S), the shortcut probes and the gate command

The question an item asks: two double mutants of one domain, matched on their additive prediction and
stability headroom, with all four single ddG values given -- which deviates more from additivity?
Matching puts the numbers in the prompt at chance, so the only remaining signal is whether the two
substituted positions touch in the folded structure, which has to come from the sequence.
"""
