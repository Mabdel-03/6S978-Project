"""bm family `rulecomp` (family B of docs/OOD_REASONING_TASKS.md): boolean rule composition over
protein properties the model must read out of an embedding.

One item gives an opaque protein handle, a coarsened organism, and a natural-language predicate over
k properties ("suitable if it is secreted and has no disulfide bond"); the answer is `accept` or
`reject`. The protein is never named, so the answer cannot be recalled; the predicate is drawn from a
grammar whose *combinations* are held out, so it cannot be interpolated either.

This is the only family in the study whose validity depends on our sampling rather than on the source
data, which is why the balancing is a solver with tests rather than a sampling heuristic.

  rules.py       the grammar (Rule / Term), evaluation over known-or-unknown property values, rule
                 enumeration, the leak diagnostics, and the double-balanced assignment solver
  common.py      paths, caps, seeds, the property registry and its UniProt query pairs  [Wave 2]
  build_data.py  the shared pool and per-property positive/negative sets from UniProt + GOA  [Wave 2]
  features.py    ESM3 embeddings and the covariate matrix for the leak probe  [Wave 2]
  tasks.py       Harbor tasks R/datasets/bm-rulecomp/<condition>/<task>/  [Wave 2]
  probes.py      per-property probes (the extraction ceiling), the flat rule-answer probe, the
                 covariate probe, and `gate`  [Wave 3]
  analysis.py    native-arm scoring, the composition premium, the summary tables  [Wave 3]

Conditions: `wt`, `shuf_prot`, `no_prot` (rule only -- chance by construction), `no_rule` (asks for
the properties directly, which separates extraction from composition), `conf_prot` (another
protein's handle with this rule; `gold_b` is that protein's answer).
"""
