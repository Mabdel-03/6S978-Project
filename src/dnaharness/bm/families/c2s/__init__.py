"""bm family `c2s`: Cell2Sentence-Scale (Gemma-2 2B / 27B) multiple-choice cell type annotation on the five
BioMirage atlases (Fang et al. 2026, App. A.1.3, Table S1). The atlases are shared with the `cellwhisperer` family.

  common.py    atlas registry (CELLxGENE / GEO sources), paths, the C2S multiple-choice template, condition names
  data.py      atlas preparation (log1p of raw counts, upper-cased symbols, the atlas's own cell type column) and
               item building: balanced eval cells (>= 1,000 expressed genes, not "unknown", >= 3 DEGs in the
               sentence), a disjoint balanced probe TRAIN pool, gene sentences, DEGs and the BioMirage conditions
               (imported from the vendored third_party/bio-mirage so conditions match the paper)
  build.py     Harbor tasks R/datasets/bm-c2s/<condition>/<task>/ (bm.harbor.TaskWriter)
  conflict.py  the immune3 evidence conflict (Cell Ontology description of another type, BioMirage B.2)
  probes.py    bag-of-genes / HVG probes on the train pool, scored on the eval cells (donor-group folds)
  analysis.py  scoring of the native-arm answers, CIs, summary tables
"""
