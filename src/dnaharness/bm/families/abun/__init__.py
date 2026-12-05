"""bm-abun -- family A of the mechanism suite: abundance versus function.

  common.py      paths, the 11 dual-phenotype assays, where each functional surface comes from,
                 and the pre-registered gate (including a stated deviation from family T's)
  build_data.py  sites    -> v1/sites.json      functional surface per protein, numbering validated
                 variants -> v1/variants.parquet abundance x function, with burial and site distance
                 pairs    -> v1/<split>.pairs.jsonl  matched-pair items + v1/split.json
  probes.py      gate     -> results/bm/abun/v1/gate.json   W / S / R, shortcuts, verdict

The item is two variants of one protein matched on measured abundance, one functional and one not:
which lost function? Matching holds the naive biconditional at chance, so the only thing left to
read is where each substitution sits relative to the functional surface.
"""
