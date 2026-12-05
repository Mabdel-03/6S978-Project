"""BioMirage survey task families ("bm"): every task studied in Fang et al. 2026 (arXiv 2610.00898,
BioMirage) and Fesser et al. 2026 (arXiv 2606.16517, bio-posttrain), rebuilt as Harbor task directories,
plus the input-use experiments of BioMirage (perturbation, evidence conflict, linear probe).

Layout (storage root R = configs/paths.yaml `root`):

  R/bm/<family>/                 source data, manifest.parquet, embeddings for probes (emb/<fm>.npz)
  R/datasets/bm-<family>/<cond>/<task_name>/   Harbor tasks (instruction.md, environment/inputs.json,
                                 tests/{test.sh,score.py,bm_scoring.py,gold.json}, solution/solve.sh, task.toml)
  R/datasets/bm-<family>/_meta/  index.jsonl (host-only: gold, condition, item_id, donor ids, ...),
                                 payload.jsonl (handle -> biological input the native model reads)
  R/bm_runs/<family>/<model>/<cond>/answers.jsonl   native-model outputs (one per task), see runner.py

Conditions follow BioMirage: `wt` (intact), `shuf_<input>` (one biological input recomputed from a
shuffled sequence / gene order, everything else fixed), `no_<input>` (input removed), `conf_<spec>`
(evidence conflict: biological input of item A with text input(s) of item B). Each family module lists its
own conditions.

Agents see only instruction.md + environment/inputs.json. Biological inputs a native model reads through its
encoder are referenced by opaque handles (`<PROT:...>`, `<CELL:...>`, `<DNA:...>`, `<RNA:...>`); the host-side
payload maps a handle to the sequence / cell / embedding row. Gold labels live only in tests/ and _meta.
"""
