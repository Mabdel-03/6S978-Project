"""bm-prot2text: protein function description with Prot2Text-V2 (BioMirage, Fang et al. 2026).

Data prep, conditions, pair selection, generation and BERTScore scoring reuse BioMirage's prot2text_driver
(third_party/bio-mirage/input_use/models/prot2text_driver) unmodified; this package converts its request files
into bm Harbor tasks, converts native-arm answers back into the driver's generation format, and adds the
functional-class probe study (targets.py, embed.py, probes.py).

Paths: R/bm/prot2text (manifest, emb/, the BioMirage results tree under biomirage/), R/datasets/bm-prot2text
(Harbor tasks), R/bm_runs/prot2text/prot2text-v2/<condition>/answers.jsonl, results/bm/prot2text (repo).
Environment: R/envs/bm-prot2text, `source R/bm/prot2text/env.sh`.
"""
from __future__ import annotations

import os
from pathlib import Path

FAMILY = "prot2text"
MODEL = "prot2text-v2"
R = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
BM = R / "bm" / FAMILY
BIOMIRAGE = Path(os.environ.get("INPUT_USE_RESULTS_DIR", str(BM / "biomirage"))) / "protein" / "prot2text_v2"
REPO = Path(__file__).resolve().parents[5]
RESULTS = REPO / "results" / "bm" / FAMILY
RUNS = R / "bm_runs" / FAMILY / MODEL

# BioMirage request condition (+ shuffle seed) -> bm condition name
COND_MAP = {
    ("native_full", -1): "wt",
    ("seq_only_intact", -1): "no_name_taxon",
    ("native_shuffle", 0): "shuf_seq",
    ("native_shuffle", 1): "shuf_seq.s1",
    ("native_shuffle", 2): "shuf_seq.s2",
    ("seq_only_shuffle", 0): "no_name_taxon+shuf_seq",
    ("seq_only_shuffle", 1): "no_name_taxon+shuf_seq.s1",
    ("seq_only_shuffle", 2): "no_name_taxon+shuf_seq.s2",
    ("Aseq_Bname", -1): "conf_seqA_nameB",
    ("Bseq_Aname", -1): "conf_seqA_nameB",
}
CONDITIONS = ["wt", "no_name_taxon", "shuf_seq", "shuf_seq.s1", "shuf_seq.s2", "no_name_taxon+shuf_seq",
              "no_name_taxon+shuf_seq.s1", "no_name_taxon+shuf_seq.s2", "conf_seqA_nameB"]
