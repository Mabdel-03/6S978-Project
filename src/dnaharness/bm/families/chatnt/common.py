"""Shared constants for bm-chatnt (stdlib + numpy only, so the model env and the analysis env both import it).

Every helper that also exists in BioMirage (prompt builder, shuffles, per-example RNG) is imported from the
vendored driver `third_party/bio-mirage/input_use/models/chatnt_driver/chatnt_common.py`, so the three paper
tasks get byte-identical prompts and shuffled sequences. That module sets HF_* / *_OFFLINE env vars when
imported; `bio_mirage_common()` restores the caller's environment afterwards (the model runner then points
HF_HOME at R/hf_cache itself).
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[5]
BIO_MIRAGE = REPO_ROOT / "third_party" / "bio-mirage"
DRIVER_DIR = BIO_MIRAGE / "input_use" / "models" / "chatnt_driver"
STORAGE_ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
FAMILY = "chatnt"
MODEL = "chatnt"

DATA_ID = "InstaDeepAI/ChatNT_training_data"
DATA_REV = "0b44d80063c454fced739eadda26555a735c1d9d"     # = bio-mirage chatnt_common.DATA_REV
MODEL_ID = "InstaDeepAI/ChatNT"
MODEL_REV = "862ba01ce8206f289700e35aa5a2805304c155ca"    # = bio-mirage chatnt_common.MODEL_REV
NT_PUBLIC_ID = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"
NT_PUBLIC_REV = "06615c1660c892fc199840c18123f8385b3542a8"

# The three tasks BioMirage evaluates, in its TASK_ORDER (the selection RNG is shared across them in this order).
PAPER_TASKS = ["NT_splice_sites_donors", "NT_splice_sites_acceptors", "NT_promoter_tata"]

# Every classification task in the test splits of ChatNT_training_data (regression tasks are skipped).
CLASSIFICATION_TASKS = [
    "NT_H3", "NT_H3K14ac", "NT_H3K36me3", "NT_H3K4me1", "NT_H3K4me2", "NT_H3K4me3", "NT_H3K79me3",
    "NT_H3K9ac", "NT_H4", "NT_H4ac", "NT_enhancers", "NT_enhancers_types", "NT_promoter_all",
    "NT_promoter_no_tata", "NT_promoter_tata", "NT_splice_sites_acceptors", "NT_splice_sites_all",
    "NT_splice_sites_donors", "human_chromatin_accessibility_HepG2", "human_dna_methylation_HUES64",
    "human_histone_modifications_H3K27ac_K562", "human_histone_modifications_H3K4me1_K562",
    "human_histone_modifications_H3K4me3_K562", "plant_lncrna_s_bicolor", "plant_pro_seq_m_esculenta",
]
REGRESSION_TASKS = [
    "deepstarr_developmental", "deepstarr_housekeeping", "human_polya", "plant_promoter_strength_leaf",
    "plant_promoter_strength_protoplast", "protein_fluorescence", "protein_meltome", "protein_stability",
    "rna_degradation_human", "rna_degradation_mouse",
]

# Dataset label -> agent-visible answer option. Binary tasks answer yes / no (bm_scoring `binary`);
# the two 3-class tasks answer one of three phrases (bm_scoring `choice`).
MULTICLASS_OPTIONS: Dict[str, Dict[str, str]] = {
    "NT_enhancers_types": {"no": "no enhancer", "yes_strong": "strong enhancer", "yes_weak": "weak enhancer"},
    "NT_splice_sites_all": {"no": "no splice site", "yes_acceptor": "acceptor splice site",
                            "yes_donor": "donor splice site"},
}
BINARY_OPTIONS = {"yes": "yes", "no": "no"}

# Keyword rules mapping a free ChatNT generation to a class of a 3-class task (secondary score only).
GEN_KEYWORDS: Dict[str, Dict[str, List[str]]] = {
    "NT_enhancers_types": {"yes_strong": ["strong"], "yes_weak": ["weak"]},
    "NT_splice_sites_all": {"yes_acceptor": ["acceptor"], "yes_donor": ["donor"]},
}

MAX_EVAL_ITEMS = 2000           # cap per task; balanced classes (BioMirage: <= 1,000 per class)
MAX_TRAIN_ITEMS = 20000         # probe train pool cap per task (balanced classes)
SELECT_SEED = 0                 # = bio-mirage SELECT_SEED
TRAIN_SEED = 20261126
SHUFFLE_SEEDS = (0, 1, 2)       # = bio-mirage SHUFFLE_SEEDS
DINUC_SEED = 0
N_TEMPLATES_PER_CLASS = 4       # 3-class likelihood scoring: top-k train answers per class
BIO_MAX_TOKENS = 512            # released pipeline: bio_tokens_max_length=512, truncation=True

CONDITIONS_ALL = ["wt", "shuf_dna"]
CONDITIONS_PAPER_EXTRA = ["shuf_dna_s1", "shuf_dna_s2", "shuf_dinuc"]


def conditions_for(task: str) -> List[str]:
    return CONDITIONS_ALL + (CONDITIONS_PAPER_EXTRA if task in PAPER_TASKS else [])


def options_for(task: str) -> Dict[str, str]:
    return MULTICLASS_OPTIONS.get(task, BINARY_OPTIONS)


def is_multiclass(task: str) -> bool:
    return task in MULTICLASS_OPTIONS


def bm_dir() -> Path:
    return STORAGE_ROOT / "bm" / FAMILY


def raw_dir() -> Path:
    return bm_dir() / "raw" / "ChatNT_training_data"


def bio_mirage_common():
    """Import bio-mirage's chatnt_common without leaving its env-var side effects in this process."""
    saved = dict(os.environ)
    os.environ.setdefault("INPUT_USE_RESULTS_DIR", str(bm_dir() / "bio_mirage_results"))
    if str(DRIVER_DIR) not in sys.path:
        sys.path.insert(0, str(DRIVER_DIR))
    try:
        mod = importlib.import_module("chatnt_common")
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert mod.DATA_REV == DATA_REV and mod.MODEL_REV == MODEL_REV
    return mod


def load_templates() -> Dict[str, Dict[str, List[str]]]:
    p = bm_dir() / "answer_templates.json"
    return json.loads(p.read_text()) if p.exists() else {}
