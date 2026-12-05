"""Shared paths and helpers for the bm-goprot family (BioReason-Pro GO prediction).

Everything large lives under R = /orcd/data/lhtsai/001/mabdel03/6S978:
  R/bm/goprot/raw/        downloads (GO obo, GOA GAF, InterPro lists, UniProt TSV/JSON)
  R/bm/goprot/            manifest.parquet, interpro_by_accession.json, gogpt.json, emb/*.npz, pairs/*
  R/datasets/bm-goprot/   Harbor tasks (TaskWriter)
  R/bm_runs/goprot/       native-arm answers.jsonl per model / condition

BioMirage's own package (third_party/bio-mirage/input_use) is imported for data prep, pair building,
GO DAG, IA and CAFA scoring so the numbers stay comparable with the paper. `use_bio_mirage()` sets the
INPUT_USE_* variables to our downloads before the import.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
BIO_MIRAGE = REPO / "third_party" / "bio-mirage"
BRP_REPO = REPO / "third_party" / "bio-posttrain" / "BioReason-Pro"
ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
FAM = ROOT / "bm" / "goprot"
RAW = FAM / "raw"
MANIFEST = FAM / "manifest.parquet"
EMB = FAM / "emb"
GO_OBO = RAW / "go-basic.obo"
GAF = RAW / "goa_human.gaf"
IA = FAM / "IA_goa_human.txt"
INTERPRO_CACHE = FAM / "interpro_by_accession.json"
GOGPT_CACHE = FAM / "gogpt.json"            # {sha1(organism|sequence): formatted GO-GPT block}
RESULTS = REPO / "results" / "bm" / "goprot"

HOLDOUT_CUTOFF = "2026-03-20"     # BioReason-Pro preprint date (BioMirage A.1.2)
SEED = 20261126
LEN_MIN, LEN_MAX = 120, 1024

# Readout terms of the within-family properties (BioMirage B.3.2).
PROPERTY_CATS = ["pseudoenzyme", "organelle_targeted", "dna_binding"]
PAIR_CATS = PROPERTY_CATS + ["go_not"]
PROPERTY_LABEL = {"pseudoenzyme": "enzyme activity", "organelle_targeted": "organelle targeting",
                  "dna_binding": "DNA binding", "go_not": "GO vs NOT"}


def use_bio_mirage():
    """Point BioMirage's config at our downloads and put its package (and BioReason-Pro) on sys.path."""
    os.environ.setdefault("INPUT_USE_DATA_DIR", str(RAW))
    os.environ.setdefault("INPUT_USE_GO_OBO", str(GO_OBO))
    os.environ.setdefault("INPUT_USE_GO_IA", str(IA))
    os.environ.setdefault("INPUT_USE_BRP_REPO", str(BRP_REPO))
    for p in (str(BIO_MIRAGE),):
        if p not in sys.path:
            sys.path.insert(0, p)


def seq_key(sequence: str, organism: str = "") -> str:
    """Cache key of a GO-GPT call (GO-GPT reads sequence + organism)."""
    return hashlib.sha1(f"{organism}|{sequence}".encode()).hexdigest()


def emb_key(sequence: str) -> str:
    return hashlib.sha1(sequence.encode()).hexdigest()
