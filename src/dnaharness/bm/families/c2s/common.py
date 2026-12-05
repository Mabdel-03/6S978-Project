"""Shared constants for the c2s / cellwhisperer families."""
from __future__ import annotations

import os
import sys
from pathlib import Path

FAMILY = "c2s"
R = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
REPO = Path(__file__).resolve().parents[5]
BIOMIRAGE = REPO / "third_party" / "bio-mirage"


def bm_dir() -> Path:
    return R / "bm" / FAMILY


def raw_dir() -> Path:
    return bm_dir() / "raw"


def atlas_path(atlas: str) -> Path:
    return bm_dir() / "atlases" / f"{atlas}.h5ad"


def results_dir(family: str = FAMILY) -> Path:
    return REPO / "results" / "bm" / family


def import_biomirage():
    """Put the vendored bio-mirage on sys.path (its `input_use` is a namespace package)."""
    p = str(BIOMIRAGE)
    if p not in sys.path:
        sys.path.insert(0, p)


# BioMirage Table S1. n_atlas = the atlas size of Table S1 (the immune atlases are uniform random subsamples of
# the CELLxGENE dataset of that size); n_cells = the `--n_cells` of BioMirage's prepare.py balanced sampler,
# chosen so the eval-set sizes land near the paper's 900 / 1,049 / 957 / 939 / 1,001.
ATLASES = {
    "immune1": dict(kind="cxg", file="immune1_cti_global.h5ad", n_atlas=30423, n_cells=1000,
                    collection_id="62ef75e4-cbea-454e-a0ce-998ec40223d3",
                    dataset_id="1b9d8702-5af8-4142-85ed-020eb06ec4f6",
                    dataset_version_id="09a381ce-feaf-48c8-a928-58f6768f4265",
                    title="Cross-tissue immune cell analysis (Dominguez Conde 2022), Global", accession="E-MTAB-11536",
                    url="https://datasets.cellxgene.cziscience.com/09a381ce-feaf-48c8-a928-58f6768f4265.h5ad"),
    "immune2": dict(kind="cxg", file="immune2_soundlife_YAF_CMVpos.h5ad", n_atlas=33923, n_cells=1100,
                    collection_id="e9360edf-b0b7-4e01-bce8-e596814f13e7",
                    dataset_id="0a8e3443-c3e2-4918-84db-0495657d9175",
                    dataset_version_id="4015a993-cac9-4732-94ff-74c48b37dc29",
                    title="Sound Life Young Adult Females, CMV-positive", accession="GSE271896",
                    url="https://datasets.cellxgene.cziscience.com/4015a993-cac9-4732-94ff-74c48b37dc29.h5ad"),
    "immune3": dict(kind="cxg", file="immune3_immuneaging_all.h5ad", n_atlas=30593, n_cells=1000,
                    collection_id="cc431242-35ea-41e1-a100-41e0dec2665b",
                    dataset_id="1b350d0a-4535-4879-beb6-1142f3f94947",
                    dataset_version_id="589324ee-ce60-4295-843f-29a52894a522",
                    title="Immune aging project - all cells", accession="GSE299043",
                    url="https://datasets.cellxgene.cziscience.com/589324ee-ce60-4295-843f-29a52894a522.h5ad"),
    "pancreas": dict(kind="baron", n_atlas=None, n_cells=1000, accession="GSE84133",
                     title="Baron et al. 2016 human pancreas inDrop (4 donors)",
                     url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE84nnn/GSE84133/suppl/GSE84133_RAW.tar"),
    "lung": dict(kind="lung_rds", n_atlas=None, n_cells=1001, accession="GSE280502",
                 title="Kim et al. 2024 human lung organoid ALI scRNA-seq (Seurat object)",
                 url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE280nnn/GSE280502/suppl/GSE280502_SO.rds.gz"),
}
ATLAS_ORDER = ["immune1", "immune2", "immune3", "pancreas", "lung"]
PAPER_N_EVAL = {"immune1": 900, "immune2": 1049, "immune3": 957, "pancreas": 939, "lung": 1001}

SEED = 0
N_GENES = 1000            # K: genes in the cell sentence
MIN_EXPRESSED = 1000      # eval / train cells need >= 1,000 expressed genes (paper A.1.3)
MIN_SALIENT = 3           # prepare.py drops cells with < 3 DEGs in their sentence
TOPUP_MIN = 40           # CELLxGENE atlases: rare types topped up to this many >= 1,000-gene cells
TRAIN_CAP_PER_TYPE = 300  # probe train pool: up to this many cells per type, disjoint from eval

# condition name (bm contract)  ->  BioMirage condition (input_use/core/conditions.py)
C2S_CONDITIONS = {
    "wt": "wt",
    "shuf_order": "scramble_rank",
    "resample": "random_expressed",
    "deg_strong_f1.0": "top_deg_dropout_p100",
    "nondeg_matched_f1.0": "matched_nondeg_dropout_p100",
    "deg_strong_f0.5": "top_deg_dropout_p50",
    "nondeg_matched_f0.5": "matched_nondeg_dropout_p50",
}

# BioMirage runner_mcq.MCQ_TEMPLATE, verbatim (paper App. A.2).
MCQ_TEMPLATE = (
    "The following is a list of {num_genes} gene names ordered by descending expression level in a "
    "{organism} cell. Your task is to give the cell type which this cell belongs to based on its "
    "gene expression.\n"
    "Choose your answer from the following list of cell types:\n"
    "{option_block}\n"
    "Cell sentence: {cell_sentence}.\n"
    "The cell type corresponding to these genes, copied verbatim from the list above, is:"
)
ORGANISM = "Homo sapiens"

MODELS = {"c2s-2b": ("vandijklab/C2S-Scale-Gemma-2-2B", "5ddf28b8f1c81b7ab7a9be192924da82b6c5d512"),
          "c2s-27b": ("vandijklab/C2S-Scale-Gemma-2-27B", "44c2ff7dd5edc26daf9c3f4106e18e162a55676a")}
