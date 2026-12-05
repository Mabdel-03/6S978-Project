"""Write results/bm/goprot/sources.json: every model / dataset id + revision and data snapshot this family used."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.goprot import common as G  # noqa: E402


def _hdr(path, key):
    try:
        for l in open(path):
            if l.lower().startswith(key.lower()):
                return l.split(":", 1)[1].strip()
    except FileNotFoundError:
        return None


def main():
    hub = G.ROOT / "hf_cache" / "hub"

    def snap(repo):
        d = hub / ("models--" + repo.replace("/", "--")) / "snapshots"
        return sorted(p.name for p in d.iterdir()) if d.exists() else []
    gaf_date = None
    for l in open(G.GAF):
        if l.startswith("!date-generated"):
            gaf_date = l.split(":", 1)[1].strip()
            break
    obo_ver = None
    for l in open(G.GO_OBO):
        if l.startswith("data-version"):
            obo_ver = l.split(":", 1)[1].strip()
            break
    meta = lambda f: json.load(open(G.FAM / f)) if (G.FAM / f).exists() else None
    out = {
        "models": {
            "bioreason-pro-rl": {"hf": "wanglab/bioreason-pro-rl", "revision": snap("wanglab/bioreason-pro-rl")},
            "bioreason-pro-sft": {"hf": "wanglab/bioreason-pro-sft", "revision": snap("wanglab/bioreason-pro-sft")},
            "esm3": {"hf": "EvolutionaryScale/esm3-sm-open-v1 (redirects to biohub/esm3-sm-open-v1)",
                     "revision": snap("EvolutionaryScale/esm3-sm-open-v1"), "layer": 37},
            "gogpt": {"hf": "wanglab/gogpt", "revision": snap("wanglab/gogpt"),
                      "encoder": {"hf": "facebook/esm2_t36_3B_UR50D (redirects to biohub/)",
                                  "revision": snap("facebook/esm2_t36_3B_UR50D")}},
            "fesser_protein_lora": {"hf": "mims-harvard/bio-posttrain-qwen3-4b-protein-sft-lora",
                                    "revision": "daebaaedc921e88e2c1bd621c3c0c55df990f67c",
                                    "status": "not run: release has the text LoRA only; the trained protein "
                                              "projection (always trainable in train_protein_llm.py) is not released"},
        },
        "code": {"bio-mirage": "third_party/bio-mirage (input_use)", "BioReason-Pro": "third_party/bio-posttrain/BioReason-Pro"},
        "data": {
            "goa_human_gaf": {"url": "https://ftp.ebi.ac.uk/pub/databases/GO/goa/HUMAN/goa_human.gaf.gz",
                              "date_generated": gaf_date, "paper": "2026-07-28"},
            "go_basic_obo": {"url": "http://purl.obolibrary.org/obo/go/go-basic.obo", "data_version": obo_ver},
            "uniprot": {"release": _hdr(G.RAW / "uniprot_human_headers.txt", "x-uniprot-release"),
                        "release_date": _hdr(G.RAW / "uniprot_human_headers.txt", "x-uniprot-release-date"),
                        "query": "organism_id:9606 AND reviewed:true (stream TSV)"},
            "interpro": {"release_notes_head": open(G.RAW / "interpro_release_notes.txt").read().splitlines()[2:3],
                         "api": "https://www.ebi.ac.uk/interpro/api/entry/InterPro/protein/uniprot/<acc>/",
                         "files": ["entry.list", "ParentChildTreeFile.txt", "interpro2go"]},
            "merops": "https://ftp.ebi.ac.uk/pub/databases/merops/current_release/database_files/MID_2_UniProt.txt",
            "holdout": {"cutoff": G.HOLDOUT_CUTOFF, **(meta("holdout_meta.json") or {})},
            "proteome": meta("proteome_meta.json"),
            "pairs": meta("pairs/cap_meta.json"),
        },
    }
    G.RESULTS.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(G.RESULTS / "sources.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()
