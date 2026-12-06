"""Write the fixed reference sheet for the Adamson UPR mechanism pilot."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC5315571/#F3"
GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE90546"
BRANCH_SOURCES = {
    "ATF6": "https://pubmed.ncbi.nlm.nih.gov/10564271/",
    "IRE1α": "https://pubmed.ncbi.nlm.nih.gov/11779464/",
    "PERK": "https://pubmed.ncbi.nlm.nih.gov/10882126/",
}
CLASSES = [
    "ATF6 only",
    "IRE1α only",
    "PERK only",
    "ATF6 + IRE1α",
    "ATF6 + PERK",
    "PERK + IRE1α",
    "ATF6 + PERK + IRE1α",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "case_id", "perturbation", "process", "source_url",
            "experimental_evidence", "alternatives_or_limits",
        ])
        writer.writeheader()
        for index, process in enumerate(CLASSES, 1):
            branch_sources = [url for branch, url in BRANCH_SOURCES.items() if branch in process]
            writer.writerow({
                "case_id": f"case-{index:03d}",
                "perturbation": process,
                "process": process,
                "source_url": " ; ".join([PAPER, GEO, *branch_sources]),
                "experimental_evidence": (
                    "Adamson et al. used single and combinatorial CRISPRi depletion of ATF6, "
                    "ERN1/IRE1α, and EIF2AK3/PERK in K562 cells. Figure 3 describes distinct "
                    "and overlapping transcriptional programs across these UPR branches. The "
                    "paper and GEO record establish the perturbation design and broad pathway "
                    "context; they do not by themselves validate every proposed link to the "
                    "genes displayed in this prompt."
                ),
                "alternatives_or_limits": (
                    "In this processed subset, branch-depleted cells were exposed to thapsigargin "
                    "and non-targeting controls were treated with DMSO, so the contrast bundles "
                    "sensor depletion with treatment. The prompt signature is a descriptive "
                    "pseudobulk mean-expression ranking, without biological replicate IDs or "
                    "significance testing. Treat exact gene-to-mechanism links cautiously."
                ),
            })
    print(f"Wrote {len(CLASSES)} fixed references to {args.out}")


if __name__ == "__main__":
    main()
