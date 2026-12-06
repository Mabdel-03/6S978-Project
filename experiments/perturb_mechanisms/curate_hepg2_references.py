"""Write a blinded, literature-based reference sheet for the HepG2 pilot."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

SCREEN = "https://pubmed.ncbi.nlm.nih.gov/40259084/"
GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667"
REFERENCES = {
    "cytosolic ribosome": (
        ["https://www.nature.com/articles/nature14427"],
        "Human 80S ribosome structural work resolves the cytosolic translation machine and its ribosomal proteins. "
        "This supports the target's role in protein synthesis, but does not identify a causal route to the measured genes.",
    ),
    "proteasome": (
        ["https://pubmed.ncbi.nlm.nih.gov/27428775/"],
        "Human 26S proteasome structural work establishes the catalytic core and regulatory particle containing "
        "the proteasome subunits. Loss plausibly impairs ubiquitin-dependent protein turnover; this is not a direct "
        "test of the specific HepG2 expression response.",
    ),
    "Mediator complex": (
        ["https://pubmed.ncbi.nlm.nih.gov/33902108/"],
        "The human Mediator-RNA polymerase II pre-initiation-complex study supports Mediator's role in transcription "
        "complex assembly. That makes altered transcription plausible, but does not show which HepG2 genes respond "
        "through this target.",
    ),
    "mitochondrial ribosome": (
        ["https://www.nature.com/articles/s41594-024-01356-w"],
        "Human mitochondrial-ribosome assembly work establishes the mitoribosomal apparatus for translating "
        "mitochondrially encoded proteins. A route through mitochondrial protein production and bioenergetics is "
        "plausible, not demonstrated for this direction list.",
    ),
    "TRiC/CCT chaperonin": (
        ["https://pmc.ncbi.nlm.nih.gov/articles/PMC11209756/"],
        "TRiC/CCT assembly experiments place CCT5 in an early assembly intermediate and test consequences of "
        "subunit perturbation for complex assembly and client folding. This supports a proteostasis route, not the "
        "cause of the exact HepG2 changes.",
    ),
    "RNA exosome": (
        ["https://pmc.ncbi.nlm.nih.gov/articles/PMC8584190/"],
        "Biochemical reconstitution of the human nuclear RNA exosome places EXOSC5 in the core barrel associated "
        "with RNA processing and degradation. Altered RNA turnover is plausible, but the study does not trace this "
        "target's HepG2 direction labels.",
    ),
    "Integrator complex": (
        ["https://www.nature.com/articles/s41586-024-07269-4"],
        "Structural and functional work identifies INTS4, INTS9, and INTS11 as the Integrator cleavage module, with "
        "RNA endonuclease activity and a role in RNA polymerase II termination. This supports an RNA-processing "
        "route, not the specific HepG2 response.",
    ),
    "TFIID (TAF subunits)": (
        ["https://pmc.ncbi.nlm.nih.gov/articles/PMC4856295/"],
        "Structural and biochemical work on promoter-bound human TFIID identifies TAF1 in promoter recognition and "
        "pre-initiation. A transcriptional route is plausible, but the source does not identify the cause of this "
        "target's measured gene directions.",
    ),
    "translation initiation (eIF2/eIF2B/eIF3)": (
        [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC9132573/",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC1222906/",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC5003174/",
        ],
        "Experimental studies show that eIF2B2 perturbation can reduce protein translation and activate the stress "
        "response, eIF2 beta (EIF2S2) contributes to initiation-factor function, and eIF3D has a cap-binding role in "
        "specialized translation initiation. These are target/class-level findings, not a validated explanation "
        "of this HepG2 direction list.",
    ),
    "DNA replication (MCM/GINS/Pol delta/alpha/epsilon)": (
        [
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC3341058/",
            "https://www.nature.com/articles/ng.2670",
        ],
        "Human CMG biochemical work establishes the MCM-GINS helicase in DNA synthesis, while POLD1 encodes the "
        "catalytic subunit of replicative DNA polymerase delta. Replication stress is plausible after loss of these "
        "functions, but the cited studies do not explain this exact HepG2 expression response.",
    ),
}


def write(run_dir: Path) -> None:
    manifest = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    output = run_dir / "references.csv"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing reference sheet: {output}")
    rows = []
    limits = (
        "The prompt contains only the curated held-out direction labels for this target, not a ranked full "
        "transcriptome signature. No independent experiment was located that causally traces these exact HepG2 "
        "genes to this target perturbation. The functional source is from a different assay and/or context; broad "
        "stress, viability, cell-cycle, and indirect transcription effects remain alternatives. Treat the exact "
        "process-to-signature link as unresolved."
    )
    for i, target in enumerate(manifest["selected_targets"], 1):
        process = target["class"]
        urls, evidence = REFERENCES[process]
        rows.append({
            "case_id": f"case-{i:03d}",
            "perturbation": target["target"],
            "process": process,
            "source_url": "; ".join([SCREEN, GEO, *urls]),
            "experimental_evidence": (
                f"The PerturbQA HepG2 held-out direction split reports this target's measured gene directions "
                f"from the Nadig et al. CRISPRi screen. {evidence}"
            ),
            "alternatives_or_limits": limits,
        })
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "case_id", "perturbation", "process", "source_url", "experimental_evidence", "alternatives_or_limits"
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} independent reference rows to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    write(args.run_dir)


if __name__ == "__main__":
    main()
