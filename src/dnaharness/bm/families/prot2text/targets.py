"""Functional-class probe targets for bm-prot2text, parsed from a protein function description.

The same rules are applied to the UniProt reference function text (gold) and to Prot2Text-V2's generated
description (the model's "prediction"), so a description identical to the reference scores 1.0 on every
target. Targets are therefore "what the reference description asserts", the quantity the generation task
asks for. Rules are case-insensitive keyword patterns; their noise affects gold and prediction alike.

  BINARY      ~16 binary classes (prevalence >= ~4% in the test split)
  CATEGORY    one 12-way primary functional category (first matching rule in PRIORITY, else "other")
"""
from __future__ import annotations

import re
from typing import Dict, List

import numpy as np

# Binary classes: pattern over the description. Order is only for display.
BINARY: Dict[str, str] = {
    "kinase": r"\bkinase|(?<!de)phosphorylat",
    "transport": r"transport|channel|permease|antiport|symport|uptake|efflux|exchanger|\bpump",
    "transcription_reg": (r"transcription(al)?\s+(factor|regulat|activat|repress|co-?activ|co-?repress)"
                          r"|regulat\w*\s+(the\s+)?transcription|(activat|repress)\w*\s+(the\s+)?transcription"),
    "ribosome_translation": r"ribosom|\btranslation\b|\b(30|40|50|60|70|80)s\b|trna",
    "membrane": r"membrane",
    "catalysis": r"cataly[sz]",
    "oxidoreductase": (r"oxidoreductase|dehydrogenase|reductase|oxidase|oxygenase|peroxidase|\bnadp?h?\b|\bfad\b"
                       r"|redox"),
    "nucleotide_ntpase": r"\b[ag]tpase|[ag]tp[- ]dependent|[ag]tp[- ]binding|hydrolysis of [ag]tp|\b[ag]tp hydrolysis",
    "metal": (r"zinc|\biron|copper|magnesium|manganese|calcium|\bmetal|heme|\bfe-s\b|iron-sulfur|\bcobalt"
              r"|nickel|\bmolybd"),
    "receptor_signaling": r"receptor|signal(ing|ling)?\s+(transduction|pathway|cascade)|g[- ]protein",
    "cell_cycle_division": (r"cell cycle|cell division|mitosis|mitotic|meiosis|meiotic|chromosome segregation"
                            r"|cytokinesis"),
    "biosynthesis": r"biosynthe",
    "dna_repair_replication": r"dna repair|repair of|replication|recombination",
    "cytoskeleton_motor": r"\bactin|microtubule|tubulin|cytoskelet|myosin|kinesin|dynein|flagell|cili",
    "toxin_virulence_defense": r"toxin|virulen|pathogen|antimicrobial|antibacterial|antifungal|defense|immun",
    "development": r"develop|differentiat|morphogen|embryo",
}

# 12-way primary category: first rule that matches (most specific first); "other" if none.
PRIORITY: List[tuple] = [
    ("ribosome_translation", BINARY["ribosome_translation"]),
    ("transcription_reg", BINARY["transcription_reg"]),
    ("kinase", BINARY["kinase"]),
    ("phosphatase", r"phosphatase|dephosphorylat"),
    ("protease", r"protease|peptidase|proteinase|proteoly"),
    ("transport", BINARY["transport"]),
    ("receptor_signaling", BINARY["receptor_signaling"]),
    ("oxidoreductase", BINARY["oxidoreductase"]),
    ("other_enzyme", r"cataly[sz]|hydroly|\b\w+(synthase|transferase|ligase|isomerase|lyase|esterase|lipase)\b"
                     r"|\benzyme"),
    ("nucleic_acid_binding", r"dna[- ]binding|rna[- ]binding|binds?\s+(to\s+)?(the\s+)?(\w+\s+){0,2}"
                             r"(m|t|r|sn|sno|pre-m|ds|ss)?[dr]na\b"),
    ("cytoskeleton_motor", BINARY["cytoskeleton_motor"]),
]
CATEGORIES = [k for k, _ in PRIORITY] + ["other"]

_BIN = {k: re.compile(p, re.I) for k, p in BINARY.items()}
_PRI = [(k, re.compile(p, re.I)) for k, p in PRIORITY]

# Names that carry little functional information (for the uninformative-name subset).
UNINFORMATIVE_NAME = re.compile(
    r"^(putative\s+|probable\s+)?(uncharacteri[sz]ed|unknown)|\bUPF\d|\bDUF\d|^protein\s+[A-Za-z0-9\-\.]+$"
    r"|^(putative\s+|probable\s+)?protein\s+[A-Za-z0-9\-\.]+(\s+homolog)?$|^unknown$", re.I)


def clean(text) -> str:
    return "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)


def binary_labels(text) -> Dict[str, int]:
    t = clean(text)
    return {k: int(bool(rx.search(t))) for k, rx in _BIN.items()}


def category(text) -> str:
    t = clean(text)
    for k, rx in _PRI:
        if rx.search(t):
            return k
    return "other"


def all_targets(text) -> Dict[str, object]:
    d: Dict[str, object] = dict(binary_labels(text))
    d["category"] = category(text)
    return d


def uninformative_name(name) -> bool:
    n = clean(name).strip()
    return (not n) or n.lower() == "unknown" or bool(UNINFORMATIVE_NAME.search(n))
