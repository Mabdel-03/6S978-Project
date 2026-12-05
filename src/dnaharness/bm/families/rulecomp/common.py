"""Paths, caps, seeds and the property registry for bm-rulecomp (family B).

Everything large lives under R = configs/paths.yaml `root`:

  R/bm/rulecomp/raw/        UniProt streams (pool TSV, per-property accession lists)
  R/bm/rulecomp/            pool.jsonl, properties.parquet, rules.jsonl, items.jsonl, emb/*.npz
  R/datasets/bm-rulecomp/   Harbor tasks (pairwise.PairwiseWriter is NOT used here: family B is a
                            single-protein binary task, so it writes through bm.harbor.TaskWriter)
  R/bm_runs/rulecomp/       native-arm answers.jsonl per model / condition

### The shared pool, and why it is conditioned the way it is

    reviewed:true AND cc_scl_term_exp:* AND length:[50 TO 1024] AND database:interpro   ->  64,112

Requiring an *experimentally evidenced* subcellular location does three jobs at once: absence of a
further annotation is far better evidence of absence than in the full reviewed set; every protein
gets at least one free Tier-1 property bit; and every protein has an InterPro grouping key, without
which no held-out-family split is possible.

### Three values, not two

A property is `True`, `False` or `UNKNOWN`, and the asymmetry is deliberate.

  Tier 1 feature   positive = `ft_x_exp:*`   (experimental evidence)
                   negative = `NOT ft_x:*`   (absent at EVERY evidence level, including the
                                              sequence-based predictors -- if even SignalP declines
                                              to call it, absence is well supported)
                   UNKNOWN  = `ft_x:* AND NOT ft_x_exp:*`  (predicted but unconfirmed) -> excluded

That exclusion is what keeps the headline independent of sequence predictors. Evidence code
`ECO:0000255` means "match to sequence model evidence", so treating those annotations as ground
truth would turn the extraction half of this family into "recover SignalP's output from an ESM
embedding" -- structurally the same flaw as GO-GPT in the goprot family, where the "text" input was
itself a sequence model. Tier 2 drops the distinction to buy training volume; the composition claim
survives there because what is held out is the *rule*, not the property.

### Measured 2026-11-27 against the live endpoint, in the pool

| field          | Tier 1 (`_exp`) | Tier 2 (all) | UNKNOWN band | known |
|----------------|-----------------|--------------|--------------|-------|
| `ft_mod_res`   |           5,641 |       18,935 |       13,294 | 50,818 |
| `ft_binding`   |           3,418 |       17,631 |       14,213 | 49,899 |
| `ft_disulfid`  |           3,113 |       12,438 |        9,325 | 54,787 |
| `ft_signal`    |           2,544 |       12,921 |       10,377 | 53,735 |
| `ft_carbohyd`  |           2,004 |       10,532 |        8,528 | 55,584 |
| `ft_act_site`  |             976 |        9,673 |        8,697 | 55,415 |
| `ft_transmem`  |             599 |       13,891 |       13,292 | 50,820 |

Locations, all Tier 1 by construction: cytoplasm 16,873 / membrane 19,358 / nucleus 12,824 /
secreted 10,706 / mitochondrion 4,593 / ER 2,994 / Golgi 1,735.

**The subcellular-location vocabulary IS ancestor-propagated in the search index** -- every one of
the 1,255 pool proteins annotated Cytosol (SL-0091) also matches Cytoplasm (SL-0086), with zero
exceptions. This is the opposite of `go_exp:`, which is NOT propagated (`go_exp:0005829` returns 96
against `go:0005829`'s 128,264), so a GO-based property must be sized by propagating over the GAF
with goprot's own loader. Getting this backwards in either direction silently changes every count.

### Why Tier 1 rules are location x feature

The location bit is known for all 64,112 pool proteins; a feature bit for 976-5,641 of them. A
`feature x feature` rule needs both known at once, and those intersections are small and badly
correlated -- `secreted AND disulfide` = 2,454 but `nucleus AND disulfide` = 130. So `tier1_rules()`
emits only pairs with exactly one location and one feature, and the k=2 -> k=3 generalization axis
runs on Tier 2.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REPO = Path(__file__).resolve().parents[5]
ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
FAM = ROOT / "bm" / "rulecomp"
RAW = FAM / "raw"
POOL = FAM / "pool.jsonl"
PROPS_PARQUET = FAM / "properties.parquet"
RULES_JSONL = FAM / "rules.jsonl"
ITEMS_JSONL = FAM / "items.jsonl"
SIZING = FAM / "sizing.json"
EMB = FAM / "emb"
MANIFEST = FAM / "manifest.parquet"
RESULTS = REPO / "results" / "bm" / "rulecomp"
# BioReason-Pro's released post-training proteins (wanglab/bioreason-pro-{sft,rl}-reasoning-data, 125,609
# accessions; built by goprot/oodfam.py). Excluded from every EVALUATION split: 61% of the first eval set was
# in it, and a model post-trained on a protein's GO terms -- cellular component included -- can recall its
# location from the sequence instead of reading it. Training splits may overlap it; that is harmless there.
BRP_POSTTRAIN = ROOT / "bm" / "goprot-oodfam" / "train_accessions.txt"

SEED = 20261127
LEN_MIN, LEN_MAX = 50, 1024
POOL_QUERY = (f"reviewed:true AND cc_scl_term_exp:* AND length:[{LEN_MIN} TO {LEN_MAX}] "
              "AND database:interpro")
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"
UNIPROT_STREAM = "https://rest.uniprot.org/uniprotkb/stream"
# A generic client name: UniProt asks automated clients to identify themselves, not to identify a person.
USER_AGENT = "dnaharness/1.0 (research)"

POOL_FIELDS = ("accession", "sequence", "organism_name", "organism_id", "lineage", "length",
               "xref_interpro", "annotation_score", "lit_pubmed_id", "cc_subcellular_location")

# Build parameters, pre-registered here rather than in configs/bm_gate.yaml, which holds only
# GO/NO-GO thresholds (see docs/BM_GATE.md "Build parameters are not gate checks").
DETERMINATION_MAX = 0.95     # single-property balanced accuracy; the 2-term and/or FLOOR is 5/6
CORRELATION_MAX = 0.80       # |phi| between two properties of one rule
BLOCKS_PER_PROTEIN = 2       # `b` in rules.assign: b accept + b reject items per protein
MAX_PER_INTERPRO = 40        # diversity cap, so one large family cannot dominate the corpus


@dataclass(frozen=True)
class Property:
    """One property bit, with the exact queries that define its three values.

    `negative` and `unknown` are query fragments ANDed onto the pool query. `unknown` empty means the
    property has no unconfirmed band -- true of every location, since the pool conditions on having
    an experimental location, and of every Tier-2 feature, which does not distinguish evidence."""
    key: str
    kind: str                       # "location" | "feature"
    tier: int                       # 1 = experimental evidence only, 2 = all evidence
    positive: str
    negative: str
    unknown: str
    phrase: Tuple[str, str]         # (positive, negative), as the rule text reads it


def _loc(key: str, sl: str, positive_phrase: str, negative_phrase: str) -> Property:
    return Property(key=key, kind="location", tier=1,
                    positive=f"cc_scl_term_exp:{sl}",
                    negative=f"NOT cc_scl_term_exp:{sl}",
                    unknown="", phrase=(positive_phrase, negative_phrase))


def _feat(key: str, field: str, positive_phrase: str, negative_phrase: str, tier: int = 1) -> Property:
    if tier == 1:
        return Property(key=key, kind="feature", tier=1, positive=f"{field}_exp:*",
                        negative=f"NOT {field}:*", unknown=f"{field}:* AND NOT {field}_exp:*",
                        phrase=(positive_phrase, negative_phrase))
    return Property(key=key, kind="feature", tier=2, positive=f"{field}:*",
                    negative=f"NOT {field}:*", unknown="", phrase=(positive_phrase, negative_phrase))


LOCATIONS: Tuple[Property, ...] = (
    _loc("cytoplasm", "SL-0086", "is found in the cytoplasm", "is not found in the cytoplasm"),
    _loc("membrane", "SL-0162", "is membrane-associated", "is not membrane-associated"),
    _loc("nucleus", "SL-0191", "is found in the nucleus", "is not found in the nucleus"),
    _loc("secreted", "SL-0243", "is secreted", "is not secreted"),
    _loc("mitochondrion", "SL-0173", "is found in the mitochondrion", "is not found in the mitochondrion"),
    _loc("er", "SL-0095", "is found in the endoplasmic reticulum",
         "is not found in the endoplasmic reticulum"),
    _loc("golgi", "SL-0132", "is found in the Golgi apparatus", "is not found in the Golgi apparatus"),
)

FEATURES_T1: Tuple[Property, ...] = (
    _feat("mod_res", "ft_mod_res", "carries a modified residue", "carries no modified residue"),
    _feat("ligand", "ft_binding", "has a ligand binding site", "has no ligand binding site"),
    _feat("disulfide", "ft_disulfid", "contains a disulfide bond", "contains no disulfide bond"),
    _feat("signal", "ft_signal", "has a signal peptide", "has no signal peptide"),
    _feat("glyco", "ft_carbohyd", "is glycosylated", "is not glycosylated"),
    _feat("act_site", "ft_act_site", "has a catalytic active site", "has no catalytic active site"),
)

# Tier 2 adds transmembrane, which Tier 1 cannot support: 599 experimentally evidenced pool proteins
# cannot carry a held-out-family split on top of the double balancing.
FEATURES_T2: Tuple[Property, ...] = tuple(
    _feat(p.key, {"mod_res": "ft_mod_res", "ligand": "ft_binding", "disulfide": "ft_disulfid",
                  "signal": "ft_signal", "glyco": "ft_carbohyd", "act_site": "ft_act_site"}[p.key],
          p.phrase[0], p.phrase[1], tier=2)
    for p in FEATURES_T1) + (
    _feat("transmembrane", "ft_transmem", "has a transmembrane segment", "has no transmembrane segment",
          tier=2),)

# Dropped from Tier 1 entirely as too thin to survive a held-out-family split AND the double
# balancing, with the reviewed-entry counts that decided it (docs/OOD_REASONING_TASKS.md).
DROPPED_T1: Dict[str, int] = {"transmembrane": 599, "gpi_lipid": 780, "transit_peptide": 889,
                              "propeptide": 1775, "cross_link": 1318, "intramembrane": 111,
                              "coiled_coil": 112, "zinc_finger": 75, "dna_binding": 64}


def properties(tier: int = 1) -> Tuple[Property, ...]:
    return LOCATIONS + (FEATURES_T1 if tier == 1 else FEATURES_T2)


def by_key(tier: int = 1) -> Dict[str, Property]:
    return {p.key: p for p in properties(tier)}


def phrasing(tier: int = 1) -> Dict[str, Tuple[str, str]]:
    return {p.key: p.phrase for p in properties(tier)}


def pool_query(extra: str = "") -> str:
    return f"({POOL_QUERY}) AND {extra}" if extra else POOL_QUERY


def tier1_rules(ops: Sequence[str] = ("and", "or", "xor")) -> List:
    """Tier-1 rules: every (location, feature) pair, each operator, every negation pattern.

    Exactly one location and one feature per rule, because the location bit is known for the whole
    pool while a feature bit is known for part of it -- see the module docstring. 7 locations x
    6 features x 4 negation patterns x 3 operators = 504 rules over 126 held-out-able combinations."""
    from dnaharness.bm.families.rulecomp.rules import enumerate_rules
    out = []
    for loc in LOCATIONS:
        for feat in FEATURES_T1:
            out += enumerate_rules([loc.key, feat.key], ops=ops, arity=2)
    return out


# Organism is coarsened because protein identity is recoverable from organism plus sequence length,
# and the protein's name is never given. Matched against UniProt's `lineage`, first hit wins.
ORGANISM_GROUPS: Tuple[Tuple[str, str], ...] = (
    ("Viruses", "a virus"),
    ("Archaea", "an archaeon"),
    ("Bacteria", "a bacterium"),
    ("Fungi", "a fungus"),
    ("Viridiplantae", "a plant"),
    ("Mammalia", "a mammal"),
    ("Vertebrata", "a non-mammalian vertebrate"),
    ("Metazoa", "an invertebrate animal"),
    ("Eukaryota", "a single-celled eukaryote"),
)


def coarse_organism(lineage: str) -> str:
    """A broad group name, never a species. `lineage` is UniProt's comma-separated lineage string.

    Each term carries its rank in parentheses -- `"Viridiplantae (kingdom)"`, not
    `"Viridiplantae"` -- so the rank is stripped before matching. Without that strip every protein
    falls through to the default, which is how this was first written and shipped: 64,112 proteins
    all came out as "an organism" and nothing errored."""
    import re
    terms = {re.sub(r"\s*\([^)]*\)\s*$", "", t.strip()) for t in (lineage or "").split(",")}
    for needle, label in ORGANISM_GROUPS:
        if needle in terms:
            return label
    return "an organism"
