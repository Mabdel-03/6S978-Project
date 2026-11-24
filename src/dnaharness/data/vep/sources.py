"""Pinned sources of the variant-effect (VEP) family -> one tidy row per variant.

  indel  BioReason's ClinVar non-SNV set (wanglab/variant_effect_non_snv @ pinned revision): 4,096-bp
         equal-length ref / mutated windows, first difference at index ~2048. The question text is parsed
         for chromosome / position / gene only; it is NEVER shown to agents (the adapter writes its own
         fixed templates -- BioReason's coding-VEP templates leaked the label).
  brca1  Findlay 2018 BRCA1 saturation genome editing (SNVs, hg19) + GRCh37 chr17; source windows are
         built locally (+-2,048 bp, variant at index 2048), exactly like the Evo2 BRCA1 notebook.

Every row carries `ref_full` / `var_full` (source sequences); conditions.window() cuts the 2,048-bp
window centred on the first differing base, identical to the KEGG pipeline. Variant geometry is recovered
by shift alignment (the indel windows are equal-length, so the 3' flank is shifted, not padded).

    python -m dnaharness.data.vep.sources --fetch      # download + sha256-check every pinned file
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import re
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

from dnaharness import config

SOURCES_YAML = config.CONFIG_DIR / "vep_sources.yaml"
HALF = 2048                      # BRCA1 source windows: [pos-2048, pos+2048), variant at index 2048
ALIGN_W = 40                     # bases that must re-synchronise after an indel
MAX_SHIFT = 200


def sources() -> dict:
    return yaml.safe_load(SOURCES_YAML.read_text())


def ref_dir() -> Path:
    return config.path("root") / "reference" / "vep"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(verify_only: bool = False) -> dict:
    out = {}
    for src, spec in sources().items():
        for key, f in spec["files"].items():
            p = ref_dir() / f["path"]
            if not p.exists():
                if verify_only:
                    raise FileNotFoundError(p)
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(p.suffix + ".part")
                urllib.request.urlretrieve(f["url"], tmp)
                tmp.rename(p)
            got = _sha256(p)
            if got != f["sha256"]:
                raise RuntimeError(f"{p}: sha256 {got} != pinned {f['sha256']}")
            out[f"{src}.{key}"] = str(p)
    return out


def _path(src: str, key: str) -> Path:
    p = ref_dir() / sources()[src]["files"][key]["path"]
    if not p.exists():
        fetch()
    return p


# --------------------------------------------------------------------------------------- geometry

def geometry(ref: str, var: str) -> dict:
    """Recover the edit between two windows: kind (snv | mnv | ins | del | delins), signed length change,
    lengths of the deleted / inserted segments, frameshift flag, and the first differing index."""
    n = min(len(ref), len(var))
    s = 0
    while s < n and ref[s] == var[s]:
        s += 1
    if s == n and len(ref) == len(var):
        return {"kind": "none", "dlen": 0, "del_len": 0, "ins_len": 0, "frameshift": False, "start": s}

    def sync(a: int, b: int) -> bool:
        x, y = ref[s + a:s + a + ALIGN_W], var[s + b:s + b + ALIGN_W]
        return len(x) == ALIGN_W and x == y

    for k in range(1, MAX_SHIFT):                       # pure deletion / insertion of k bases
        if sync(k, 0):
            return {"kind": "del", "dlen": -k, "del_len": k, "ins_len": 0, "frameshift": k % 3 != 0, "start": s}
        if sync(0, k):
            return {"kind": "ins", "dlen": k, "del_len": 0, "ins_len": k, "frameshift": k % 3 != 0, "start": s}
    for tot in range(2, 2 * MAX_SHIFT):                 # smallest (deleted a, inserted b) that re-synchronises
        for a in range(max(1, tot - MAX_SHIFT + 1), min(tot, MAX_SHIFT)):
            b = tot - a
            if sync(a, b):
                kind = ("snv" if a == 1 else "mnv") if a == b else "delins"
                d = b - a
                return {"kind": kind, "dlen": d, "del_len": a, "ins_len": b, "frameshift": d % 3 != 0, "start": s}
    return {"kind": "unresolved", "dlen": 0, "del_len": -1, "ins_len": -1, "frameshift": False, "start": s}


def geom_class(g: dict) -> str:
    """Coarse geometry class used for the geometry text level, swap_geom donors and stratified AUROC."""
    k = g["kind"]
    if k in ("snv", "mnv", "none", "unresolved"):
        return k
    return f"{'fs' if g['frameshift'] else 'inframe'}_{k}"


def geom_text(g: dict) -> str:
    k, a, b = g["kind"], g["del_len"], g["ins_len"]
    fs = "causing a frameshift" if g["frameshift"] else "keeping the reading frame"
    if k == "del":
        return f"a {a}-bp deletion {fs}"
    if k == "ins":
        return f"a {b}-bp insertion {fs}"
    if k == "delins":
        return f"a deletion of {a} bp replaced by {b} bp, {fs}"
    if k == "mnv":
        return f"a {a}-bp substitution"
    return "a single-base substitution"


# ------------------------------------------------------------------------------------------ indels

_CHR = re.compile(r"[Cc]hromosome[ :]*([0-9]{1,2}|X|Y|MT|M)\b")
_POS = re.compile(r"(?:position|location)[ :]*(\d+)")
_GENE_STRICT = re.compile(r"(?<![A-Za-z0-9\-])([A-Z][A-Za-z0-9\-\.]*)(?:, ?[A-Z][A-Za-z0-9\-\.]*)* \(")
_GENE_LOOSE = re.compile(r"\b(?:[Gg]ene|in|within|impacting|affecting|of|on|at) ([A-Z][A-Z0-9][A-Za-z0-9\-\.]*)\b")


def parse_question(q: str) -> dict:
    m_chr, m_pos = _CHR.search(q), _POS.search(q)
    m_gene = _GENE_STRICT.search(q) or _GENE_LOOSE.search(q)
    return {"chrom": m_chr.group(1) if m_chr else None, "pos": int(m_pos.group(1)) if m_pos else None,
            "gene": m_gene.group(1) if m_gene else None}


def load_indel() -> pd.DataFrame:
    rows = []
    for split in ("train", "test"):
        d = pd.read_parquet(_path("indel", split))
        for i, r in enumerate(d.itertuples(index=False)):
            meta = parse_question(r.question)
            g = geometry(r.reference_sequence, r.mutated_sequence)
            rows.append({
                "row_id": f"vep_indel_{split}_{i}", "source": "indel", "src_split": split, "src_index": i,
                "question_src": r.question, **meta,
                "label": str(r.cleaned_pathogenicity).strip().lower(),
                "ref_full": r.reference_sequence, "var_full": r.mutated_sequence,
                **{f"g_{k}": v for k, v in g.items()}, "geom_class": geom_class(g), "geom_text": geom_text(g)})
    df = pd.DataFrame(rows)
    assert set(df.label) <= {"benign", "pathogenic"}, df.label.unique()
    return df


# ------------------------------------------------------------------------------------------- BRCA1

def _chr17() -> str:
    with gzip.open(_path("brca1", "fasta"), "rt") as fh:
        lines = [l.strip() for l in fh if not l.startswith(">")]
    return "".join(lines).upper()


def load_brca1() -> pd.DataFrame:
    t = pd.read_excel(_path("brca1", "table"), header=2).rename(columns={
        "position (hg19)": "pos_hg19", "function.score.mean": "func_score", "func.class": "func_cls"})
    seq = _chr17()
    rows = []
    for i, r in enumerate(t.itertuples(index=False)):
        pos, ref, alt = int(r.pos_hg19), str(r.reference), str(r.alt)
        p = pos - 1
        if seq[p] != ref:
            raise AssertionError(f"BRCA1 row {i}: FASTA has {seq[p]} at {pos}, table says {ref}")
        ref_full = seq[p - HALF:p + HALF]
        var_full = ref_full[:HALF] + alt + ref_full[HALF + 1:]
        cls = str(r.func_cls)
        cons = str(r.consequence)
        rows.append({
            "row_id": f"vep_brca1_{i}", "source": "brca1", "src_split": "all", "src_index": i,
            "question_src": None, "chrom": "17", "pos": pos, "gene": "BRCA1",
            "ref_allele": ref, "alt_allele": alt, "consequence": cons, "func_class": cls,
            "function_score": float(r.func_score), "experiment": str(r.experiment),
            "label": "pathogenic" if cls == "LOF" else "benign",            # LOF vs FUNC+INT (Evo2 protocol)
            "ref_full": ref_full, "var_full": var_full,
            "g_kind": "snv", "g_dlen": 0, "g_del_len": 1, "g_ins_len": 1, "g_frameshift": False, "g_start": HALF,
            "geom_class": "snv_" + re.sub(r"[^a-z0-9]+", "_", cons.lower()).strip("_"),
            "geom_text": f"a single-base substitution ({cons.lower()})"})
    df = pd.DataFrame(rows)
    assert len(df) == 3893 and df.func_class.isin(["FUNC", "INT", "LOF"]).all()
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args(argv)
    if a.fetch:
        for k, v in fetch().items():
            print(f"{k:14s} ok  {v}")


if __name__ == "__main__":
    main()
