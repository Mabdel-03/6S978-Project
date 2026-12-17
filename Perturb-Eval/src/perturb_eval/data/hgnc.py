"""Versioned gene-identifier mapping (spec §6.1 step 3; T-L02, T-D11).

Resolution order for a symbol: approved symbol → unique previous symbol → unique alias. A previous symbol or
alias that points to more than one approved gene is *ambiguous* and never resolved silently. Ensembl IDs are
matched after stripping a version suffix only through ``strip_ensembl_version`` (explicit rule, recorded).
Readthrough loci (HGNC locus_type "readthrough") are linked to their constituent genes for lineage (C3).
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

ENSG_RE = re.compile(r"^(ENSG\d{11})(\.\d+)?$")


def strip_ensembl_version(x: str) -> str | None:
    m = ENSG_RE.match(x or "")
    return m.group(1) if m else None


def readthrough_ids(field: object, approved: dict[str, str]) -> list[str]:
    """HGNC IDs of a construct's readthrough constituents, sorted.

    ``data.build`` stores ``readthrough_constituents`` as approved SYMBOLS joined by "|" (e.g. "RPS10|NUDT3"), while
    every exclusion (panel ``exclude``, P04 ``target`` mask) compares HGNC IDs. Comparing the raw symbols matched
    nothing, so constituents were never masked (audit B1, DR-055). ``approved`` is ``HGNC.approved`` (symbol -> ID);
    an unknown symbol is an error, never silently dropped."""
    syms = [c for c in (field.split("|") if isinstance(field, str) else []) if c]
    missing = [s for s in syms if s not in approved]
    if missing:
        raise ValueError(f"readthrough constituents not approved HGNC symbols: {missing}")
    return sorted({approved[s] for s in syms})


@dataclass
class Resolution:
    query: str
    hgnc_id: str | None
    symbol: str | None
    how: str  # approved | previous | alias | ensembl | ambiguous | unmapped
    candidates: list[str] = field(default_factory=list)


class HGNC:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.by_id: dict[str, dict[str, str]] = {}
        self.approved: dict[str, str] = {}
        self.prev: dict[str, set[str]] = {}
        self.alias: dict[str, set[str]] = {}
        self.ensembl: dict[str, str] = {}
        with open(self.path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r.get("status") != "Approved":
                    continue
                hid = r["hgnc_id"]
                self.by_id[hid] = r
                self.approved[r["symbol"]] = hid
                for s in filter(None, (r.get("prev_symbol") or "").split("|")):
                    self.prev.setdefault(s, set()).add(hid)
                for s in filter(None, (r.get("alias_symbol") or "").split("|")):
                    self.alias.setdefault(s, set()).add(hid)
                e = (r.get("ensembl_gene_id") or "").strip()
                if e:
                    self.ensembl[e] = hid

    def symbol(self, hid: str) -> str:
        return self.by_id[hid]["symbol"]

    def resolve(self, q: str) -> Resolution:
        q = (q or "").strip()
        if q in self.approved:
            hid = self.approved[q]
            return Resolution(q, hid, q, "approved")
        e = strip_ensembl_version(q)
        if e:
            hid = self.ensembl.get(e)
            return Resolution(q, hid, self.symbol(hid) if hid else None, "ensembl" if hid else "unmapped")
        for how, table in (("previous", self.prev), ("alias", self.alias)):
            c = table.get(q)
            if c:
                if len(c) == 1:
                    hid = next(iter(c))
                    return Resolution(q, hid, self.symbol(hid), how)
                return Resolution(q, None, None, "ambiguous", sorted(c))
        return Resolution(q, None, None, "unmapped")

    def resolve_pair(self, symbol: str | None, ensembl: str | None) -> Resolution:
        """Author feature rows carry both; Ensembl wins when present, symbol must then agree or is recorded."""
        if ensembl:
            r = self.resolve(ensembl)
            if r.hgnc_id:
                return r
        return self.resolve(symbol or "")

    def locus_type(self, hid: str) -> str:
        return self.by_id[hid].get("locus_type", "")

    def readthrough_constituents(self, hid: str) -> list[str]:
        """Constituent approved symbols of a readthrough locus, e.g. "A-B" -> [A, B] when both are approved."""
        r = self.by_id[hid]
        if "readthrough" not in (r.get("locus_type") or ""):
            return []
        parts = r["symbol"].split("-")
        out = [p for p in parts if p in self.approved]
        return out if len(out) >= 2 else []

    def groups(self, hid: str) -> list[str]:
        return [g for g in (self.by_id[hid].get("gene_group_id") or "").split("|") if g]
