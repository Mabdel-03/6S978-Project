"""Pinned prior-knowledge neighbourhoods (locked Reactome GMT + HGNC gene groups); outcome-free.

Used for (a) knowledge-proximal panel genes (P03-P05 query panels) and (b) G03 family groups. Reactome gene
symbols are resolved through the same locked HGNC table as everything else; unresolvable or ambiguous symbols
are dropped and counted. Only human (R-HSA) pathways are used; "lowest-level" pathways are those with no human
child in ReactomePathwaysRelation.txt, so neighbourhoods are specific rather than whole-superpathway.
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..data.hgnc import HGNC


class Knowledge:
    def __init__(self, reactome_zip: Path, relation_txt: Path, hgnc: HGNC, family_csv: Path | None = None,
                 hierarchy_csv: Path | None = None, gene_has_family_csv: Path | None = None):
        self.hgnc = hgnc
        self.stats: dict[str, Any] = {}
        children: dict[str, set[str]] = defaultdict(set)
        for line in Path(relation_txt).read_text().splitlines():
            a, b = line.split("\t")[:2]
            if a.startswith("R-HSA-") and b.startswith("R-HSA-"):
                children[a].add(b)
        z = zipfile.ZipFile(reactome_zip)
        lines = z.read(z.namelist()[0]).decode("utf-8").splitlines()
        self.pathways: dict[str, set[str]] = {}
        self.pathway_name: dict[str, str] = {}
        unres = 0
        for line in lines:
            parts = line.split("\t")
            name, pid, genes = parts[0], parts[1], parts[2:]
            if not pid.startswith("R-HSA-"):
                continue
            hs = set()
            for g in genes:
                r = hgnc.resolve(g)
                if r.hgnc_id:
                    hs.add(r.hgnc_id)
                else:
                    unres += 1
            self.pathways[pid] = hs
            self.pathway_name[pid] = name
        self.leaf = {p for p in self.pathways if not (children.get(p, set()) & set(self.pathways))}
        self.gene_pathways: dict[str, set[str]] = defaultdict(set)
        for p in self.leaf:
            for h in self.pathways[p]:
                self.gene_pathways[h].add(p)
        self.stats.update(n_pathways=len(self.pathways), n_leaf=len(self.leaf), unresolved_symbol_mentions=unres)
        # HGNC gene groups (families): leaf groups = no child group in the hierarchy
        self.gene_groups: dict[str, set[str]] = defaultdict(set)
        self.group_members: dict[str, set[str]] = defaultdict(set)
        if gene_has_family_csv and hierarchy_csv:
            child_of: dict[str, set[str]] = defaultdict(set)
            for r in csv.DictReader(io.StringIO(Path(hierarchy_csv).read_text())):
                child_of[r["parent_fam_id"]].add(r["child_fam_id"])
            for r in csv.DictReader(io.StringIO(Path(gene_has_family_csv).read_text())):
                hid = f"HGNC:{r['hgnc_id']}"
                fid = r["family_id"]
                if hid in hgnc.by_id and not child_of.get(fid):
                    self.gene_groups[hid].add(fid)
                    self.group_members[fid].add(hid)
            self.stats.update(n_leaf_gene_groups=len(self.group_members))

    def neighbours(self, hid: str) -> set[str]:
        """Genes sharing a leaf Reactome pathway or a leaf HGNC gene group with ``hid`` (excluding itself)."""
        out: set[str] = set()
        for p in self.gene_pathways.get(hid, ()):
            out |= self.pathways[p]
        for g in self.gene_groups.get(hid, ()):
            out |= self.group_members[g]
        out.discard(hid)
        return out

    def family_of(self, hids, max_group_size: int = 50) -> dict[str, list[str]]:
        """G03 grouping: leaf HGNC gene groups capped in size (larger groups are not used as a constraint)."""
        out = {}
        for h in hids:
            fams = sorted(f for f in self.gene_groups.get(h, ()) if len(self.group_members[f]) <= max_group_size)
            if fams:
                out[h] = fams
        return out
