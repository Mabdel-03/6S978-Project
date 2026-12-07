"""Build the material lineage graph and the target-identity graph from G2 tables (spec §6.1 step 4; C1-C3; T-L01).

Two graphs, because splits group by different keys:

* **material lineage** (`LineageGraph`): nodes are measured materials. Hard edges join things that are the same
  material and can never sit on different sides of any split: guide constructs of one target in one screen
  (``same_condition``), PerturbQA rows derived from a screen condition (``derived_qa_row``), and file-level
  reprocessed copies (``reprocessed_copy``, e.g. the scPerturb copy of an author file). Soft edges join
  near-replicate screens of the same target in the same cell line (``near_replicate_screen``: K562 essential ↔
  K562 genome-wide), which a split profile may harden.
* **target identity**: one node per HGNC target; readthrough loci are hard-linked to their constituent genes
  (C3). Target-grouped splits (G02, G03) take the union of a material's target components.

Provenance that cannot be pinned is over-linked, never under-linked: PerturbQA's ``k562`` and ``k562_set``
subsets are both derived from Replogle 2022 K562 (README cites the genome-scale paper without naming the screen),
so their perturbations are hard-linked to the matching condition in BOTH the essential and the genome-wide screen.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .hgnc import HGNC
from .lineage import LineageGraph

# PerturbQA subset -> (source_id, store stem) candidates it may derive from (over-linked on purpose)
D01_DERIVATION = {
    "k562": [("D02", "K562_essential_raw_singlecell_01"), ("D02", "K562_gwps_raw_singlecell_01")],
    "k562_set": [("D02", "K562_essential_raw_singlecell_01"), ("D02", "K562_gwps_raw_singlecell_01")],
    "rpe1": [("D02", "rpe1_raw_singlecell_01")],
    "hepg2": [("D03", "GSE264667_hepg2_raw_singlecell_01")],
    "jurkat": [("D03", "GSE264667_jurkat_raw_singlecell_01")],
}
# near-replicate screens: same cells, same targets, different screen (soft)
SOFT_SCREEN_PAIRS = [(("D02", "K562_essential_raw_singlecell_01"), ("D02", "K562_gwps_raw_singlecell_01"))]
# file-level reprocessed copies (hard): copy file -> author file
REPROCESSED_COPIES = {
    ("D02", "scperturb_ReplogleWeissman2022_K562_essential"): ("D02", "K562_essential_raw_singlecell_01"),
    ("D02", "scperturb_ReplogleWeissman2022_K562_gwps"): ("D02", "K562_gwps_raw_singlecell_01"),
    ("D02", "scperturb_ReplogleWeissman2022_rpe1"): ("D02", "rpe1_raw_singlecell_01"),
    ("D05", "scperturb_AdamsonWeissman2016_GSM2406677_10X005"): ("D05", "adamson_2016_upr_epistasis"),
}


def cond_node(sid: str, stem: str, key: str, context_key: str) -> str:
    """A measured condition = (source file, context, intervention). The context is part of the identity: the same
    intervention under another treatment/cell line in one file (Adamson, sci-Plex3) is a different condition."""
    return f"cond:{sid}:{stem}:{hashlib.sha256(context_key.encode()).hexdigest()[:8]}:{key}"


def file_node(sid: str, stem: str) -> str:
    return f"file:{sid}:{stem}"


def build_material_lineage(construct_tables: dict[tuple[str, str], Any],
                           d01_perts: dict[str, set[str]] | None, hgnc: HGNC) -> tuple[LineageGraph, dict[str, Any]]:
    """construct_tables: (sid, stem) -> construct DataFrame (build.construct_table output)."""
    g = LineageGraph()
    rep: dict[str, Any] = {"files": {}, "d01": {}, "soft_pairs": {}}
    by_file_key: dict[tuple[str, str], dict[str, list[str]]] = {}
    for (sid, stem), df in sorted(construct_tables.items()):
        g.add(file_node(sid, stem), kind="file", source_id=sid)  # file membership is an attribute, not an edge
        keys: dict[str, list[str]] = {}
        for r in df.itertuples(index=False):
            if r.is_control:
                continue
            key = r.intervention_key if isinstance(r.intervention_key, str) else f"unresolved:{r.target_symbol_src}"
            cn = cond_node(sid, stem, key, r.context_key)
            if cn not in g.nodes:
                g.add(cn, kind="condition", source_id=sid, file=stem, intervention_key=key,
                      hgnc_id=r.hgnc_id if isinstance(r.hgnc_id, str) else None, context_key=r.context_key)
            kn = g.add(f"construct:{sid}:{stem}:{hashlib.sha256(r.context_key.encode()).hexdigest()[:8]}:{r.construct}",
                       kind="construct", source_id=sid)
            g.link(kn, cn, "hard", "same_condition")
            if cn not in keys.setdefault(key, []):
                keys[key].append(cn)
        by_file_key[(sid, stem)] = keys
        rep["files"][f"{sid}/{stem}"] = {"conditions": sum(len(v) for v in keys.values()),
                                         "interventions": len(keys)}
    for (copy, author) in REPROCESSED_COPIES.items():
        if author in by_file_key:
            g.link(file_node(*copy), file_node(*author), "hard", "reprocessed_copy")
    for a, b in SOFT_SCREEN_PAIRS:
        if a in by_file_key and b in by_file_key:
            shared = sorted(set(by_file_key[a]) & set(by_file_key[b]))
            for k in shared:
                for x in by_file_key[a][k]:
                    for y in by_file_key[b][k]:
                        g.link(x, y, "soft", "near_replicate_screen")
            rep["soft_pairs"][f"{a[1]}~{b[1]}"] = len(shared)
    for subset, perts in sorted((d01_perts or {}).items()):
        cands = [fk for fk in D01_DERIVATION[subset] if fk in by_file_key]
        stats = Counter()
        for p in sorted(perts):
            node = g.add(f"D01:{subset}:pert:{p}", kind="d01_perturbation", subset=subset, symbol=p)
            res = hgnc.resolve(p)
            if not res.hgnc_id:
                stats[f"unmapped_{res.how}"] += 1
                continue
            key = f"crispri:{res.hgnc_id}"
            linked = 0
            for fk in cands:
                for cn in by_file_key[fk].get(key, []):
                    g.link(node, cn, "hard", "derived_qa_row")
                    linked += 1
            stats["linked" if linked else ("no_condition" if cands else "source_not_built")] += 1
        rep["d01"][subset] = dict(stats)
    rep["n_nodes"], rep["n_edges"], rep["digest"] = len(g.nodes), len(g.edges), g.digest()
    return g, rep


def build_target_identity(hgnc_ids: set[str], hgnc: HGNC) -> tuple[LineageGraph, dict[str, Any]]:
    t = LineageGraph()
    n_rt = 0
    for hid in sorted(hgnc_ids):
        t.add(f"tgt:{hid}", kind="target", symbol=hgnc.symbol(hid))
        parts = hgnc.readthrough_constituents(hid)
        for s in parts:
            t.link(f"tgt:{hid}", f"tgt:{hgnc.approved[s]}", "hard", "readthrough_constituent")
        n_rt += bool(parts)
    return t, {"n_targets": len(hgnc_ids), "n_readthrough_linked": n_rt, "digest": t.digest()}


def save_graph(g: LineageGraph, path: Path) -> str:
    body = {"nodes": {k: g.nodes[k] for k in sorted(g.nodes)},
            "edges": sorted([e.a, e.b, e.kind, e.reason] for e in g.edges), "digest": g.digest()}
    data = json.dumps(body, sort_keys=True, default=str).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return hashlib.sha256(data).hexdigest()


def load_graph(path: Path) -> LineageGraph:
    body = json.loads(Path(path).read_text())
    g = LineageGraph()
    for k, v in body["nodes"].items():
        g.add(k, **v)
    for a, b, kind, reason in body["edges"]:
        g.link(a, b, kind, reason)
    if g.digest() != body["digest"]:
        raise RuntimeError(f"{path}: lineage digest mismatch")
    return g


def d01_perturbations(datasets_dir: Path) -> dict[str, set[str]]:
    from .importers.perturbqa import KINDS, SUBSETS, read_rows

    out: dict[str, set[str]] = defaultdict(set)
    for s in SUBSETS:
        for k in KINDS:
            out[s] |= {r.pert for r in read_rows(datasets_dir, s, k)}
    return dict(out)
