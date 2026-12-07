"""GX-b: additive extension of the lineage graphs and split profiles for D08/D09/D11 (DR-031 §5, §7).

Nothing here changes a core (D01–D07) node, edge or assignment:

* **lineage**: the core material/target graphs are copied verbatim and new nodes/edges are appended (new
  conditions with their ``same_condition`` construct edges, ``shared_guide_reagent`` hard links to D02 K562 arms,
  soft ``shared_target_same_modality`` (D08 exp8 ↔ D04) and ``same_compound_other_screen`` (D11 ↔ D06, same cell
  line) links, and ``same_pubchem_parent`` target-identity links that involve at least one D11 compound);
* **splits**: :func:`extend_profile` assigns only NEW units. Groups are formed by the profile's own rule over the
  union of units; a group holding core units passes their single partition on to its new units (inheritance), a
  group whose core units span partitions is ``excluded_bridges_partitions`` for its new units, and a group of new
  units only is hashed with the profile's own salt/fractions/key (the rule a full rebuild would apply to it).

Nothing here reads an outcome. The D09 titration folds read the KD-1 strength table (target-gene expression only,
DR-031 §4), never a non-target outcome.
"""

from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from typing import Any, Iterable

from ..splits.assign import (PARTITIONS, SplitResult, Unit, _groups, audit, audit_targets, coverage,
                             partition_for, salted_u)
from .interventions import key_modality
from .lineage import LineageGraph
from .lineage_build import build_material_lineage, cond_node

K562_D02 = (("D02", "K562_essential_raw_singlecell_01"), ("D02", "K562_gwps_raw_singlecell_01"))
EXCLUDED_BRIDGE = "excluded_bridges_partitions"
_CTRL = re.compile(r"(neg_?ctrl|non-?targeting)", re.I)


# ------------------------------------------------------------------------------------------------ guides

def _guide_list(s: Any) -> list[str]:
    return [g for g in str(s).split("|") if g and g != "nan"] if isinstance(s, str) else []


def d08_guide_id(g: str) -> str | None:
    """D08 exp6/exp7 sgID (``DBR1_+_137893562.23-P1P2_posB``) -> D02 guide id; controls -> None."""
    g = re.sub(r"_pos[AB]$", "", g.strip())
    return None if (not g or _CTRL.search(g)) else g


def d09_parent_guide_id(g: str) -> str | None:
    """D09 ``TUBB_TUBB_+_30688126.23-P1_00`` -> ``TUBB_+_30688126.23-P1`` for the parent (``_00``) guide only; the
    mismatched variants are different sequences (never a shared reagent)."""
    if _CTRL.search(g):
        return None
    _, _, rest = g.strip().partition("_")
    m = re.match(r"^(.*)_(\d+)$", rest)
    return m.group(1) if (m and m.group(2) == "00") else None


def _row_key(r) -> str:
    return r.intervention_key if isinstance(r.intervention_key, str) else f"unresolved:{r.target_symbol_src}"


def _ctx_field(context_key: str, name: str) -> str | None:
    for part in context_key.split("|"):
        k, _, v = part.partition("=")
        if k == name:
            return v
    return None


# ------------------------------------------------------------------------------------------------ lineage

def extend_material(core: LineageGraph, core_tables: dict[tuple[str, str], Any], new_tables: dict[tuple[str, str], Any],
                    hgnc, compound_key: dict[str, str] | None = None) -> tuple[LineageGraph, dict[str, Any]]:
    """Core graph (copied) + new conditions + GX links. ``compound_key``: compound_id -> PubChem identity key."""
    g = copy.deepcopy(core)
    n_core_nodes, n_core_edges = len(g.nodes), len(g.edges)
    new_g, new_rep = build_material_lineage(new_tables, None, hgnc)
    for n, a in new_g.nodes.items():
        if n in g.nodes:
            raise ValueError(f"new node collides with a core node: {n}")
        g.add(n, **a)
    for e in new_g.edges:
        g.link(e.a, e.b, e.kind, e.reason)
    rep: dict[str, Any] = {"new": new_rep, "links": {}}
    # D02 K562 guide -> condition nodes (every treated arm, as in the core material graph)
    idx: dict[str, set[str]] = defaultdict(set)
    for fk in K562_D02:
        df = core_tables.get(fk)
        if df is None:
            continue
        for r in df[~df.is_control].itertuples(index=False):
            cn = cond_node(fk[0], fk[1], _row_key(r), r.context_key)
            for gd in _guide_list(getattr(r, "guide_ids", None)):
                idx[gd].add(cn)
    for (sid, stem), df in sorted(new_tables.items()):
        norm = d09_parent_guide_id if sid == "D09" else (d08_guide_id if sid == "D08" else None)
        if norm is None:
            continue
        st = Counter()
        seen_guides: set[str] = set()
        shared_guides: set[str] = set()
        for r in df[~df.is_control].itertuples(index=False):
            if isinstance(r.intervention_key, str) and key_modality(r.intervention_key) == "crispra":
                continue  # CRISPRa guides are a different library: never the same reagent as a D02 CRISPRi guide
            if _ctx_field(r.context_key, "cell_line") != "K562":
                continue
            cn = cond_node(sid, stem, _row_key(r), r.context_key)
            for raw in _guide_list(getattr(r, "guide_ids", None)):
                gd = norm(raw)
                if not gd:
                    continue
                seen_guides.add(gd)
                for d02 in sorted(idx.get(gd, ())):
                    g.link(cn, d02, "hard", "shared_guide_reagent")
                    st["edges"] += 1
                    shared_guides.add(gd)
        rep["links"][f"{sid}/{stem}"] = {"shared_guide_reagent_edges": st["edges"],
                                        "guides_considered": len(seen_guides), "guides_shared_with_D02_K562": len(shared_guides)}
    # soft: D08 exp8 CRISPRa <-> D04 CRISPRa (same target, K562)
    d04 = {fk: df for fk, df in core_tables.items() if fk[0] == "D04"}
    d04_by_key: dict[str, list[str]] = defaultdict(list)
    for (sid, stem), df in d04.items():
        for r in df[~df.is_control & df.intervention_key.notna()].itertuples(index=False):
            d04_by_key[r.intervention_key].append(cond_node(sid, stem, r.intervention_key, r.context_key))
    n_soft = Counter()
    for (sid, stem), df in sorted(new_tables.items()):
        if sid != "D08":
            continue
        for r in df[~df.is_control & df.intervention_key.notna()].itertuples(index=False):
            if key_modality(r.intervention_key) != "crispra":  # DR-038 key helpers (never a bare "+" split)
                continue
            cn = cond_node(sid, stem, r.intervention_key, r.context_key)
            for other in d04_by_key.get(r.intervention_key, []):
                g.link(cn, other, "soft", "shared_target_same_modality")
                n_soft["shared_target_same_modality"] += 1
    # soft: D11 <-> D06 same compound identity, same cell line
    if compound_key:
        d06: dict[tuple[str, str], list[str]] = defaultdict(list)
        for (sid, stem), df in core_tables.items():
            if sid != "D06":
                continue
            for r in df[~df.is_control & df.intervention_key.notna()].itertuples(index=False):
                k = compound_key.get(r.compound_id)
                if k:
                    d06[(k, _norm_line(_ctx_field(r.context_key, "cell_line")))].append(
                        cond_node(sid, stem, r.intervention_key, r.context_key))
        for (sid, stem), df in sorted(new_tables.items()):
            if sid != "D11":
                continue
            for r in df[~df.is_control & df.intervention_key.notna()].itertuples(index=False):
                k = compound_key.get(r.compound_id)
                cn = cond_node(sid, stem, r.intervention_key, r.context_key)
                for other in d06.get((k, _norm_line(_ctx_field(r.context_key, "cell_line"))), []) if k else []:
                    g.link(cn, other, "soft", "same_compound_other_screen")
                    n_soft["same_compound_other_screen"] += 1
    rep["soft_links"] = dict(n_soft)
    # core part untouched (verbatim nodes/edges) -- asserted, not assumed
    core_edges = {(e.a, e.b, e.kind, e.reason) for e in core.edges}
    if not core_edges <= {(e.a, e.b, e.kind, e.reason) for e in g.edges[:n_core_edges]}:
        raise AssertionError("core edges changed")
    rep["n_core_nodes"], rep["n_core_edges"] = n_core_nodes, n_core_edges
    rep["n_nodes"], rep["n_edges"], rep["digest"] = len(g.nodes), len(g.edges), g.digest()
    return g, rep


def _norm_line(s: str | None) -> str:
    return (s or "").strip().upper().replace("-", "").replace(" ", "")


def cell_line_spans(g: LineageGraph) -> dict[str, list[str]]:
    """T-L01: hard material components spanning more than one cell line (must be empty)."""
    comp = g.components()
    spans: dict[str, set] = defaultdict(set)
    for n, a in g.nodes.items():
        if a.get("kind") == "condition" and a.get("context_key"):
            spans[comp[n]].add(_ctx_field(a["context_key"], "cell_line"))
    return {c: sorted(map(str, v)) for c, v in spans.items() if len(v) > 1}


def extend_targets(core: LineageGraph, new_hgnc: Iterable[str], hgnc, compound_targets: dict[str, str] | None = None,
                   new_compounds: Iterable[str] = ()) -> tuple[LineageGraph, dict[str, Any]]:
    """Core target graph (copied) + new HGNC targets (with readthrough edges) + ``same_pubchem_parent`` hard edges
    between compound targets sharing a PubChem identity, when at least one side is a NEW (D11) compound."""
    t = copy.deepcopy(core)
    added = 0
    for hid in sorted(set(new_hgnc)):
        node = f"tgt:{hid}"
        if node in t.nodes:
            continue
        t.add(node, kind="target", symbol=hgnc.symbol(hid))
        for s in hgnc.readthrough_constituents(hid):
            t.link(node, f"tgt:{hgnc.approved[s]}", "hard", "readthrough_constituent")
        added += 1
    n_cid = 0
    newc = set(new_compounds)
    if compound_targets:
        by_key: dict[str, list[str]] = defaultdict(list)
        for comp, key in sorted(compound_targets.items()):
            by_key[key].append(comp)
        for key, comps in sorted(by_key.items()):
            comps = sorted(set(comps))
            for c in comps:
                t.add(f"tgt:{c}", kind="compound")
            for a in comps:
                for b in comps:
                    if a < b and (a in newc or b in newc):
                        t.link(f"tgt:{a}", f"tgt:{b}", "hard", "same_pubchem_parent")
                        n_cid += 1
    return t, {"n_new_hgnc_targets": added, "same_pubchem_parent_edges": n_cid, "digest": t.digest()}


# ------------------------------------------------------------------------------------------------ splits

def _assign_new(groups: dict[str, list[str]], new_nodes: set[str], core_assign: dict[str, str], salt: str,
                fractions: dict[str, float], n_units: int, max_group_frac: float | None = None
                ) -> tuple[dict[str, str], Counter]:
    out: dict[str, str] = {}
    how: Counter = Counter()
    for key, ns in groups.items():
        new = [x for x in ns if x in new_nodes]
        if not new:
            continue
        existing = {core_assign[x] for x in ns if x in core_assign}
        if len(existing) == 1:
            p, h = next(iter(existing)), "inherited"
        elif len(existing) > 1:
            p, h = EXCLUDED_BRIDGE, "bridges_partitions"
        elif max_group_frac is not None and len(ns) > max_group_frac * n_units:
            p, h = "excluded_giant_component", "giant_new_group"
        else:
            p, h = partition_for(salted_u(salt, key), fractions), "hashed_new_group"
        for x in new:
            out[x] = p
        how[h] += len(new)
    return out, how


def extend_grouped(units: list[Unit], new_nodes: set[str], core_assign: dict[str, str], material: LineageGraph, *,
                   salt: str, fractions: dict[str, float], by_target: bool = False, by_combination: bool = False,
                   target_identity: LineageGraph | None = None, family_of: dict[str, list[str]] | None = None,
                   harden_soft: set[str] | bool = False, max_group_frac: float | None = None
                   ) -> tuple[dict[str, str], dict[str, str], Counter]:
    group_of, groups, _ = _groups(units, material, harden_soft=harden_soft, target_identity=target_identity,
                                  family_of=family_of, by_target=by_target, by_combination=by_combination)
    out, how = _assign_new(groups, new_nodes, core_assign, salt, fractions, len(units), max_group_frac)
    return out, {n: group_of[n] for n in out}, how


def extend_profile(pid: str, prof: dict[str, Any], core_rec: dict[str, Any], core_units: list[Unit],
                   new_units: list[Unit], material: LineageGraph, targets: LineageGraph | None,
                   family_of: dict[str, list[str]] | None, cfg: dict[str, Any], ext: dict[str, Any],
                   done: dict[str, dict[str, str]], titration: dict[str, Any] | None = None) -> dict[str, Any]:
    """New-unit assignments for one profile (core assignment ``core_rec['assignment']`` is read, never written)."""
    kind = prof["kind"]
    fr = cfg["fractions"]
    harden = set(cfg.get("harden_soft", []))
    core_assign: dict[str, str] = dict(core_rec.get("assignment", {})) if core_rec else {}
    new_by = {u.node: u for u in new_units}
    allu = core_units + new_units
    pe = ext.get("profiles", {}).get(pid, {})
    how: Counter = Counter()
    group_of: dict[str, str] = {}
    meta: dict[str, Any] = {"kind": kind}
    if kind == "unavailable":
        return {"profile": pid, "status": "unavailable", "reason": prof["reason"]}
    if kind == "grouped_hash":
        tid = targets if prof.get("use_target_identity") else None
        fam = family_of if prof.get("family") else None
        out, group_of, how = extend_grouped(allu, set(new_by), core_assign, material, salt=prof["salt"], fractions=fr,
                                            by_target=bool(prof.get("by_target")), target_identity=tid,
                                            family_of=fam, harden_soft=harden,
                                            max_group_frac=prof.get("max_group_frac"))
    elif kind == "leave_group_out":
        src = set(prof["restrict_sources"]) if prof.get("restrict_sources") else None
        pool = [u for u in allu if src is None or u.source_id in src]
        held = set(prof["held_out"])
        out = {u.node: "test" for u in pool if u.node in new_by and getattr(u, prof["axis"]) in held}
        how["held_out_axis"] = len(out)
        group_of.update({n: f"heldout:{getattr(new_by[n], prof['axis'])}" for n in out})
        rest = [u for u in pool if getattr(u, prof["axis"]) not in held]
        tr = fr["train"] / (fr["train"] + fr["dev"])
        rest_core = {u.node: core_assign[u.node] for u in rest if u.node in core_assign}
        sub, sg, h2 = extend_grouped(rest, {u.node for u in rest if u.node in new_by}, rest_core, material,
                                     salt=prof["salt"], fractions={"train": tr, "dev": 1 - tr}, by_target=True,
                                     target_identity=targets)
        out.update(sub)  # train / dev (inherited or hashed) or excluded_bridges_partitions
        group_of.update(sg)
        how.update(h2)
        meta.update(holdout_axis=prof["axis"], held_out=sorted(held), restrict_sources=sorted(src) if src else None)
    elif kind == "crossed":
        tp_, cp_ = done[prof["target_profile"]], done[prof["context_profile"]]
        out = {}
        for n in new_by:
            if n not in cp_ or n not in tp_:
                continue
            cp, tp = cp_[n], tp_[n]
            out[n] = "test" if (cp == "test" and tp == "test") else (
                tp if (cp != "test" and tp in ("train", "dev")) else "excluded_crossed")
        how["crossed"] = len(out)
    elif kind == "combination":
        extra = pe.get("extra_files", {})
        def in_pool(u: Unit) -> bool:
            if u.source_id in set(prof["sources"]):
                return True
            stem = u.node.split(":")[2]
            return stem in set(extra.get(u.source_id, []))
        pool = [u for u in allu if in_pool(u)]
        singles = [u for u in pool if u.order == 1]
        combos = [u for u in pool if u.order >= 2]
        s, sg, h1 = extend_grouped(singles, {u.node for u in singles if u.node in new_by}, core_assign, material,
                                   salt=prof["singles_salt"], fractions=fr, by_target=True, harden_soft=harden)
        c, cg, h2 = extend_grouped(combos, {u.node for u in combos if u.node in new_by}, core_assign, material,
                                   salt=prof["combos_salt"], fractions=fr, by_combination=True, harden_soft=harden)
        out = {**s, **c}
        group_of = {**sg, **cg}
        how = h1 + h2
        full = {**core_assign, **out}
        seen = {t for u in singles if full.get(u.node) == "train" for t in u.targets}
        heldout_singles = {t for u in pool for t in u.targets} - seen
        strata = {}
        for u in combos:
            if u.node in out and out[u.node] == "test":
                k = sum(t not in heldout_singles for t in u.targets)
                strata[u.node] = {0: "neither_seen", u.order: "all_seen"}.get(k, "partially_seen")
        meta.update(extra_files=extra, strata=strata,
                    test_combination_strata=dict(sorted(Counter(strata.values()).items())))
    elif kind == "dose_fold":
        td = pe.get("test_doses", {})
        out = {}
        for u in new_units:
            if u.dose is None or u.source_id not in td:
                continue
            out[u.node] = "test" if u.dose in set(td[u.source_id]) else "train"
            group_of[u.node] = f"{u.compound}|{u.dose}"
        how["dose_fold"] = len(out)
        meta.update(test_doses=td, fold=prof["fold"])
    elif kind == "titration_fold":
        out = {}
        for tgt, levels in sorted((titration or {}).items()):  # levels: [(node, rank)], ranks 1..n ascending kd
            n = len(levels)
            for node, rank in levels:
                if prof["fold"] == "interpolation":
                    out[node] = "test" if 1 < rank < n else "train"
                else:
                    out[node] = "test" if rank == n else "train"
                group_of[node] = f"{tgt}|rank{rank}"
        how["titration_fold"] = len(out)
        meta.update(fold=prof["fold"], rule="DR-031 §5 (KD-1 ranks)")
    else:
        raise ValueError(f"{pid}: unknown split kind {kind}")
    res = SplitResult(pid, out, {}, group_of, meta)
    return {"profile": pid, "name": prof.get("name", pid), "status": "built", "meta": meta,
            "assignment_new": dict(sorted(out.items())), "counts_new": res.counts(), "how": dict(how),
            "digest_new": res.digest()}


def audit_union(pid: str, prof: dict[str, Any], core_assign: dict[str, str], new_assign: dict[str, str],
                units: list[Unit], material: LineageGraph, targets: LineageGraph | None, harden: set[str]
                ) -> dict[str, Any]:
    """T-L01 (+ target-component disjointness for target-grouped/crossed profiles) on core ∪ new assignments."""
    full = {**core_assign, **new_assign}
    res = SplitResult(pid, full, {}, {}, {})
    aud = {"T-L01_lineage_violations": audit(res, material, harden_soft=harden)}
    if prof.get("by_target") or prof["kind"] == "crossed":
        aud["target_component_leaks"] = audit_targets(res, [u for u in units if u.node in full], targets)
    return aud


def coverage_new(new_assign: dict[str, str], new_units: list[Unit]) -> dict[str, Any]:
    by = {u.node: u for u in new_units}
    return coverage(SplitResult("x", new_assign, {}, {}, {}), [by[n] for n in new_assign])


def changed_if_rebuilt(core_rec: dict[str, Any], rebuilt: dict[str, str]) -> int:
    """How many core assignments a full rebuild over core ∪ new units would move (why the extension is additive)."""
    a = core_rec.get("assignment", {})
    return sum(1 for n, p in a.items() if rebuilt.get(n) != p)


def is_partition(p: str) -> bool:
    return p in PARTITIONS


def pooled_responsiveness(hits: dict[tuple[str, str], tuple[list[str], Any]], arms: dict[tuple[str, str], int],
                          targets: list[tuple[str, list[str]]], profiles: Iterable[str]) -> dict[tuple[str, str], dict]:
    """Core ``labels.responsiveness_by_profile`` rule from integer hit counts, for the ``targets`` contexts only.

    ``hits[(profile, cid)] = (gene ids, #train arms with |t| > 3 per gene)`` for every context (core and new) with
    train arms in that profile; ``arms[(profile, cid)]`` = its number of train arms (0 when none). A target context
    with train arms uses its own fraction; one without pools Σ hits / Σ arms measuring the gene over every context
    with train arms (it has none itself, so "every other context" is every context). Counts are integers, so the
    pooled sums are exact whatever the order (identical to the core loop)."""
    import numpy as np

    gidx: dict[str, int] = {}
    enc = {k: (np.array([gidx.setdefault(g, len(gidx)) for g in ids], dtype=np.int64),
               np.asarray(cnt, dtype=np.float64)) for k, (ids, cnt) in hits.items()}
    profiles = list(profiles)
    num = {p: np.zeros(len(gidx)) for p in profiles}
    den = {p: np.zeros(len(gidx)) for p in profiles}
    n_tot = {p: 0 for p in profiles}
    for (prof, cid), (ix, cnt) in enc.items():
        if prof in num and arms.get((prof, cid), 0) > 0:
            num[prof][ix] += cnt
            den[prof][ix] += arms[(prof, cid)]
            n_tot[prof] += arms[(prof, cid)]
    out = {}
    for cid, ids in targets:
        ix = np.array([gidx.get(g, -1) for g in ids], dtype=np.int64)
        for prof in profiles:
            n = arms.get((prof, cid), 0)
            if n > 0:
                own_ids, cnt = hits[(prof, cid)]
                if list(own_ids) != list(ids):
                    raise ValueError(f"{cid}: gene order differs from its hit counts")
                out[(prof, cid)] = {"frac": np.asarray(cnt, dtype=np.float64) / n, "n_train": n,
                                    "source": "same_context_train"}
                continue
            nu = np.where(ix >= 0, num[prof][np.maximum(ix, 0)], 0.0) if len(gidx) else np.zeros(len(ids))
            de = np.where(ix >= 0, den[prof][np.maximum(ix, 0)], 0.0) if len(gidx) else np.zeros(len(ids))
            out[(prof, cid)] = {"frac": np.where(de > 0, nu / np.maximum(de, 1), 0.0), "n_train": int(n_tot[prof]),
                                "source": "pooled_other_context_train" if n_tot[prof] else "no_training_arms"}
    return out
