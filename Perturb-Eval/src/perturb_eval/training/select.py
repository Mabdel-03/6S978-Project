"""Train-only arm selection for the adapted C2S systems (DR-024). Metadata only: no cell is read here.

An *arm* is one measured condition (lineage ``cond:`` node) represented by one construct's cells (``arm_rule``: the
primary QC-passing construct, else the QC-passing construct with most cells, ties by construct id).

G02 (unseen target)
    train = conditions whose G02 partition is ``train``; the early-stopping pool = G02 ``dev``; ``test`` is never
    selected and its cells are never read.

G00 (legacy PerturbQA, D01 @df2fe3a)
    The legacy split is defined on PerturbQA rows, not on our conditions, so it is translated here from the
    label-free row index (``derived/panels/<v>/D01/legacy_rows.parquet``: subset, kind, pert, gene, split):

    * a target is HELD OUT if it is a test perturbation of ANY subset (K562 and K562-Set splits disagree: plan B1/B4)
      - by HGNC identity after resolution, by target-identity component (readthrough constituents, C3), and, for a
      test symbol HGNC cannot resolve, by upper-case symbol;
    * a target is DEV if it is in the legacy dev carve-out (``tasks.legacy.dev_perts``: 10% of a subset's training
      perturbations by salted hash, per subset and kind) of any subset; dev targets never train;
    * a measured arm (D02/D03 store of a PerturbQA context: K562 essential and genome-wide, RPE1, HepG2, Jurkat) is
      TRAIN when its target is a PerturbQA TRAIN perturbation of a subset of the arm's own cell line and is neither
      held out nor dev; it is DEV when its target is a dev-carve-out perturbation of a subset of its own cell line
      and is not held out. Everything else is not used.
    * Held-out conditions also include every condition in the same hardened material-lineage component as a D01
      test perturbation node (derived-row and essential<->GWPS near-replicate links).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

SUPPORTED_MODALITIES = ("crispri", "crispra", "chemical")  # what models/c2s.perturbation_phrase can phrase
HARDEN = frozenset({"near_replicate_screen"})              # configs/splits/profiles.yaml harden_soft


@dataclass(frozen=True)
class ArmRef:
    node: str
    source_id: str
    stem: str
    context_key: str
    construct: str
    condition_id: str
    start: int
    stop: int
    n_cells: int
    control_group: str
    intervention_key: str
    modality: str
    targets: tuple[str, ...]
    cell_line: str | None
    target_symbol_src: str
    compound_id: str | None = None
    dose_value: float | None = None
    primary_construct: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["targets"] = list(self.targets)
        return d


@dataclass
class Selection:
    profile: str
    rule: str
    assignment: dict[str, str]                  # node -> train | dev | test | (other: not used)
    train: list[ArmRef]
    dev: list[ArmRef]                           # the whole early-stopping pool (subset chosen by build_data)
    test_nodes: set[str]
    test_target_components: set[str]
    test_symbols: set[str] = field(default_factory=set)   # G00: unresolved PerturbQA test symbols (upper case)
    test_lineage_nodes: set[str] = field(default_factory=set)  # material nodes whose component is held out
    arms_by_node: dict[str, list[ArmRef]] = field(default_factory=dict)  # every QC-passing construct (row checks)
    excluded: dict[str, int] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- construct tables

def _ctx_field(context_key: str, name: str) -> str | None:
    for part in str(context_key).split("|"):
        k, _, v = part.partition("=")
        if k == name:
            return v
    return None


def modality_of(intervention_key: str) -> str:
    kinds = sorted({c.split(":", 1)[0] for c in str(intervention_key).split("+")})
    return kinds[0] if len(kinds) == 1 else "mixed"


def arms_from_table(sid: str, stem: str, df) -> dict[str, list[ArmRef]]:
    """node -> every QC-passing treated construct of that condition, the chosen arm first (``arm_rule``)."""
    from ..data.lineage_build import cond_node

    tr = df[(~df.is_control) & df.qc_pass & df.intervention_key.notna()]
    out: dict[str, list[ArmRef]] = {}
    for r in tr.itertuples(index=False):
        mod = modality_of(r.intervention_key)
        chem = mod == "chemical"
        node = cond_node(sid, stem, r.intervention_key, r.context_key)
        targets = (str(r.compound_id),) if chem else tuple(sorted(str(r.hgnc_id).split("+")))
        cg = r.control_group if isinstance(r.control_group, str) else ""
        out.setdefault(node, []).append(ArmRef(
            node=node, source_id=sid, stem=stem, context_key=str(r.context_key), construct=str(r.construct),
            condition_id=str(r.condition_id), start=int(r.start), stop=int(r.stop), n_cells=int(r.n_cells),
            control_group=cg, intervention_key=str(r.intervention_key), modality=mod, targets=targets,
            cell_line=_ctx_field(r.context_key, "cell_line"), target_symbol_src=str(r.target_symbol_src),
            compound_id=str(r.compound_id) if chem else None,
            dose_value=float(r.dose_value) if chem else None, primary_construct=bool(r.primary_construct)))
    for node, arms in out.items():
        arms.sort(key=lambda a: (not a.primary_construct, -a.n_cells, a.construct))
    return out


def load_tables(root: Path, stores: Iterable[tuple[str, str]] | None = None) -> dict[tuple[str, str], Any]:
    import pandas as pd

    from ..data.build import file_specs, store_path

    want = set(map(tuple, stores)) if stores is not None else None
    out = {}
    for sid, fname, _meta, _fmt in file_specs():
        stem = store_path(root, sid, fname).name
        if want is not None and (sid, stem) not in want:
            continue
        p = Path(root) / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet"
        out[(sid, stem)] = pd.read_parquet(p)
    return out


def target_components(root: Path) -> Callable[[str], str]:
    from ..data.lineage_build import load_graph

    comp = load_graph(Path(root) / "derived" / "lineage" / "targets.json").components()

    def tc(t: str) -> str:
        return comp.get(f"tgt:{t}", f"tgt:{t}")

    return tc


def material_components(root: Path) -> dict[str, str]:
    from ..data.lineage_build import load_graph

    return load_graph(Path(root) / "derived" / "lineage" / "material.json").components(HARDEN)


# ----------------------------------------------------------------------------------------------- G02

def select_g02(root: Path, version: str, tables: dict[tuple[str, str], Any] | None = None,
               tcomp: Callable[[str], str] | None = None, mcomp: dict[str, str] | None = None) -> Selection:
    rec = json.loads((Path(root) / "derived" / "splits" / version / "G02.json").read_text())
    if rec.get("profile") != "G02" or rec.get("status") != "built" or not rec.get("passes_audits"):
        raise SystemExit("G02 split is not built / does not pass its audits")
    assign: dict[str, str] = rec["assignment"]
    units = {u["node"]: u for u in json.loads((Path(root) / "derived" / "splits" / version / "units.json").read_text())}
    tables = tables if tables is not None else load_tables(root)
    tcomp = tcomp or target_components(root)
    arms: dict[str, list[ArmRef]] = {}
    for (sid, stem), df in sorted(tables.items()):
        arms.update(arms_from_table(sid, stem, df))
    test_nodes = {n for n, p in assign.items() if p == "test"}
    test_comps = {tcomp(t) for n in test_nodes for t in units[n]["targets"]}
    train, dev, excl = [], [], Counter()
    for node in sorted(assign):
        part = assign[node]
        if part not in ("train", "dev"):
            excl[f"partition_{part}"] += 1
            continue
        if node not in arms:
            excl[f"{part}:no_qc_arm_in_tables"] += 1
            continue
        a = arms[node][0]
        if a.modality not in SUPPORTED_MODALITIES:
            excl[f"{part}:unsupported_modality_{a.modality}"] += 1
            continue
        (train if part == "train" else dev).append(a)
    mcomp = mcomp if mcomp is not None else material_components(root)
    held = {mcomp.get(n, n) for n in test_nodes}
    return Selection("G02", "G02 partition (target-grouped split, built and audited)", dict(assign), train, dev,
                     test_nodes, test_comps, set(), {n for n, c in mcomp.items() if c in held},
                     {n: arms[n] for n in assign if n in arms}, dict(excl),
                     {"split_digest": rec["digest"], "split_counts": rec["counts"]})


# ----------------------------------------------------------------------------------------------- G00

@dataclass
class _Row:  # the attributes tasks.legacy.dev_perts reads
    pert: str
    split: str


def legacy_partitions(rows, resolve: Callable[[str], str | None], tcomp: Callable[[str], str],
                      subsets: dict[str, str]) -> dict[str, Any]:
    """From label-free legacy rows (subset, kind, pert, split): held-out / dev / train targets per cell line."""
    from ..tasks.legacy import dev_perts

    by_sk: dict[tuple[str, str], list[_Row]] = {}
    for r in rows:
        by_sk.setdefault((r["subset"], r["kind"]), []).append(_Row(r["pert"], r["split"]))
    test_ids, test_unresolved, dev_by_cell, train_by_cell = set(), set(), {}, {}
    dev_symbols: dict[str, set[str]] = {}
    for (sub, kind), rs in sorted(by_sk.items()):
        cell = subsets[sub]
        for r in rs:
            h = resolve(r.pert)
            if r.split == "test":
                if h:
                    test_ids.add(h)
                else:
                    test_unresolved.add(r.pert.upper())
            elif r.split == "train" and h:
                train_by_cell.setdefault(cell, set()).add(h)
        for p in dev_perts(rs, sub):
            dev_symbols.setdefault(sub, set()).add(p)
            h = resolve(p)
            if h:
                dev_by_cell.setdefault(cell, set()).add(h)
    from ..tasks.legacy import CELL_LINE, dev_union_by_cell

    union = dev_union_by_cell(by_sk)  # the shared legacy-fit carve (DR-029 era): must equal ours, resolved
    for sub, cell in subsets.items():
        want = {resolve(p) for p in union.get(CELL_LINE[sub], set())}
        if None in want or want != dev_by_cell.get(cell, set()):
            raise RuntimeError(f"{cell}: dev carve-out differs from tasks.legacy.dev_union_by_cell (or unresolved)")
    test_comps = {tcomp(h) for h in test_ids}
    dev_comps = {tcomp(h) for c in dev_by_cell.values() for h in c}
    return {"test_ids": test_ids, "test_unresolved": test_unresolved, "test_comps": test_comps,
            "dev_by_cell": dev_by_cell, "dev_comps": dev_comps, "train_by_cell": train_by_cell,
            "dev_symbols": {k: sorted(v) for k, v in dev_symbols.items()}}


def select_g00(root: Path, version: str, cfg: dict[str, Any], tables: dict[tuple[str, str], Any] | None = None,
               tcomp: Callable[[str], str] | None = None, mcomp: dict[str, str] | None = None,
               rows: list[dict[str, Any]] | None = None, resolve: Callable[[str], str | None] | None = None
               ) -> Selection:
    g = cfg["data"]["g00"]
    stores = [tuple(x) for x in g["stores"]]
    tables = tables if tables is not None else load_tables(root, stores)
    tcomp = tcomp or target_components(root)
    if resolve is None:
        from ..data.hgnc import HGNC

        hgnc = HGNC(Path(root) / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
        resolve = lambda s: hgnc.resolve(s).hgnc_id  # noqa: E731
    if rows is None:
        import pandas as pd

        p = Path(root) / "derived" / "panels" / version / "D01" / "legacy_rows.parquet"
        rows = pd.read_parquet(p, columns=["subset", "kind", "pert", "split"]).drop_duplicates() \
            .to_dict("records")
    lp = legacy_partitions(rows, resolve, tcomp, g["subsets"])
    arms: dict[str, list[ArmRef]] = {}
    for key in stores:
        if key in tables:
            arms.update(arms_from_table(key[0], key[1], tables[key]))
    mcomp = mcomp if mcomp is not None else material_components(root)
    d01_test_nodes = {f"D01:{r['subset']}:pert:{r['pert']}" for r in rows if r["split"] == "test"}
    held_material = {mcomp.get(n, n) for n in d01_test_nodes}
    assign: dict[str, str] = {}
    train, dev, excl = [], [], Counter()
    for node in sorted(arms):
        a = arms[node][0]
        if a.modality != "crispri" or len(a.targets) != 1:
            assign[node] = "not_used"
            excl["not_single_crispri"] += 1
            continue
        t, cell = a.targets[0], a.cell_line
        sym = {a.target_symbol_src.upper()}
        if tcomp(t) in lp["test_comps"] or sym & lp["test_unresolved"] or mcomp.get(node, node) in held_material:
            assign[node] = "test"
            continue
        if tcomp(t) in lp["dev_comps"]:
            if t in lp["dev_by_cell"].get(cell, set()):
                assign[node] = "dev"
                dev.append(a)
            else:
                assign[node] = "not_used"
                excl["dev_carveout_target_other_cell_line"] += 1
            continue
        if t in lp["train_by_cell"].get(cell, set()):
            assign[node] = "train"
            train.append(a)
        else:
            assign[node] = "not_used"
            excl["target_not_a_perturbqa_train_perturbation_of_this_cell_line"] += 1
    test_nodes = {n for n, p in assign.items() if p == "test"}
    held = held_material | {mcomp.get(n, n) for n in test_nodes}
    meta = {"n_test_targets": len(lp["test_ids"]), "n_test_unresolved_symbols": len(lp["test_unresolved"]),
            "n_dev_targets": sum(len(v) for v in lp["dev_by_cell"].values()),
            "n_train_targets_by_cell": {k: len(v) for k, v in sorted(lp["train_by_cell"].items())},
            "dev_carveout_symbols": lp["dev_symbols"], "n_d01_test_nodes": len(d01_test_nodes),
            "stores": [list(s) for s in stores], "counts": dict(Counter(assign.values()))}
    return Selection("G00", "PerturbQA train targets of the arm's cell line; no test target of any subset; legacy dev "
                     "carve-out excluded from train (used for early stopping)", assign, train, dev, test_nodes,
                     set(lp["test_comps"]), set(lp["test_unresolved"]),
                     {n for n, c in mcomp.items() if c in held} | d01_test_nodes,
                     dict(arms), dict(excl), meta)


def select(profile: str, root: Path, cfg: dict[str, Any]) -> Selection:
    v = cfg["split_version"]
    if profile == "G02":
        return select_g02(root, v)
    if profile == "G00":
        return select_g00(root, v, cfg)
    raise SystemExit(f"no adapted-C2S selection rule for profile {profile}")
