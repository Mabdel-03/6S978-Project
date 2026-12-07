"""Kim et al. 2021 keratinocyte MPRA (GSE158477) parser and source audit (spec 7.1-7.2, REQ-DATA-001..004).

    parse_source(cfg) -> ParsedSource     (design/count/plasmid/FASTA joins, constructs, families, nulls)
    audit_source(parsed, cfg) -> dict     (inventory assertions + state-mapping rules R1-R4; G1/G3 evidence)

State mapping (verified 1,517/1,517 at plan time and re-verified on every audit):
  R1  the per-motif column `...thresh.max.idx.motif_mut` is nonzero exactly where the combo bit is set;
  R2  the nonzero index of motif i is identical in every state that sets bit i;
  R3  with p_i = idx_i - LEFT_CLIP (420), the observed edits of the single-disruption state lie in
      [p_i - 5, p_i + 5); the double's edits lie in the union of both windows;
  R4  every state's insert is a base permutation of S00 (identical composition within a family).
  -> combo "a,b": a = bit of motifs[0] (motif A), b = bit of motifs[1] (motif B); canonical state = f"{a}{b}".
  `edge_indices` is sorted(p_A, p_B): NEVER use it to orient states (wrong for ~half of the families).

Null mutants (`combos == -1` within `ggr`) are WT inserts scrambled in a window overlapping some other PWM hit;
all their other fields are copied from the preceding 1,1 row, so their motif/index metadata is never read.
"""
from __future__ import annotations

import gzip
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .. import targets as T
from ..contracts import seq_sha
from ..source_manifest import load_source_cfg, source_path

COUNT_COLS = [f"d{d}_b{b}" for d in (0, 3, 6) for b in (1, 2, 3, 4)]
IDX_COL = "sequence-weighted.active.pwm-scores.thresh.max.idx.motif_mut"
VAL_COL = "sequence-weighted.active.pwm-scores.thresh.max.val.motif_mut"


class SourceAuditError(RuntimeError):
    """Ambiguous join, unexpected cardinality or a mapping-rule failure: spec 24.4 STOP condition."""


def private_id(prefix: str, key: str, n: int = 12) -> str:
    """Stable private ID independent of the HMAC secret (never shown to models)."""
    return f"{prefix}_{hashlib.sha256(key.encode()).hexdigest()[:n]}"


@dataclass
class ParsedSource:
    design: pd.DataFrame            # barcode-level design rows (private; all 96,080)
    barcodes: pd.DataFrame          # barcode-level counts keyed by unique_id (+ source_missing)
    constructs: pd.DataFrame        # one row per example_combo_id
    families: pd.DataFrame          # one row per two-motif family (example_id)
    triples: pd.DataFrame           # one row per three-motif family
    nulls: pd.DataFrame             # one row per ggr null-mutant construct
    notes: Dict[str, object] = field(default_factory=dict)


# ----------------------------------------------------------------------------------------- loaders

def load_design(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    first = df.columns[0]
    if first.startswith("Unnamed") or first == "":
        df = df.rename(columns={first: "source_row"})
    else:  # pragma: no cover - pinned bytes have the unnamed index column
        raise SourceAuditError(f"unexpected first design column {first!r}")
    df["source_row"] = df["source_row"].astype(int)
    return df


def load_counts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    key = df.columns[0]
    df = df.rename(columns={key: "count_key"})
    expect = COUNT_COLS + ["plasmid"]
    if list(df.columns[1:]) != expect:
        raise SourceAuditError(f"count columns {list(df.columns[1:])} != {expect}")
    # Blank cells = barcode absent from that sample's count table (the matrix is an outer join of per-sample
    # tables: no explicit 0 occurs anywhere and every column's minimum is 1). Kept as NaN here; the estimator
    # uses 0 and the `<col>_blank` flag is preserved (REQ-DATA-002, decision D-COUNT-BLANK).
    for c in expect:
        blank = df[c] == ""
        v = pd.to_numeric(df[c].where(~blank), errors="raise").astype(float)
        nb = v[~blank]
        if (nb < 1).any() or (~np.isfinite(nb)).any() or (nb != np.round(nb)).any():
            raise SourceAuditError(f"impossible count values in {c}")
        df[c] = v
    return df


def load_plasmid(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["count_key", "plasmid_file"], dtype={"count_key": str})
    df["plasmid_file"] = pd.to_numeric(df["plasmid_file"], errors="raise").astype(float)
    return df


def load_fasta(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    name, buf = None, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    if name in out:
                        raise SourceAuditError(f"duplicate FASTA header {name}")
                    out[name] = "".join(buf)
                name, buf = line[1:], []
            elif line:
                buf.append(line.strip())
    if name is not None:
        out[name] = "".join(buf)
    return out


# ----------------------------------------------------------------------------------------- parsing

def _ints(s: str) -> List[int]:
    return [int(float(x)) for x in s.split(",")] if s else []


def _floats(s: str) -> List[float]:
    return [float(x) for x in s.split(",")] if s else []


def _meta(s: str) -> Dict[str, str]:
    out = {}
    for part in s.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def parse_source(cfg: Optional[dict] = None) -> ParsedSource:
    cfg = cfg or load_source_cfg()
    lay = cfg["oligo_layout"]
    design = load_design(source_path("design", cfg))
    if design["unique_id"].duplicated().any():
        raise SourceAuditError("design unique_id not unique")
    design["prefix"] = design["unique_id"].str.extract(r"^([A-Za-z_]+)")[0]

    # ---- 7.2 oligo/insert slices (every row)
    nn, mp = design["sequence.nn"], design["sequence.mpra"]
    i0, i1 = lay["insert"]
    b0, b1 = lay["barcode"]
    checks = {
        "insert_len": nn.str.len() == lay["insert_len"],
        "insert_alphabet": nn.str.fullmatch(r"[ACGT]+"),
        "oligo_len": mp.str.len() == lay["oligo_len"],
        "left_adapter": mp.str[0:16] == lay["left_adapter"],
        "insert_slice": mp.str[i0:i1] == nn,
        "xhoi": mp.str[176:182] == lay["xhoi"],
        "nhei": mp.str[182:188] == lay["nhei"],
        "right_adapter": mp.str[208:225] == lay["right_adapter"],
        # empty in every ggr row of this deposit (controls carry "0"); never used as DNA (T-DATA-03)
        "mutant_string_empty_ggr": (design["sequence.motif_mut.string"] == "") | (design["prefix"] != "ggr"),
    }
    bad = {k: int((~v.fillna(False)).sum()) for k, v in checks.items()}
    if any(bad.values()):
        raise SourceAuditError(f"oligo layout violations: {bad}")
    design["barcode_seq"] = mp.str[b0:b1]
    design["count_key"] = design["unique_id"] + "|" + design["example_id"]

    # ---- count matrix join (REQ-DATA-001: verify both halves of the compound key)
    counts = load_counts(source_path("counts", cfg))
    if counts["count_key"].duplicated().any():
        raise SourceAuditError("duplicate count keys")
    halves = counts["count_key"].str.split("|", n=1, expand=True)
    if halves.shape[1] != 2 or halves[1].isna().any():
        raise SourceAuditError("count key without '|'")
    counts["uid"], counts["eid"] = halves[0], halves[1]
    d_eid = dict(zip(design["unique_id"], design["example_id"]))
    unknown = counts.loc[~counts["uid"].isin(d_eid), "uid"]
    if len(unknown):
        raise SourceAuditError(f"{len(unknown)} count rows have no design row, e.g. {unknown.iloc[0]}")
    conflict = counts[counts["eid"] != counts["uid"].map(d_eid)]
    if len(conflict):
        raise SourceAuditError(f"{len(conflict)} count keys carry a conflicting example_id")

    # ---- plasmid file == matrix plasmid column (REQ-DATA-003)
    plas = load_plasmid(source_path("plasmid", cfg))
    if plas["count_key"].duplicated().any():
        raise SourceAuditError("duplicate plasmid keys")
    # The standalone file lists exactly the barcodes with >= 1 plasmid read: its keys == matrix rows with a
    # non-blank plasmid cell, values identical.
    mrg = counts[["count_key", "plasmid"]].merge(plas, on="count_key", how="outer", indicator=True)
    if (mrg["_merge"] == "right_only").any():
        raise SourceAuditError("plasmid file has keys absent from the count matrix")
    left = mrg[mrg["_merge"] == "left_only"]
    if left["plasmid"].notna().any():
        raise SourceAuditError("count-matrix plasmid values missing from the plasmid file")
    both = mrg[mrg["_merge"] == "both"]
    if (both["plasmid"] != both["plasmid_file"]).any():
        raise SourceAuditError("plasmid file values disagree with the count-matrix plasmid column")

    # ---- FASTA == design oligos (REQ-DATA-003)
    fa = load_fasta(source_path("fasta", cfg))
    if len(fa) != len(design):
        raise SourceAuditError(f"FASTA has {len(fa)} records for {len(design)} design rows")
    fa_seq = design["count_key"].map(fa)
    if fa_seq.isna().any() or (fa_seq != design["sequence.mpra"]).any():
        raise SourceAuditError("FASTA records disagree with design sequence.mpra")

    # ---- barcode-level count table (absent rows kept distinct from observed zeros: REQ-DATA-002)
    bc = design[["unique_id", "example_id", "example_combo_id", "count_key", "prefix", "source_row",
                 "barcode_seq"]].merge(counts[["count_key"] + COUNT_COLS + ["plasmid"]], on="count_key", how="left")
    bc["source_missing"] = ~bc["count_key"].isin(set(counts["count_key"]))   # no count row at all
    for c in COUNT_COLS + ["plasmid"]:
        bc[c + "_blank"] = bc[c].isna() & ~bc["source_missing"]               # row present, cell blank
        bc[c + "_used"] = bc[c].fillna(0.0)          # estimator value: absent row / blank cell = 0 (flagged)
    bc["barcode_index"] = bc["unique_id"].str.extract(r"barcode-(\d+)$")[0].astype(int)

    # ---- constructs (one per example_combo_id); every barcode row of a construct has one insert (T-DATA-04)
    g = design.groupby("example_combo_id", sort=True)
    nuniq = g["sequence.nn"].nunique()
    if (nuniq != 1).any():
        raise SourceAuditError(f"{int((nuniq != 1).sum())} constructs map to >1 insert across barcodes")
    first = g.first()
    cons = pd.DataFrame({
        "source_combo_key": first.index,
        "source_example_id": first["example_id"].values,
        "prefix": first["prefix"].values,
        "combos": first["combos"].values,
        "motifs_field": first["motifs"].values,
        "idx_field": first[IDX_COL].values,
        "val_field": first[VAL_COL].values,
        "edge_indices": first["edge_indices"].values,
        "example_metadata": first["example_metadata"].values,
        "insert_dna": first["sequence.nn"].values,
        "n_barcodes": g.size().values,
        "n_barcodes_counted": bc.groupby("example_combo_id")["source_missing"].apply(lambda s: int((~s).sum()))
                                .reindex(first.index).values,
    })
    cons["construct_id"] = [private_id("c", k) for k in cons["source_combo_key"]]
    cons["insert_sha256"] = [seq_sha(s) for s in cons["insert_dna"]]
    nbits = cons["combos"].str.count(",") + 1
    is_ggr = cons["prefix"] == "ggr"
    cons["construct_kind"] = np.where(~is_ggr, "control",
                                      np.where(cons["combos"] == "-1", "null_mutant",
                                               np.where(nbits == 2, "pair_state",
                                                        np.where(nbits == 3, "triple_state", "other"))))
    cons["control_type"] = np.where(~is_ggr, cons["prefix"], None)
    cons["canonical_state"] = np.where(cons["construct_kind"] == "pair_state",
                                       cons["combos"].str.replace(",", "", regex=False), None)
    cons["triple_state"] = np.where(cons["construct_kind"] == "triple_state",
                                    cons["combos"].str.replace(",", "", regex=False), None)
    cons["family_key"] = np.where(cons["construct_kind"].isin(["pair_state", "triple_state", "null_mutant"]),
                                  cons["source_example_id"], None)
    bc = bc.merge(cons[["source_combo_key", "construct_id", "construct_kind"]],
                  left_on="example_combo_id", right_on="source_combo_key", how="left").drop(columns="source_combo_key")

    families, fam_notes = _pair_families(cons, cfg)
    triples = _triple_families(cons, cfg)
    nulls = _null_mutants(cons, families, triples, cfg)
    fam_id = dict(zip(families["source_example_id"], families["family_id"]))
    trip_id = dict(zip(triples["source_example_id"], triples["family_id"]))
    cons["family_id"] = [fam_id.get(k) if kind in ("pair_state",) else
                         (trip_id.get(k) if kind == "triple_state" else
                          (fam_id.get(k) or trip_id.get(k) if kind == "null_mutant" else None))
                         for k, kind in zip(cons["source_example_id"], cons["construct_kind"])]
    return ParsedSource(design=design, barcodes=bc, constructs=cons, families=families, triples=triples,
                        nulls=nulls, notes={"plasmid_rows": int(len(plas)), "count_rows": int(len(counts)),
                                            "fasta_records": len(fa), **fam_notes})


def _pair_families(cons: pd.DataFrame, cfg: dict) -> Tuple[pd.DataFrame, Dict[str, object]]:
    sm = cfg["state_mapping"]
    clip, half = int(sm["left_clip"]), int(sm["window_half"])
    pairs = cons[cons["construct_kind"] == "pair_state"]
    rows = []
    rule_fail: Dict[str, List[str]] = {"R1": [], "R2": [], "R3": [], "R4": [], "edge_indices": [], "states": [],
                                       "motifs": []}
    for eid, grp in pairs.groupby("source_example_id", sort=True):
        st = dict(zip(grp["canonical_state"], grp.index))
        if sorted(st) != sorted(T.STATES) or len(grp) != 4:
            rule_fail["states"].append(eid)
            continue
        r = {s: grp.loc[st[s]] for s in T.STATES}
        motifs = {s: r[s]["motifs_field"] for s in T.STATES}
        if len(set(motifs.values())) != 1:
            rule_fail["motifs"].append(eid)
        mlist = motifs["00"].split(",")
        idx = {s: _ints(r[s]["idx_field"]) for s in T.STATES}
        bits = {s: [int(x) for x in r[s]["combos"].split(",")] for s in T.STATES}
        # R1: idx nonzero exactly where the bit is set
        if any((idx[s][i] != 0) != (bits[s][i] == 1) for s in T.STATES for i in range(2)):
            rule_fail["R1"].append(eid)
            continue
        # R2: identical nonzero index across states that set the bit
        if idx["10"][0] != idx["11"][0] or idx["01"][1] != idx["11"][1]:
            rule_fail["R2"].append(eid)
            continue
        p_a, p_b = idx["10"][0] - clip, idx["01"][1] - clip
        seq = {s: r[s]["insert_dna"] for s in T.STATES}
        d10 = T.diff_positions(seq["00"], seq["10"])
        d01 = T.diff_positions(seq["00"], seq["01"])
        d11 = T.diff_positions(seq["00"], seq["11"])
        win_a, win_b = (p_a - half, p_a + half), (p_b - half, p_b + half)
        in_a = all(win_a[0] <= i < win_a[1] for i in d10)
        in_b = all(win_b[0] <= i < win_b[1] for i in d01)
        in_ab = all(win_a[0] <= i < win_a[1] or win_b[0] <= i < win_b[1] for i in d11)
        if not (in_a and in_b and in_ab):
            rule_fail["R3"].append(eid)
        if not all(T.is_permutation(seq["00"], seq[s]) for s in T.STATES):
            rule_fail["R4"].append(eid)
        edges = _floats(r["00"]["edge_indices"])
        if sorted(edges) != sorted([float(p_a), float(p_b)]):
            rule_fail["edge_indices"].append(eid)
        status, reasons, diffs = T.factorial_audit(seq["00"], seq["10"], seq["01"], seq["11"])
        md = _meta(r["00"]["example_metadata"])
        distinct = len(set(seq.values()))
        rows.append({
            "family_id": private_id("f", eid), "source_example_id": eid, "family_kind": "pair",
            "motif_a": mlist[0], "motif_b": mlist[1], "label_ordered": f"{mlist[0]},{mlist[1]}",
            "pair_key": "|".join(sorted(mlist)),
            **{f"construct_{s}": r[s]["construct_id"] for s in T.STATES},
            **{f"insert_{s}": seq[s] for s in T.STATES},
            "pos_a": p_a, "pos_b": p_b, "win_a_start": win_a[0], "win_a_end": win_a[1],
            "win_b_start": win_b[0], "win_b_end": win_b[1],
            "n_diff_10": len(d10), "n_diff_01": len(d01), "n_diff_11": len(d11),
            "d11_outside_union": int(not in_ab),
            "cross_window_moves": T.window_cross_count(seq["00"], seq["11"], win_a, win_b)
            if not (win_a[1] > win_b[0] and win_b[1] > win_a[0]) else -1,
            "region": md.get("region"), "active": md.get("active"), "features": md.get("features"),
            "genome_build": "hg19",
            "factorial_status": status, "audit_reasons": ";".join(reasons),
            "n_distinct_inserts": distinct, "identity_control": distinct < 4,
            "identical_states": ";".join(f"{a}={b}" for i, a in enumerate(T.STATES) for b in T.STATES[i + 1:]
                                         if seq[a] == seq[b]),
            "overlapping_windows": bool(win_a[1] > win_b[0] and win_b[1] > win_a[0]),
            "gc_fraction": (seq["00"].count("G") + seq["00"].count("C")) / len(seq["00"]),
            "spacing": abs(p_a - p_b),
        })
    fam = pd.DataFrame(rows)
    notes = {f"rule_fail_{k}": len(v) for k, v in rule_fail.items()}
    notes["rule_fail_examples"] = {k: v[:3] for k, v in rule_fail.items() if v}
    return fam, notes


def _triple_families(cons: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    trip = cons[cons["construct_kind"] == "triple_state"]
    rows = []
    for eid, grp in trip.groupby("source_example_id", sort=True):
        states = sorted(grp["triple_state"])
        rows.append({"family_id": private_id("t", eid), "source_example_id": eid, "family_kind": "triple",
                     "motifs": grp["motifs_field"].iloc[0], "n_states": len(grp),
                     "complete": states == sorted(f"{a}{b}{c}" for a in "01" for b in "01" for c in "01"),
                     "region": _meta(grp["example_metadata"].iloc[0]).get("region"),
                     "features": _meta(grp["example_metadata"].iloc[0]).get("features"),
                     "construct_ids": ";".join(grp.sort_values("triple_state")["construct_id"]),
                     "insert_000": grp.loc[grp["triple_state"] == "000", "insert_dna"].iloc[0]
                     if (grp["triple_state"] == "000").any() else None})
    return pd.DataFrame(rows)


def _null_mutants(cons: pd.DataFrame, fam: pd.DataFrame, trip: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Null-mutant controls: their own edit window from the observed diff vs the family WT; inherited motif/index
    metadata is never used."""
    nul = cons[cons["construct_kind"] == "null_mutant"]
    wt = dict(zip(fam["source_example_id"], fam["insert_00"]))
    wt.update({k: v for k, v in zip(trip["source_example_id"], trip["insert_000"]) if v})
    win = {r.source_example_id: ((r.win_a_start, r.win_a_end), (r.win_b_start, r.win_b_end))
           for r in fam.itertuples()}
    rows = []
    for r in nul.itertuples():
        w = wt.get(r.source_example_id)
        if w is None:
            rows.append({"construct_id": r.construct_id, "source_example_id": r.source_example_id,
                         "parent_kind": "orphan", "n_diff": None, "diff_start": None, "diff_end": None,
                         "touches_target_window": None, "identical_to_wt": None, "permutation_of_wt": None})
            continue
        d = T.diff_positions(w, r.insert_dna)
        sp = T.span(d)
        parent = "pair" if r.source_example_id in win else "triple"
        touches = None
        if parent == "pair" and sp is not None:
            (a0, a1), (b0, b1) = win[r.source_example_id]
            touches = bool(sp[0] < a1 and a0 < sp[1]) or bool(sp[0] < b1 and b0 < sp[1])
        rows.append({"construct_id": r.construct_id, "source_example_id": r.source_example_id,
                     "parent_kind": parent, "n_diff": len(d), "diff_start": sp[0] if sp else None,
                     "diff_end": sp[1] if sp else None, "touches_target_window": touches,
                     "identical_to_wt": len(d) == 0, "permutation_of_wt": T.is_permutation(w, r.insert_dna)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- audit

def audit_source(ps: ParsedSource, cfg: Optional[dict] = None) -> dict:
    """Recompute the pinned inventory and mapping rules. Raises SourceAuditError on any mismatch."""
    cfg = cfg or load_source_cfg()
    inv = cfg["inventory"]
    fam, cons = ps.families, ps.constructs
    ggr_cons = cons[cons["prefix"] == "ggr"]
    got = {
        "design_rows": int(len(ps.design)),
        "count_rows": int(ps.notes["count_rows"]),
        "ggr_rows": int((ps.design["prefix"] == "ggr").sum()),
        "ggr_constructs": int(len(ggr_cons)),
        "pair_families": int(len(fam)),
        "pair_state_sequences": int(4 * len(fam)),
        "pair_labels": int(fam["label_ordered"].nunique()),
        "pair_motifs": int(len(set(fam["motif_a"]) | set(fam["motif_b"]))),
        "pair_wt_unique_inserts": int(fam["insert_00"].nunique()),
        "pair_parent_regions": int(fam["region"].nunique()),
        "triple_families": int(ps.triples["complete"].sum()) if len(ps.triples) else 0,
        "null_mutants": int((cons["construct_kind"] == "null_mutant").sum()),
        "identity_controls": int(fam["identity_control"].sum()),
        "overlapping_window_families": int(fam["overlapping_windows"].sum()),
        "strict_factorial_families": int((fam["factorial_status"] == "strict_nucleotide_factorial").sum()),
        "barcodes_per_construct": int(ggr_cons["n_barcodes"].mode().iloc[0]),
    }
    mism = {k: (got[k], inv[k]) for k in inv if got.get(k) != inv[k]}
    rule_counts = {k: v for k, v in ps.notes.items() if k.startswith("rule_fail_") and k != "rule_fail_examples"}
    rule_bad = {k: v for k, v in rule_counts.items() if v}
    nb = ggr_cons["n_barcodes"]
    extra = {
        "pair_labels_canonical_unordered": int(fam["pair_key"].nunique()),
        "families_per_label_min": int(fam.groupby("label_ordered").size().min()),
        "families_per_label_max": int(fam.groupby("label_ordered").size().max()),
        "ggr_constructs_with_10_barcodes": int((nb == 10).sum()),
        "design_rows_without_count_row": int(ps.barcodes["source_missing"].sum()),
        "pair_rows_without_count_row": int(ps.barcodes.loc[ps.barcodes["construct_kind"] == "pair_state",
                                                           "source_missing"].sum()),
        "factorial_status_counts": fam["factorial_status"].value_counts().to_dict(),
        "factorial_reason_counts": _reason_counts(fam["audit_reasons"]),
        "d11_outside_window_union": int(fam["d11_outside_union"].sum()),
        "families_with_cross_window_moves": int((fam["cross_window_moves"] > 0).sum()),
        "four_distinct_inserts": int((fam["n_distinct_inserts"] == 4).sum()),
        "identity_control_states": fam.loc[fam["identity_control"], "identical_states"].tolist(),
        "null_parent_kind": ps.nulls["parent_kind"].value_counts().to_dict(),
        "null_touching_target_window": int((ps.nulls["touches_target_window"] == True).sum()),  # noqa: E712
        "null_clean_off_target": int((ps.nulls["touches_target_window"] == False).sum()),  # noqa: E712
        "null_identical_to_wt": int((ps.nulls["identical_to_wt"] == True).sum()),  # noqa: E712
        "construct_kind_counts": cons["construct_kind"].value_counts().to_dict(),
        "control_type_counts": cons.loc[cons["construct_kind"] == "control", "control_type"].value_counts().to_dict(),
        "fasta_records": ps.notes["fasta_records"],
        "plasmid_rows": ps.notes["plasmid_rows"],
    }
    status = "pass" if not mism and not rule_bad else "fail"
    rec = {"schema_version": "regmech.source_audit.v1", "gate_id": "G1", "status": status,
           "inventory": got, "inventory_mismatch": mism, "mapping_rule_failures": rule_counts,
           "mapping_rule_examples": ps.notes.get("rule_fail_examples", {}), "extra": extra,
           "g3": {"gate_id": "G3", "status": "unsupported_by_source",
                  "strict_factorial_families": got["strict_factorial_families"], "pair_families": got["pair_families"],
                  "reason": "S11 is an independent joint scramble of both windows; exact-edit union consistency fails "
                            "for every family (REQ-SCI-001). Block strict-edit epistasis claims; descriptive panel "
                            "prediction continues."}}
    if status != "pass":
        raise SourceAuditError(f"source audit failed: inventory {mism}; rules {rule_bad}")
    return rec


def _reason_counts(col: pd.Series) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for s in col:
        for r in (s.split(";") if s else []):
            out[r] = out.get(r, 0) + 1
    return out


# ----------------------------------------------------------------------------------------- curated output

def build_id(manifest_sha: str) -> str:
    return f"kim2021_v1_{manifest_sha[:10]}"


def write_curated(ps: ParsedSource, audit: dict, out_dir: Path) -> Dict[str, str]:
    """Persist the private curated tables (parquet) + the G1/G3 audit record. Returns {name: path}."""
    import json
    out_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, str] = {}
    cons = ps.constructs.copy()
    tables = {
        "constructs": cons,
        "families": ps.families,
        "triples": ps.triples,
        "nulls": ps.nulls,
        "barcodes": ps.barcodes.drop(columns=["count_key"]),
    }
    for name, df in tables.items():
        p = out_dir / f"{name}.parquet"
        df.to_parquet(p, index=False)
        out[name] = str(p)
    p = out_dir / "source_audit.json"
    p.write_text(json.dumps(audit, indent=2, sort_keys=True, default=str) + "\n")
    out["source_audit"] = str(p)
    return out
