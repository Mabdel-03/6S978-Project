"""Phase X (gate GX) inventories of the extended sources D08-D11 (plan "Phase X"; DR-022).

Read-only and outcome-blind: only design metadata and counts are read (cell identities, guide calls, sample,
plate, drug, dose, cell line, cell counts; matrix headers and integrality). No expression contrast is ever
computed here, and nothing here writes under ``raw/<source>``; outputs go to ``raw/_inspect/<ID>/``.

Tahoe-100M (D11) subset selection is a deterministic function of design metadata only (``tahoe_select``), frozen in
``configs/acquisition.yaml`` / ``configs/selections/D11_tahoe_subset.yaml`` before any expression file is read.
"""

from __future__ import annotations

import gzip
import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .sources import USER_AGENT

TAHOE_REPO = "tahoebio/Tahoe-100M"
VEHICLE = "DMSO_TF"


# ------------------------------------------------------------------------------------------- remote parquet footers
class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests (our User-Agent, no credentials).
    The last ``tail`` bytes are fetched once, so a parquet footer read costs one request."""

    def __init__(self, url: str, size: int, client, tail: int = 1 << 16):
        super().__init__()
        self.url, self.size, self.c, self.pos = url, int(size), client, 0
        self.n_requests = 0
        t0 = max(0, self.size - tail)
        self._tail_start, self._tail = t0, self._get(t0, self.size - 1)

    def _get(self, a: int, b: int) -> bytes:
        r = self.c.get(self.url, headers={"range": f"bytes={a}-{b}"})
        r.raise_for_status()
        self.n_requests += 1
        if r.status_code != 206 and len(r.content) != b - a + 1:
            raise IOError(f"{self.url}: server ignored the range request")
        return r.content

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n)
        if self.pos >= self._tail_start:
            b = self._tail[self.pos - self._tail_start:end - self._tail_start]
        else:
            b = self._get(self.pos, end - 1)
        self.pos += len(b)
        return b

    def readinto(self, buf) -> int:
        d = self.read(len(buf))
        buf[:len(d)] = d
        return len(d)


def footer_design(pf_metadata, columns: Iterable[str] = ("plate",)) -> dict[str, Any]:
    """Per-file design summary from parquet row-group statistics only (no data pages are read)."""
    md = pf_metadata
    names = [md.schema.column(j).path for j in range(md.num_columns)]
    idx = {c: names.index(c) for c in columns if c in names}
    out: dict[str, Any] = {"n_rows": md.num_rows, "n_row_groups": md.num_row_groups,
                           "columns": names, "stats_complete": True}
    for c, j in idx.items():
        vals: Counter = Counter()
        mixed = 0
        for i in range(md.num_row_groups):
            rg = md.row_group(i)
            st = rg.column(j).statistics
            if st is None or not st.has_min_max:
                out["stats_complete"] = False
                continue
            if st.min != st.max:
                mixed += 1
                vals[f"{st.min}..{st.max}"] += rg.num_rows
            else:
                vals[str(st.min)] += rg.num_rows
        out[c] = dict(sorted(vals.items()))
        out[f"{c}_mixed_row_groups"] = mixed
    return out


def scan_hf_parquet_footers(repo: str, revision: str, files: dict[str, int], workers: int = 4,
                            client=None, endpoint: str = "https://huggingface.co",
                            columns: Iterable[str] = ("plate",)) -> dict[str, dict[str, Any]]:
    """Footer-only design scan of remote parquet files at a pinned revision: {path: footer_design(...)}."""
    import httpx
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor

    own = client is None
    if own:
        client = httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120.0, connect=30.0),
                              headers={"user-agent": USER_AGENT})

    def one(item: tuple[str, int]) -> tuple[str, dict[str, Any]]:
        fn, size = item
        url = f"{endpoint}/datasets/{repo}/resolve/{revision}/{fn}"
        for attempt in range(6):
            try:
                f = HttpRangeFile(url, size, client)
                d = footer_design(pq.ParquetFile(f).metadata, columns)
                d["n_requests"] = f.n_requests
                return fn, d
            except Exception as e:  # noqa: BLE001 - transient network errors are retried
                if attempt == 5:
                    raise RuntimeError(f"{fn}: footer scan failed: {type(e).__name__}: {e}") from e
                import time

                time.sleep(min(60, 3 * 2 ** attempt))
        raise AssertionError

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            return dict(ex.map(one, sorted(files.items())))
    finally:
        if own:
            client.close()


# ------------------------------------------------------------------------------------------- Tahoe design audit
_DOSE_RE = re.compile(r"\(\s*'(?P<drug>.*?)'\s*,\s*(?P<conc>[-+0-9.eE]+)\s*,\s*'(?P<unit>[^']*)'\s*\)")


def parse_drugname_drugconc(s: str) -> list[tuple[str, float, str]]:
    """Tahoe ``drugname_drugconc`` (e.g. "[('8-Hydroxyquinoline',0.05,'uM')]") -> [(drug, conc, unit)]."""
    return [(m.group("drug"), float(m.group("conc")), m.group("unit")) for m in _DOSE_RE.finditer(str(s))]


def parse_targets(v: Any) -> list[str]:
    """Tahoe ``targets`` -> list of symbols (accepts list/array, or a string list / comma-separated string)."""
    if v is None:
        return []
    if hasattr(v, "tolist") and not isinstance(v, str):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        items = [str(x) for x in v]
    else:
        s = str(v).strip()
        if s in ("", "nan", "None", "[]"):
            return []
        s = s.strip("[]")
        items = re.split(r"[,;|]", s)
    out = []
    for x in items:
        x = x.strip().strip("'\"").strip()
        if x and x.lower() not in ("nan", "none", "unknown", "n/a", "na", "-"):
            out.append(x)
    return sorted(set(out))


def tahoe_arms(sample_meta, obs_counts):
    """Join per-sample design (plate, drug, dose) with per-(sample, cell line) cell counts.

    ``obs_counts`` has columns sample, cell_line_id, n_cells (from obs_metadata design columns only)."""
    import pandas as pd

    sm = sample_meta.copy()
    parsed = sm["drugname_drugconc"].map(parse_drugname_drugconc)
    sm["n_components"] = parsed.map(len)
    sm["dose"] = parsed.map(lambda p: p[0][1] if len(p) == 1 else None)
    sm["dose_unit"] = parsed.map(lambda p: p[0][2] if len(p) == 1 else None)
    sm["drug"] = sm["drug"].str.strip()  # 'Erdafitinib ' / 'Selinexor ' carry a trailing space in sample_metadata
    sm["is_vehicle"] = sm["drug"] == VEHICLE
    arms = obs_counts.merge(sm[["sample", "plate", "drug", "dose", "dose_unit", "n_components", "is_vehicle"]],
                            on="sample", how="left", validate="many_to_one")
    if arms["plate"].isna().any():
        raise ValueError(f"{int(arms['plate'].isna().sum())} obs rows have a sample absent from sample_metadata")
    return sm, pd.DataFrame(arms)


def _natural(p: str) -> tuple:
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(p)))


def tahoe_blocks(sm, min_drugs: int = 50) -> dict[str, list[str]]:
    """Dose-series blocks from the design alone. A drug's series signature is, for each dose in ascending
    order, the sorted plates carrying it at that dose. Signatures shared by >= ``min_drugs`` drugs define the
    main layouts; a block is the union of the plates of one such signature (id = its plates joined by '+')."""
    t = sm[~sm["is_vehicle"]]
    doses = sorted({float(x) for x in t["dose"].dropna()})
    sig = {}
    for drug, d in t.groupby("drug"):
        sig[drug] = tuple(tuple(sorted(set(d.loc[d["dose"] == x, "plate"]), key=_natural)) for x in doses)
    cnt = Counter(sig.values())
    blocks = {}
    for s_, n in cnt.items():
        if n >= min_drugs and all(len(x) >= 1 for x in s_):
            plates = sorted({p for x in s_ for p in x}, key=_natural)
            blocks["+".join(plates)] = plates
    return dict(sorted(blocks.items(), key=lambda kv: _natural(kv[1][0])))


def tahoe_select(sm, arms, drug_targets: dict[str, list[str]], d02_hgnc: set[str], resolve,
                 min_p10_drugs: int = 30, max_blocks: int = 2, min_cells: int = 50) -> dict[str, Any]:
    """Deterministic, outcome-blind subset rule R-D11-1 (frozen in DR-022 before any expression file is read).

    1. P10-eligible drug: the Tahoe ``targets`` list has exactly one symbol, it resolves to an HGNC id
       (approved / unique previous / unique alias) and that id is a QC-passing D02 CRISPRi target
       (K562 essential, K562 GWPS or RPE1).
    2. Units are whole dose-series blocks (``tahoe_blocks``): every plate of a block is kept with all of its
       wells, including its vehicle (DMSO_TF) wells. A drug is series-complete in a block iff each of its doses
       sits on a block plate that carries >= 1 vehicle well.
    3. Blocks are ranked by (series-complete P10-eligible drugs desc, their distinct HGNC targets desc, first
       plate in natural order asc) and taken in that order until >= ``min_p10_drugs`` (2x the P10 15-pair
       threshold, a margin for the ChEMBL audit) or ``max_blocks`` blocks are selected.
    Only design columns enter. Cells per arm are reported (``min_cells``) and never used to choose."""
    elig: dict[str, str] = {}
    unresolved: dict[str, str] = {}
    for drug, tg in sorted(drug_targets.items()):
        if len(tg) != 1:
            continue
        r = resolve(tg[0])
        if r is None:
            unresolved[drug] = tg[0]
            continue
        if r in d02_hgnc:
            elig[drug] = r
    blocks = tahoe_blocks(sm)
    veh_plates = set(sm.loc[sm["is_vehicle"], "plate"])
    t = sm[~sm["is_vehicle"] & (sm["n_components"] == 1)]
    doses = sorted({float(x) for x in t["dose"].dropna()})
    stats = []
    for bid, plates in blocks.items():
        ps = set(plates) & veh_plates
        tb = t[t["plate"].isin(ps)]
        complete = sorted(d for d, g in tb.groupby("drug") if {float(x) for x in g["dose"]} == set(doses))
        e = [d for d in complete if d in elig]
        stats.append({"block": bid, "plates": plates, "vehicle_wells": int(sm.loc[sm["is_vehicle"] & sm["plate"].isin(plates)].shape[0]),
                      "series_complete_drugs": len(complete), "p10_eligible_complete": len(e),
                      "p10_distinct_targets": len({elig[d] for d in e}), "p10_drugs": e})
    ranked = sorted(stats, key=lambda r: (-r["p10_eligible_complete"], -r["p10_distinct_targets"],
                                          _natural(r["plates"][0])))
    chosen, n_e = [], 0
    for r in ranked:
        if n_e >= min_p10_drugs or len(chosen) >= max_blocks:
            break
        chosen.append(r)
        n_e += r["p10_eligible_complete"]
    plates = sorted({p for r in chosen for p in r["plates"]}, key=_natural)
    sel = arms[arms["plate"].isin(plates)]
    treated = sel[~sel["is_vehicle"]]
    per_arm = treated.groupby(["drug", "dose", "cell_line_id"])["n_cells"].sum()
    p10 = sorted({d for r in chosen for d in r["p10_drugs"]})
    return {"rule": "R-D11-1", "params": {"min_p10_drugs": min_p10_drugs, "max_blocks": max_blocks,
                                          "block_min_drugs": 50},
            "p10_eligible_drugs": dict(sorted(elig.items())),
            "single_target_unresolved": dict(sorted(unresolved.items())),
            "blocks": stats, "ranking": [r["block"] for r in ranked], "chosen_blocks": [r["block"] for r in chosen],
            "plates": plates, "p10_drugs_selected": p10,
            "p10_distinct_targets_selected": len({elig[d] for d in p10}),
            "selected_cells": int(sel["n_cells"].sum()),
            "selected_vehicle_cells": int(sel.loc[sel["is_vehicle"], "n_cells"].sum()),
            "selected_drugs": int(treated["drug"].nunique()),
            "selected_cell_lines": int(sel["cell_line_id"].nunique()),
            "arms_ge_min_cells": int((per_arm >= min_cells).sum()), "arms_total": int(len(per_arm)),
            "min_cells_reported": min_cells}


def d02_targets(root: Path) -> dict[str, dict[str, set]]:
    """HGNC ids of D02 CRISPRi targets per screen file, from the canonical constructs tables (all / QC-passing)."""
    import pandas as pd

    out = {}
    for p in sorted((root / "canonical" / "D02" / "_tables").glob("*.constructs.parquet")):
        c = pd.read_parquet(p, columns=["is_control", "hgnc_id", "qc_pass"])
        c = c[~c["is_control"] & c["hgnc_id"].notna()]
        out[p.name.split(".")[0]] = {"all": set(c["hgnc_id"]), "qc_pass": set(c.loc[c["qc_pass"], "hgnc_id"])}
    if not out:
        raise FileNotFoundError("no D02 constructs tables under canonical/D02/_tables")
    return out


TAHOE_REVISION = "349e2a55f5538a3e73b32a06c6bdd8e9e87011e8"


def file_plates(fdesign: dict[str, Any]) -> set[str]:
    """Plates a data file touches, from row-group stats ('plateA..plateB' = a row group spanning two plates)."""
    return {p for k in fdesign["plate"] for p in k.split("..")}


def file_plate_summary(fz: dict[str, Any]) -> dict[str, Any]:
    per: dict[str, dict[str, int]] = {}
    for fn, d in fz["files"].items():
        for p in file_plates(d):
            e = per.setdefault(p, {"files": 0, "bytes": 0})
            e["files"] += 1
            e["bytes"] += d["bytes"]
    return {"n_files": len(fz["files"]), "rows": sum(d["n_rows"] for d in fz["files"].values()),
            "bytes": sum(d["bytes"] for d in fz["files"].values()),
            "boundary_files": sum(1 for d in fz["files"].values() if len(file_plates(d)) > 1),
            "per_plate_files_touching": dict(sorted(per.items(), key=lambda kv: _natural(kv[0])))}


def select_files(fz: dict[str, Any], plates: Iterable[str]) -> tuple[list[str], int, int]:
    """Every data file touching a selected plate (whole files: the LFS sha256 covers whole files only).
    Returns (files, rows in row groups wholly on selected plates, rows in row groups touching other plates)."""
    ps = set(plates)
    chosen, rs, ro = [], 0, 0
    for fn, d in sorted(fz["files"].items()):
        if not (file_plates(d) & ps):
            continue
        chosen.append(fn)
        for k, n in d["plate"].items():
            if set(k.split("..")) <= ps:
                rs += n
            else:
                ro += n
    return chosen, rs, ro


# Design columns of obs_metadata that may be read. Everything else (S_score, G2M_score, phase, gene/tscp/mread
# counts, pcnt_mito) is expression-derived QC and never enters the audit or the selection.
TAHOE_OBS_DESIGN = ["plate", "sample", "drug", "cell_line", "cell_name", "pass_filter"]


def run_d11_audit(root: Path, hgnc_path: Path | None = None, footers: Path | None = None) -> dict[str, Any]:
    import pandas as pd
    import pyarrow.parquet as pq

    from .hgnc import HGNC

    meta = root / "raw" / "D11" / "tahoe_metadata" / "metadata"
    out = root / "raw" / "_inspect" / "D11"
    out.mkdir(parents=True, exist_ok=True)
    sm0 = pd.read_parquet(meta / "sample_metadata.parquet",
                          columns=["sample", "plate", "drug", "drugname_drugconc"])
    dm = pd.read_parquet(meta / "drug_metadata.parquet", columns=["drug", "targets", "moa-broad", "moa-fine",
                                                                  "pubchem_cid"])
    cl = pd.read_parquet(meta / "cell_line_metadata.parquet", columns=["cell_name", "Cell_ID_Cellosaur", "Organ"])
    t = pq.read_table(meta / "obs_metadata.parquet", columns=TAHOE_OBS_DESIGN)
    n_obs = t.num_rows
    pf = t.group_by(["sample", "cell_line", "pass_filter"]).aggregate([("plate", "count")]).to_pandas()
    pf = pf.rename(columns={"plate_count": "n_cells", "cell_line": "cell_line_id"})
    full = pf[pf["pass_filter"] == "full"].drop(columns="pass_filter")
    sm, arms = tahoe_arms(sm0, full)
    # ---- design tables
    plates = []
    for p, d in sm.groupby("plate"):
        a = arms[arms["plate"] == p]
        plates.append({"plate": p, "wells": len(d), "vehicle_wells": int(d["is_vehicle"].sum()),
                       "drugs": int(d.loc[~d["is_vehicle"], "drug"].nunique()),
                       "doses": sorted({float(x) for x in d.loc[~d["is_vehicle"], "dose"].dropna()}),
                       "cells_full": int(a["n_cells"].sum()), "vehicle_cells_full": int(a.loc[a["is_vehicle"], "n_cells"].sum()),
                       "cell_lines": int(a["cell_line_id"].nunique())})
    treated = sm[~sm["is_vehicle"]]
    drug_plates = treated.groupby("drug")["plate"].nunique()
    drug_doses = treated.groupby("drug")["dose"].nunique()
    drug_wells = treated.groupby("drug").size()
    dose_units = sorted(set(sm["dose_unit"].dropna()))
    per_arm = arms[~arms["is_vehicle"]].groupby(["drug", "dose", "cell_line_id"])["n_cells"].sum()
    veh_arm = arms[arms["is_vehicle"]].groupby(["plate", "cell_line_id"])["n_cells"].sum()
    # ---- targets
    hg = HGNC(hgnc_path or (root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt"))

    def resolve(sym: str) -> str | None:
        r = hg.resolve(sym)
        return r.hgnc_id if r.how in ("approved", "previous", "alias") else None

    dt = {r.drug: parse_targets(r.targets) for r in dm.itertuples()}
    n_t = Counter(len(v) for v in dt.values())
    d02 = d02_targets(root)
    k562 = set().union(*(v["qc_pass"] for k, v in d02.items() if k.startswith("K562")))
    rpe1 = set().union(*(v["qc_pass"] for k, v in d02.items() if k.startswith("rpe1")))
    d02_any = k562 | rpe1
    singles = {d: v[0] for d, v in dt.items() if len(v) == 1}
    single_hgnc = {d: resolve(s) for d, s in singles.items()}
    overlap = {"single_target_drugs": len(singles),
               "single_target_resolved": sum(1 for v in single_hgnc.values() if v),
               "single_target_in_D02_K562_qc": sum(1 for v in single_hgnc.values() if v in k562),
               "single_target_in_D02_RPE1_qc": sum(1 for v in single_hgnc.values() if v in rpe1),
               "single_target_in_D02_any_qc": sum(1 for v in single_hgnc.values() if v in d02_any),
               "distinct_single_targets_in_D02_any_qc": len({v for v in single_hgnc.values() if v in d02_any}),
               "any_target_in_D02_any_qc": sum(1 for v in dt.values()
                                               if any(resolve(s) in d02_any for s in v))}
    sel = tahoe_select(sm, arms, dt, d02_any, resolve)
    elig_table = sorted(({"drug": d, "target": singles[d], "hgnc_id": h, "in_K562": h in k562, "in_RPE1": h in rpe1,
                          "plates": sorted(set(treated.loc[treated["drug"] == d, "plate"])),
                          "doses": sorted({float(x) for x in treated.loc[treated["drug"] == d, "dose"].dropna()}),
                          "moa_fine": str(dm.loc[dm["drug"] == d, "moa-fine"].iloc[0])}
                         for d, h in sel["p10_eligible_drugs"].items()), key=lambda r: r["drug"])
    report = {
        "source": "D11", "n_obs_rows": n_obs, "n_obs_full": int(full["n_cells"].sum()),
        "pass_filter_counts": pf.groupby("pass_filter")["n_cells"].sum().astype(int).to_dict(),
        "n_samples": int(len(sm)), "n_plates": int(sm["plate"].nunique()),
        "n_vehicle_wells": int(sm["is_vehicle"].sum()), "n_drugs": int(treated["drug"].nunique()),
        "n_drug_metadata_rows": int(len(dm)), "n_cell_lines": int(full["cell_line_id"].nunique()),
        "cell_lines": cl.drop_duplicates("Cell_ID_Cellosaur").sort_values("Cell_ID_Cellosaur").to_dict("records"),
        "dose_units": dose_units, "doses": sorted({float(x) for x in treated["dose"].dropna()}),
        "multi_component_wells": int((sm["n_components"] != 1).sum()),
        "doses_per_drug": drug_doses.value_counts().sort_index().astype(int).to_dict(),
        "plates_per_drug": drug_plates.value_counts().sort_index().astype(int).to_dict(),
        "wells_per_drug": drug_wells.value_counts().sort_index().astype(int).to_dict(),
        "plates": plates,
        "cells_per_drug_dose_cellline_arm_q0_10_50_90_100": quantiles(per_arm.to_numpy()),
        "arms_drug_dose_cellline": int(len(per_arm)), "arms_ge_50_cells": int((per_arm >= 50).sum()),
        "vehicle_cells_per_plate_cellline_q0_10_50_90_100": quantiles(veh_arm.to_numpy()),
        "targets_per_drug": dict(sorted(n_t.items())), "target_overlap": overlap,
        "d02_target_sets": {k: {kk: len(vv) for kk, vv in v.items()} for k, v in d02.items()},
        "selection": sel, "p10_eligible": elig_table,
    }
    if footers and footers.exists():
        fz = json.loads(footers.read_text())
        if fz.get("revision") != TAHOE_REVISION:
            raise ValueError(f"footer scan is for {fz.get('revision')}, not the pinned {TAHOE_REVISION}")
        report["data_files"] = file_plate_summary(fz)
        chosen, rows_sel, rows_other = select_files(fz, sel["plates"])
        report["selection"].update({"files": len(chosen), "bytes": sum(fz["files"][f]["bytes"] for f in chosen),
                                    "rows_in_files": sum(fz["files"][f]["n_rows"] for f in chosen),
                                    "rows_selected_plates_lower_bound": rows_sel,
                                    "rows_other_plates_upper_bound": rows_other,
                                    "boundary_files": sorted(f for f in chosen if len(file_plates(fz["files"][f])) > 1),
                                    "file_list": chosen})
    pd.DataFrame(per_arm).reset_index().to_parquet(out / "arms_drug_dose_cellline.parquet", index=False)
    sm.to_parquet(out / "samples_design.parquet", index=False)
    write_json(out / "audit.json", report)
    return report


def tahoe_counts_check(paths: list[Path], valid_tokens: set[int], row_groups_per_file: int = 2) -> dict[str, Any]:
    """Raw-count check on downloaded shards (no contrasts): in evenly spaced row groups, the first entry of every row
    is the CLS marker (negative value), every other value is a positive integer and every gene token is in the
    published token map; also reports per-file plate/drug values seen."""
    import numpy as np
    import pyarrow.parquet as pq

    out: dict[str, Any] = {"files": len(paths), "rows_checked": 0, "values_checked": 0, "integral": True,
                           "positive": True, "cls_marker_rows": 0, "unknown_tokens": 0, "plates": Counter(),
                           "max_value": 0.0}
    for p in paths:
        pf = pq.ParquetFile(p)
        n = pf.metadata.num_row_groups
        for i in sorted({int(x) for x in np.linspace(0, n - 1, min(n, row_groups_per_file))}):
            t = pf.read_row_group(i, columns=["genes", "expressions", "plate"])
            g = t.column("genes").combine_chunks()
            e = t.column("expressions").combine_chunks()
            go, eo = g.offsets.to_numpy(), e.offsets.to_numpy()
            gv, ev = g.values.to_numpy(), e.values.to_numpy()
            first = eo[:-1]
            cls = ev[first] < 0
            out["cls_marker_rows"] += int(cls.sum())
            mask = np.ones(len(ev), dtype=bool)
            mask[first[cls]] = False
            gmask = np.ones(len(gv), dtype=bool)
            gmask[go[:-1][cls]] = False
            v = ev[mask]
            out["integral"] &= bool(np.all(v == np.round(v)))
            out["positive"] &= bool(np.all(v > 0))
            out["max_value"] = max(out["max_value"], float(v.max()) if len(v) else 0.0)
            out["unknown_tokens"] += int(np.sum(~np.isin(gv[gmask], np.fromiter(valid_tokens, dtype=np.int64))))
            out["rows_checked"] += t.num_rows
            out["values_checked"] += int(len(v))
            out["plates"].update(t.column("plate").to_pylist())
    out["plates"] = dict(sorted(out["plates"].items()))
    return out


# ------------------------------------------------------------------------------------------- GEO 10x (D08/D09)
def mtx_header(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt") as f:
        banner = f.readline().strip()
        n_comment = 1
        line = f.readline()
        while line.startswith("%"):
            n_comment += 1
            line = f.readline()
        rows, cols, nnz = (int(x) for x in line.split())
    return {"banner": banner, "field": banner.split()[3] if len(banner.split()) > 3 else None,
            "n_features": rows, "n_cells": cols, "nnz": nnz, "header_lines": n_comment + 1}


def mtx_scan(path: Path, header: dict[str, Any], row_is_gex=None, chunksize: int = 20_000_000) -> dict[str, Any]:
    """Full pass over a gz MatrixMarket file: proves every stored value is a non-negative integer, checks the
    declared nnz and index ranges, and returns per-cell totals over Gene Expression rows (library size) and over
    the other rows (e.g. CRISPR Guide Capture), plus detected-gene counts. Design QC only, no contrasts."""
    import numpy as np
    import pandas as pd

    n_feat, n_cell = header["n_features"], header["n_cells"]
    gex = np.ones(n_feat, dtype=bool) if row_is_gex is None else np.asarray(row_is_gex, dtype=bool)
    umi = np.zeros(n_cell, dtype=np.int64)
    other = np.zeros(n_cell, dtype=np.int64)
    det = np.zeros(n_cell, dtype=np.int64)
    n = 0
    vmax = 0.0
    integral = nonneg = True
    for ch in pd.read_csv(path, sep=" ", header=None, skiprows=header["header_lines"], chunksize=chunksize,
                          dtype={0: np.int64, 1: np.int64, 2: np.float64}, engine="c"):
        r, c, v = ch[0].to_numpy(), ch[1].to_numpy(), ch[2].to_numpy()
        if r.min() < 1 or r.max() > n_feat or c.min() < 1 or c.max() > n_cell:
            raise ValueError(f"{path.name}: index out of declared range")
        integral &= bool(np.all(v == np.round(v)))
        nonneg &= bool(np.all(v >= 0))
        vmax = max(vmax, float(v.max()))
        g = gex[r - 1]
        vi = v.astype(np.int64)
        umi += np.bincount(c[g] - 1, weights=vi[g], minlength=n_cell).astype(np.int64)
        other += np.bincount(c[~g] - 1, weights=vi[~g], minlength=n_cell).astype(np.int64)
        det += np.bincount(c[g] - 1, minlength=n_cell)
        n += len(v)
    if n != header["nnz"]:
        raise ValueError(f"{path.name}: {n} entries != declared nnz {header['nnz']}")
    return {"nnz_checked": n, "integral": integral, "non_negative": nonneg, "max_value": vmax,
            "umi_gex_per_cell": umi, "umi_other_per_cell": other, "detected_gex_per_cell": det}


def quantiles(x, qs=(0, 0.1, 0.5, 0.9, 1.0)) -> list[float]:
    import numpy as np

    x = np.asarray(x)
    return [float(np.quantile(x, q)) for q in qs] if len(x) else []


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))


# ------------------------------------------------------------------------------------------- D08 / D09 runners
CONTROL_RE = re.compile(r"(?i)neg_?ctrl|non-?targeting")

GEO10X_SAMPLES: dict[str, dict[str, dict[str, str]]] = {
    "D08": {
        "GSM4367979_exp1-5": {"matrix": "GSM4367979_exp1-5.matrix.mtx.gz", "features": "GSM4367979_exp1-5.features.tsv.gz",
                              "barcodes": "GSM4367979_exp1-5.barcodes.tsv.gz",
                              "identities": "GSM4367979_exp1-5.cell_identities.csv.gz", "design": "single_guide_by_gemgroup"},
        "GSM4367984_exp6": {"matrix": "GSM4367984_exp6.matrix.mtx.gz", "features": "GSM4367984_exp6.features.tsv.gz",
                            "barcodes": "GSM4367984_exp6.barcodes.tsv.gz",
                            "identities": "GSM4367984_exp6.cell_identities.csv.gz", "design": "gene_pair"},
        "GSM4367985_exp7": {"matrix": "GSM4367985_exp7.matrix.mtx.gz", "features": "GSM4367985_exp7.features.tsv.gz",
                            "barcodes": "GSM4367985_exp7.barcodes.tsv.gz",
                            "identities": "GSM4367985_exp7.cell_identities.csv.gz", "design": "multiplex_single_gene"},
        "GSM4367986_exp8": {"matrix": "GSM4367986_exp8.matrix.mtx.gz", "features": "GSM4367986_exp8.features.tsv.gz",
                            "barcodes": "GSM4367986_exp8.barcodes.tsv.gz",
                            "identities": "GSM4367986_exp8.cell_identities.csv.gz", "design": "multiplex_single_gene"},
    },
    "D09": {
        "GSE132080": {"matrix": "GSE132080_10X_matrix.mtx.gz", "features": "GSE132080_10X_genes.tsv.gz",
                      "barcodes": "GSE132080_10X_barcodes.tsv.gz", "identities": "GSE132080_cell_identities.csv.gz",
                      "design": "titration", "guide_table": "GSE132080_sgRNA_barcode_sequences_and_phenotypes.csv.gz"},
    },
}


def _counts(s) -> dict[str, int]:
    return {str(k): int(v) for k, v in s.value_counts(dropna=False).sort_index().items()}


def _is_true(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def _num_str(s):
    """Normalize numeric-looking identity columns: the GEO files mix '1' and '1.0' across gem groups."""
    import pandas as pd

    v = pd.to_numeric(s, errors="coerce")
    ok = v.notna() & (v == v.round())
    return s.where(~ok, v.where(~ok, v.round()).astype("Int64").astype(str))


def _pair_arms(ids, min_cells: int) -> dict[str, Any]:
    """Unordered gene-pair arms from A/B guide calls (gene_A / gene_B); controls are non-targeting guides."""
    import pandas as pd

    ga = ids["gene_A"].astype(str)
    gb = ids["gene_B"].astype(str)
    ca = ga.str.contains(CONTROL_RE) | ids.get("target_A", ga).astype(str).str.contains(CONTROL_RE)
    cb = gb.str.contains(CONTROL_RE) | ids.get("target_B", gb).astype(str).str.contains(CONTROL_RE)

    def gene(g):  # second-sgRNA suffix (FDPS_2) names the same gene
        return re.sub(r"_\d+$", "", g)

    a = ga.map(gene).where(~ca, "CTRL")
    b = gb.map(gene).where(~cb, "CTRL")
    key = pd.Series([tuple(sorted((x, y))) for x, y in zip(a, b)], index=ids.index)
    arms = key.value_counts()
    singles = {k[1] if k[0] == "CTRL" else k[0]: int(v) for k, v in arms.items()
               if "CTRL" in k and k != ("CTRL", "CTRL")}
    same = {k[0]: int(v) for k, v in arms.items() if k[0] == k[1] and k[0] != "CTRL"}
    doubles = {f"{k[0]}+{k[1]}": int(v) for k, v in arms.items() if "CTRL" not in k and k[0] != k[1]}
    complete = []
    for pair, n in sorted(doubles.items()):
        x, y = pair.split("+")
        nx, ny = singles.get(x, 0), singles.get(y, 0)
        complete.append({"A": x, "B": y, "n_A": nx, "n_B": ny, "n_AB": n,
                         "complete_ge_min": bool(nx >= min_cells and ny >= min_cells and n >= min_cells)})
    # guide-level arms (each distinct A|B guide combination, orientation-merged)
    gkey = pd.Series([tuple(sorted((x, y))) for x, y in zip(ids["A"].astype(str), ids["B"].astype(str))])
    return {"n_control_cells": int(arms.get(("CTRL", "CTRL"), 0)),
            "single_gene_arms": dict(sorted(singles.items())), "same_gene_dual_guide_arms": dict(sorted(same.items())),
            "double_gene_arms": dict(sorted(doubles.items())), "n_single_gene_arms": len(singles),
            "n_double_gene_arms": len(doubles), "n_same_gene_arms": len(same),
            "combination_audit": complete, "n_complete_combinations": sum(c["complete_ge_min"] for c in complete),
            "n_guide_pair_arms": int(gkey.nunique()),
            "guide_pair_cells_q0_10_50_90_100": quantiles(gkey.value_counts().to_numpy())}


def _multiplex_arms(ids, min_cells: int) -> dict[str, Any]:
    """Single-gene multiplexing (exp7/exp8): each vector carries two guide positions; ``type`` says whether both
    target the same gene (dual sgRNA: '1_2', '1_3', 'P1_P2') or one targets it and the other is non-targeting
    (single sgRNA: '1_control', 'control_2', ...); ``gene == 'Non-Targeting'`` marks control vectors."""
    gene = ids["gene"].astype(str)
    typ = ids["type"].astype(str)
    ctrl = gene.str.contains(CONTROL_RE) | typ.str.startswith("control_pos")
    dual = ~ctrl & ~typ.str.contains("control")
    t = ids[~ctrl].assign(kind=dual[~ctrl].map({True: "dual", False: "single"}))
    by_gt = t.groupby(["gene", "type"]).size()
    by_gk = t.groupby(["gene", "kind"]).size().unstack(fill_value=0)
    for k in ("single", "dual"):
        if k not in by_gk:
            by_gk[k] = 0
    by_g = t.groupby("gene").size()
    return {"n_control_cells": int(ctrl.sum()), "control_types": _counts(typ[ctrl]),
            "n_genes": int(by_g.shape[0]), "types": _counts(typ[~ctrl]),
            "gene_arms_ge_min": int((by_g >= min_cells).sum()),
            "gene_arm_cells_q0_10_50_90_100": quantiles(by_g.to_numpy()),
            "single_guide_gene_arms_ge_min": int((by_gk["single"] >= min_cells).sum()),
            "dual_guide_gene_arms_ge_min": int((by_gk["dual"] >= min_cells).sum()),
            "genes_with_single_and_dual_ge_min": int(((by_gk["single"] >= min_cells) & (by_gk["dual"] >= min_cells)).sum()),
            "construct_arms": int(len(by_gt)), "construct_arms_ge_min": int((by_gt >= min_cells).sum()),
            "genes": sorted(by_g.index.astype(str))}


def run_geo10x_inventory(root: Path, sid: str, min_cells: int = 50, scan_matrix: bool = True) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    raw = root / "raw" / sid
    out_dir = root / "raw" / "_inspect" / sid
    report: dict[str, Any] = {"source": sid, "min_cells": min_cells, "samples": {}}
    for name, spec in GEO10X_SAMPLES[sid].items():
        r: dict[str, Any] = {"design": spec["design"], "files": {k: v for k, v in spec.items() if k != "design"}}
        feats = pd.read_csv(raw / spec["features"], sep="\t", header=None, dtype=str)
        ftype = feats[2] if feats.shape[1] > 2 else pd.Series(["Gene Expression"] * len(feats))
        gex = (ftype == "Gene Expression").to_numpy()
        r["features"] = {"n": int(len(feats)), "types": _counts(ftype),
                         "id_is_ensembl_frac": float(feats.loc[gex, 0].str.match(r"^ENSG\d{11}$").mean()),
                         "duplicate_symbols": int(feats.loc[gex, 1].duplicated().sum()),
                         "non_gex_examples": feats.loc[~gex, 1].head(6).tolist()}
        bcs = pd.read_csv(raw / spec["barcodes"], sep="\t", header=None, dtype=str)[0]
        hdr = mtx_header(raw / spec["matrix"])
        r["matrix_header"] = hdr
        r["n_barcodes"] = int(len(bcs))
        if hdr["n_cells"] != len(bcs) or hdr["n_features"] != len(feats):
            raise ValueError(f"{sid}/{name}: matrix {hdr['n_features']}x{hdr['n_cells']} vs features {len(feats)} "
                             f"x barcodes {len(bcs)}")
        ids = pd.read_csv(raw / spec["identities"], dtype=str)
        for c in ("gemgroup", "number_of_cells", "num_guides"):
            if c in ids.columns:
                ids[c] = _num_str(ids[c])
        r["identities"] = {"n_rows": int(len(ids)), "columns": list(ids.columns),
                           "n_in_matrix": int(ids["cell_barcode"].isin(set(bcs)).sum()),
                           "duplicate_barcodes": int(ids["cell_barcode"].duplicated().sum())}
        for c in ("gemgroup", "good_coverage", "number_of_cells", "num_guides", "single", "double", "control"):
            if c in ids.columns:
                r["identities"][f"{c}_counts"] = _counts(ids[c])
        keep = ids
        if "good_coverage" in ids.columns:
            keep = keep[_is_true(keep["good_coverage"])]
        if "number_of_cells" in ids.columns:
            keep = keep[keep["number_of_cells"].astype(str) == "1"]
        keep = keep[keep["cell_barcode"].isin(set(bcs))]
        r["cells_after_identity_filters"] = int(len(keep))
        r["identity_filters"] = "good_coverage == True and number_of_cells == 1 and barcode in matrix"
        if spec["design"] in ("single_guide_by_gemgroup", "titration"):
            gi = keep["guide_identity"].astype(str)
            ctrl = gi.str.contains(CONTROL_RE)
            r["n_control_cells"] = int(ctrl.sum())
            r["n_control_guides"] = int(gi[ctrl].nunique())
            if spec["design"] == "single_guide_by_gemgroup":
                tab = keep.assign(arm=gi).groupby(["gemgroup", "arm"]).size()
                per_gg = {}
                for gg, d in tab.groupby(level=0):
                    d = d.droplevel(0)
                    t = d[~d.index.str.contains(CONTROL_RE)]
                    per_gg[str(gg)] = {"n_arms": int(len(t)), "arms_ge_min": int((t >= min_cells).sum()),
                                       "control_cells": int(d[d.index.str.contains(CONTROL_RE)].sum()),
                                       "cells_per_arm_q0_10_50_90_100": quantiles(t.to_numpy())}
                r["by_gemgroup"] = per_gg
                r["arms"] = {str(k): int(v) for k, v in gi[~ctrl].value_counts().sort_index().items()}
            else:
                gt = pd.read_csv(raw / spec["guide_table"], dtype={"sgRNA_name": str})
                gi2 = gi[~ctrl]
                gene = gi2.str.split("_").str[0]
                sg = gi2.str.split("_", n=1).str[1]
                per = pd.DataFrame({"gene": gene, "sgRNA_name": sg}).groupby(["gene", "sgRNA_name"]).size()
                per = per.rename("n_cells").reset_index()
                per = per.merge(gt, on=["sgRNA_name"], how="left", suffixes=("", "_table"))
                per["base"] = per["sgRNA_name"].str.replace(r"_\d+$", "", regex=True)
                per["variant"] = per["sgRNA_name"].str.extract(r"_(\d+)$")[0]
                series = []
                for (g, base), d in per.groupby(["gene", "base"]):
                    d = d.sort_values("relative_activity_day10", ascending=False)
                    series.append({"gene": g, "base_sgRNA": base, "n_guides": int(len(d)),
                                   "has_perfect_match_00": bool((d["variant"] == "00").any()),
                                   "guides": [{"sgRNA": x.sgRNA_name, "variant": x.variant, "n_cells": int(x.n_cells),
                                               "relative_activity_day5": None if pd.isna(x.relative_activity_day5) else float(x.relative_activity_day5),
                                               "relative_activity_day10": None if pd.isna(x.relative_activity_day10) else float(x.relative_activity_day10)}
                                              for x in d.itertuples()],
                                   "guides_ge_min": int((d["n_cells"] >= min_cells).sum())})
                r["guide_table"] = {"n_rows": int(len(gt)), "columns": list(gt.columns),
                                    "unmatched_identity_guides": int(per["relative_activity_day10"].isna().sum())}
                r["titration_series"] = series
                r["n_targets"] = len({s_["gene"] for s_ in series})
                r["n_series"] = len(series)
                r["guides_per_series"] = _counts(pd.Series([s_["n_guides"] for s_ in series]))
                r["gemgroups"] = _counts(keep["gemgroup"]) if "gemgroup" in keep else None
        elif spec["design"] == "multiplex_single_gene":
            r["multiplex"] = _multiplex_arms(keep, min_cells)
        else:
            r["pairs"] = _pair_arms(keep, min_cells)
        if scan_matrix:
            sc = mtx_scan(raw / spec["matrix"], hdr, row_is_gex=gex)
            col = pd.Series(np.arange(len(bcs)), index=bcs)
            kidx = col.reindex(keep["cell_barcode"]).dropna().astype(int).to_numpy()
            r["matrix_scan"] = {"nnz_checked": sc["nnz_checked"], "integral": sc["integral"],
                                "non_negative": sc["non_negative"], "max_value": sc["max_value"],
                                "umi_gex_all_barcodes_q": quantiles(sc["umi_gex_per_cell"]),
                                "umi_gex_kept_cells_q": quantiles(sc["umi_gex_per_cell"][kidx]),
                                "umi_non_gex_kept_cells_q": quantiles(sc["umi_other_per_cell"][kidx]),
                                "detected_gex_kept_cells_q": quantiles(sc["detected_gex_per_cell"][kidx])}
        report["samples"][name] = r
        write_json(out_dir / f"{name}.inventory.json", r)
    write_json(out_dir / "inventory.json", report)
    return report


if __name__ == "__main__":  # python -I -m perturb_eval.data.extended_inventory <D08|D09|D11> <PE root> [--no-scan]
    import sys

    _sid, _root = sys.argv[1], Path(sys.argv[2])
    if _sid == "D11":
        _f = _root / "raw" / "_inspect" / "D11" / "data_file_footers.json"
        _r = run_d11_audit(_root, footers=_f)
        print(json.dumps({k: _r["selection"][k] for k in ("chosen_blocks", "plates", "files", "bytes", "rows")
                          if k in _r["selection"]}, indent=1))
    else:
        _r = run_geo10x_inventory(_root, _sid, scan_matrix="--no-scan" not in sys.argv)
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("cells_after_identity_filters", "n_control_cells")}
                          for k, v in _r["samples"].items()}, indent=1))
