"""Dataset cards (spec Appendix docs/dataset_cards: design, controls, scale, QC, independent units, licenses,
coverage limits). The narrative comes from ``configs/datasets.yaml`` ``card``; every number comes from locked
artifacts under ``$PE``: acquisition receipts, store manifests, G2 QC tables, outcomes reports. Paths are
reported relative to ``$PE``. Re-rendering from the same artifacts gives byte-identical cards (no timestamps).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from ..paths import CONFIG_DIR

DECISIONS = {"D01": ["DR-007"], "D02": ["DR-008", "DR-009"], "D03": ["DR-008", "DR-009"], "D04": ["DR-008"],
             "D05": ["DR-007", "DR-013"], "D06": ["DR-014"]}


def _j(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text()) if p.exists() else None


def _fmt_int(x: Any) -> str:
    return f"{x:,}" if isinstance(x, int) else str(x)


def _cell(text: str) -> str:
    """Context keys use '|' as a separator; escape it inside markdown table cells."""
    return text.replace("|", "\\|")


def _receipts(root: Path, sid: str) -> list[dict[str, Any]]:
    """Receipts with the currently declared role (as in the source lock); the acquisition-time role is kept."""
    from .sources import load_plan

    declared = {e["name"]: e.get("role", "primary") for e in load_plan().get(sid, [])}
    out = []
    for p in sorted((root / "raw" / "_receipts").glob(f"{sid}__*.json")):
        r = json.loads(p.read_text())
        if r["name"] in declared and declared[r["name"]] != r.get("role"):
            r = {**r, "role_at_acquisition": r.get("role"), "role": declared[r["name"]]}
        out.append(r)
    return out


def _file_block(root: Path, sid: str, fname: str, meta: dict[str, Any]) -> list[str]:
    from .build import store_path

    sp = store_path(root, sid, fname)
    stem = sp.name
    out = [f"### `{fname}`", "", f"File context metadata: `{json.dumps(meta, sort_keys=True)}`", ""]
    man = _j(sp / "manifest.json")
    qc = _j(root / "canonical" / sid / "_tables" / f"{stem}.qc.json")
    if man is None:
        return out + ["Store: **not built**.", ""]
    out += ["| Store | Value |", "|---|---|",
            f"| cells (source → kept) | {_fmt_int(man.get('n_cells_source', man['n_cells']))} → {_fmt_int(man['n_cells'])} |",
            f"| excluded by declared filters | `{json.dumps(man.get('n_excluded_by_filter', {}), sort_keys=True)}` |",
            f"| features | {_fmt_int(man['n_features'])} |",
            f"| source encoding → store dtype | {man.get('source_encoding', 'dense')} → {man['data_dtype']} (max count {man['max_count']}) |",
            f"| integral, non-negative proven | {man['integral_nonnegative_proven']} |",
            f"| dropped all-lineage-derived fields | `{', '.join(man['dropped_obs_all_lineage_derived'] + man['dropped_var_all_lineage_derived']) or 'none'}` |",
            f"| source sha256 | `{man['source_sha256']}` |", ""]
    if qc:
        f, c, lib = qc["features"], qc["constructs"], qc["library"]
        out += ["| Features and constructs | Value |", "|---|---|",
                f"| mapped HGNC universe | {_fmt_int(f['n_mapped'])} of {_fmt_int(f['n_features'])} |",
                f"| mapping routes | `{json.dumps(f['by_how'], sort_keys=True)}` |",
                f"| dropped features by reason | `{json.dumps(f['drop_reasons'], sort_keys=True)}` |",
                f"| treated arms / distinct interventions | {_fmt_int(c['n_treated_constructs'])} / {_fmt_int(c['n_targets'])} |",
                f"| primary arms passing QC | {_fmt_int(c['n_targets_primary_qc_pass'])} |",
                f"| control cells (all contexts) | {_fmt_int(c['n_control_cells'])} |",
                f"| arm exclusions | `{json.dumps(c.get('exclusions', {}), sort_keys=True)}` |",
                f"| unresolved targets | {c.get('n_unresolved_targets', 0)} |",
                f"| cells per primary arm (q0/q10/q50/q90/q100) | {', '.join(str(int(v)) for v in (c.get('cells_per_primary_construct_quantiles') or {}).values())} |",
                f"| library column / row-sum ≤ library / fraction equal | `{lib['column']}` / {lib['passes']} / "
                f"{'n/a' if lib.get('frac_equal') is None else format(lib['frac_equal'], '.4f')} |",
                ""]
    import pandas as pd

    cp = root / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet"
    if cp.exists():
        cons = pd.read_parquet(cp)
        out += ["| Context | arms passing QC | control cells |", "|---|---|---|"]
        for ck, d in cons.groupby("context_key", sort=True):
            out.append(f"| `{_cell(ck)}` | {int(d.qc_pass.sum())} | {int(d.loc[d.is_control, 'n_cells'].sum())} |")
        out.append("")
    outs = sorted((root / "derived" / "outcomes" / sid).glob(f"{stem}*.json"))
    if outs:
        out += ["| Outcomes (context) | conditions | eligible genes | control groups | self-target Δ̂ < 0 | outcomes sha256 |",
                "|---|---|---|---|---|---|"]
        for p in outs:
            r = json.loads(p.read_text())
            fn = (r.get("self_target") or {}).get("frac_negative")
            out.append(f"| `{_cell(r['context_key'])}` | {r['n_conditions']} | {r['eligible_genes_by_control']} | "
                       f"{r.get('n_control_groups', 1)} | {'' if fn is None else f'{fn:.3f}'} | `{r['outcomes_sha256'][:16]}…` |")
        out.append("")
    return out


def render(root: Path, sid: str) -> str:
    from .build import load_field_maps

    ds = yaml.safe_load((CONFIG_DIR / "datasets.yaml").read_text())["sources"][sid]
    fm = load_field_maps()
    card = ds.get("card", {})
    L = [f"# {sid}: {ds['title']}", "",
         "Generated by `perturb-eval data cards` from `configs/datasets.yaml` and locked artifacts; do not edit by hand.",
         "", "| Field | Value |", "|---|---|",
         f"| accession | {ds.get('accession', '')} |", f"| reference | {ds.get('doi_or_url', '')} |",
         f"| species / modality | {ds.get('species', '')} / {', '.join(ds.get('modality', []))} |",
         f"| rights | `{json.dumps(ds.get('rights', {}), sort_keys=True)}` |"]
    if ds.get("exposure_note"):
        L.append(f"| exposure | {ds['exposure_note']} |")
    if ds.get("rejected_processings"):
        L.append(f"| rejected processings | {'; '.join(ds['rejected_processings'])} |")
    L.append(f"| unresolved | {'; '.join(ds.get('unresolved', [])) or 'none'} |")
    if sid in DECISIONS:
        L.append(f"| decision records | {', '.join(DECISIONS[sid])} |")
    L.append("")
    for k, title in (("design", "Experimental design"), ("controls", "Controls"), ("scale", "Measurement scale"),
                     ("independent_units", "Independent units"), ("coverage_limits", "Coverage limits")):
        if card.get(k):
            L += [f"## {title}", "", card[k], ""]
    rec = _receipts(root, sid)
    if rec:
        L += ["## Acquired files (receipts)", "", "| File | role | bytes | sha256 | checks |", "|---|---|---|---|---|"]
        for r in rec:
            checks = ", ".join(f"{k}={v}" for k, v in sorted(r.get("checks", {}).items()))
            L.append(f"| `{r['name']}` | {r.get('role', 'primary')} | {_fmt_int(r.get('bytes', ''))} | "
                     f"`{str(r.get('sha256', ''))[:16]}…` | {checks} |")
        L.append("")
    src = fm["sources"].get(sid)
    if src:
        fmt = fm["formats"][src["format"]]
        L += ["## Field map", "", f"Format `{src['format']}`: construct `{fmt['construct']}`, control "
              f"`{json.dumps(fmt['control'], sort_keys=True)}`, library `{fmt['library_size']['column']}`, contexts "
              f"`{fmt.get('context_columns', [])}`, control matching `{fmt.get('control_match', {'mode': 'context'})['mode']}`, "
              f"intervention kind `{fmt['intervention_kind']}`.", "", "## Measured inventory", ""]
        for fname, meta in src["files"].items():
            L += _file_block(root, sid, fname, meta)
    return "\n".join(L).rstrip() + "\n"


def write_cards(root: Path, out_dir: Path, only: list[str] | None = None) -> dict[str, str]:
    import hashlib

    ds = yaml.safe_load((CONFIG_DIR / "datasets.yaml").read_text())["sources"]
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for sid in ds:
        if (only and sid not in only) or "card" not in ds[sid]:
            continue
        text = render(root, sid)
        (out_dir / f"{sid}.md").write_text(text)
        res[sid] = hashlib.sha256(text.encode()).hexdigest()
    return res
