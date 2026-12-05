"""Harbor adapter for VEP Stage 6: variant panels (task_kind "vep_panel", prompt version vep-panel-v1).

A panel is ~24 variants from ONE group, in random order, with ids v01..vK: a BRCA1 saturation-genome-editing
exon, or (indels, recursion study 2026-11-24) one chromosome. The task asks which of them are pathogenic; the
answer is a set of ids, scored strictly (runtime/scoring.score_panel) and, on the host, per variant
(analysis.vep_panel).

Every selected variant appears in exactly one panel: each group's variants are shuffled (fixed seed) and split into
max(1, round(n / 24)) panels. Families (configs/data_access.yaml):
  vep-panel-brca1        the 4 BRCA1 eval exons (1,198 variants, 50 panels)            purpose: eval
  vep-panel-brca1-dev    the BRCA1 dev exon (292 variants, 12 panels)                  purpose: dev
  vep-panel-indel        the 873 indel eval variants, by chromosome (sizes 5-35)       purpose: eval
  vep-panel-indel-dev    the 151 indel dev variants, by chromosome                     purpose: dev
  vep-panel-brca1-train  every BRCA1 train_pool variant (8 exons)                      access: train
  vep-panel-indel-train  class-balanced 2,400-variant train_pool sample, by chromosome access: train
The train families feed harness-SFT teacher runs only. The native VEP helper (vep-dna-te-v2) was trained on a
class-balanced subset of the same train pool, so on these panels it is more accurate than at eval.

Interfaces: raw (each variant: id, question, reference_sequence, variant_sequence) and native_raw (+ dna_handles,
for a native-DNA helper; the root never reads DNA in a panel). Conditions: wt, revert_ref (every variant's
window replaced by its reference: the panel keeps its loci, loses its variants). Text level chr only: the same
chromosome-level wording as the single-variant tasks, whose per-variant question is shipped with each variant
(the native helper's trained format).

    python -m dnaharness.adapters.vep.panel --family vep-panel-brca1 --interfaces raw native_raw --conditions wt
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from dnaharness import config
from dnaharness.adapters.common import (hmac_hex, make_handle, reset_dir, seq_sha, sif_path, write_solution,
                                        write_task_toml, write_verifier)
from dnaharness.adapters.vep.adapter import SCORING_PY, TEMPLATES, question
from dnaharness.data.vep import build as B

TASK_KIND = "vep_panel"
PANEL_SIZE = 24
SEED = 20261124
INTERFACES = ("raw", "native_raw")
CONDITIONS = ("wt", "revert_ref")
FAMILIES = {  # family: (source, role, access, n rows (0 = all; else class-balanced seeded sample), panel-id prefix)
    "vep-panel-brca1": ("brca1", "eval", "eval", 0, ""),          # ids as built for Stage 6 (unchanged)
    "vep-panel-brca1-dev": ("brca1", "dev", "dev", 0, ""),
    "vep-panel-indel": ("indel", "eval", "eval", 0, "indel-"),
    "vep-panel-indel-dev": ("indel", "dev", "dev", 0, "indel-dev-"),
    "vep-panel-brca1-train": ("brca1", "train_pool", "train", 0, "brca1-train-"),
    "vep-panel-indel-train": ("indel", "train_pool", "train", 2400, "indel-train-"),
}
GROUP_BY = {"brca1": "experiment", "indel": "chrom"}     # one exon / one chromosome per panel
VARIANT_KEYS = {"raw": {"id", "question", "reference_sequence", "variant_sequence"},
                "native_raw": {"id", "question", "reference_sequence", "variant_sequence", "dna_handles"}}
INPUT_KEYS = {"question", "task_kind", "variants"}


def panel_question(n: int, chrom: str, source: str = "brca1") -> str:
    where = f"one region of chromosome {chrom}" if source == "brca1" else f"chromosome {chrom}"
    return (f"A panel of {n} variants from {where}, each with an id (v01 to v{n:02d}). "
            f"Which of these variants are pathogenic?")


def select_rows(man: pd.DataFrame, family: str) -> pd.DataFrame:
    src, role, _, n, _ = FAMILIES[family]
    d = man[(man.source == src) & (man.role == role)]
    if n:
        d = pd.concat([g.sort_values("row_id").sample(n=n // 2, random_state=SEED) for _, g in d.groupby("label")])
    return d.sort_values("row_id")


def make_panels(rows: pd.DataFrame, size: int = PANEL_SIZE, seed: int = SEED, by: str = "experiment",
                prefix: str = "") -> List[pd.DataFrame]:
    """Per group (`by`: exon or chromosome): shuffle with a fixed seed, split into max(1, round(n / size)) panels.
    by="experiment" with prefix "" reproduces the Stage 6 BRCA1 panels exactly."""
    out = []
    for grp, g in rows.groupby(by, sort=True):
        g = g.sort_values("row_id").reset_index(drop=True)
        order = list(range(len(g)))
        random.Random(f"{seed}|{grp}").shuffle(order)
        k = max(1, int(round(len(g) / size)))
        tag = grp if by == "experiment" else f"chr{grp}"
        for j, part in enumerate(np.array_split(np.array(order), k)):
            p = g.iloc[part].reset_index(drop=True).copy()
            p["panel_id"] = f"{prefix}{tag}-p{j:02d}"
            p["vid"] = [f"v{i + 1:02d}" for i in range(len(p))]
            out.append(p)
    return out


def render_instruction(inputs: dict) -> str:
    v = inputs["variants"][0]
    lines = ["- `question`: the panel question.",
             "- `variants`: a list; each entry has `id`, `question` (the single-variant question), "
             "`reference_sequence` and `variant_sequence` (the same 2,048-base window, centred on the variant)"
             + (", and `dna_handles` (opaque handles for a native-DNA helper model)." if "dna_handles" in v else ".")]
    return ("# Variant panel\n\nThe inputs are in `/task/inputs.json`:\n\n" + "\n".join(lines) +
            "\n\nPython helpers for examining sequences are importable as `from dnah_runtime import seqtools`.\n\n"
            "Write the ids of the variants you judge pathogenic, comma-separated (or `none`), to "
            "`/logs/agent/answer.txt`.\n")


def run(family: str, interfaces: Iterable[str], conditions: Iterable[str], out_dir: Optional[Path] = None,
        limit: int = 0, overwrite: bool = False, sif: Optional[str] = None) -> dict:
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; known: {sorted(FAMILIES)}")
    source, role, access, _, prefix = FAMILIES[family]
    out_dir = Path(out_dir or config.path("datasets") / family)
    key = config.load_secrets(create=True)["handle_hmac_key"]
    man = B.load_manifest()
    w = B.load_windows()
    windows = dict(zip(w.row_id, zip(w.ref_w, w.var_w)))
    panels = make_panels(select_rows(man, family), by=GROUP_BY[source], prefix=prefix)
    if limit:
        panels = panels[:limit]
    score_py = (TEMPLATES / "score_panel.py").read_text()
    scoring_py = SCORING_PY.read_text()
    sif = sif or sif_path()

    meta = out_dir / "_meta"
    meta.mkdir(parents=True, exist_ok=True)
    handles: Dict[str, str] = {}
    seqs: Dict[str, str] = {}
    index: Dict[str, dict] = {}
    n_written = 0
    for cond in conditions:
        if cond not in CONDITIONS:
            raise ValueError(f"condition {cond!r}; known: {CONDITIONS}")
        for p in panels:
            chrom = str(p.chrom.iloc[0])
            gold_path = [v for v, lab in zip(p.vid, p.label) if lab == "pathogenic"]
            gold = {"pathogenic": gold_path, "ids": list(p.vid), "mode": "panel"}
            for itf in interfaces:
                c = f"{cond}-chr"
                episode_id = hmac_hex(key, f"vep_panel|{p.panel_id.iloc[0]}|{c}|{itf}", 12)
                task_name = f"vpn-{episode_id}"
                variants, vmeta = [], {}
                for _, r in p.iterrows():
                    ref, var = windows[r.row_id]
                    if cond == "revert_ref":
                        var = ref
                    entry = {"id": r.vid, "question": question(r, "chr"), "reference_sequence": ref,
                             "variant_sequence": var}
                    hs = None
                    if itf == "native_raw":
                        hs = {}
                        for role_, s in (("reference", ref), ("variant", var)):
                            sha = seq_sha(s)
                            h = make_handle(key, episode_id, f"{r.vid}:{role_}", sha)
                            handles[h] = sha
                            seqs[sha] = s
                            hs[role_] = h
                        entry["dna_handles"] = hs
                    assert set(entry) <= VARIANT_KEYS[itf], (itf, set(entry))
                    variants.append(entry)
                    cons = r.consequence if isinstance(r.consequence, str) else r.geom_class   # indels: geometry class
                    vmeta[r.vid] = {"row_id": r.row_id, "label": r.label, "dna_shas": [seq_sha(ref), seq_sha(var)],
                                    "handles": hs, "consequence": cons}
                inputs = {"question": panel_question(len(p), chrom, source), "task_kind": TASK_KIND,
                          "variants": variants}
                assert set(inputs) <= INPUT_KEYS
                index[task_name] = {
                    "task_name": task_name, "episode_id": episode_id, "task": TASK_KIND, "panel_id": p.panel_id.iloc[0],
                    "experiment": p.experiment.iloc[0] if source == "brca1" else f"chr{chrom}", "source": source,
                    "role": role, "condition": c,
                    "dna_condition": cond, "text_level": "chr", "interface": itf, "dataset": f"{itf}-{c}",
                    "n_variants": len(p), "gold": gold, "variants": vmeta, "has_dna": True}
                tdir = out_dir / f"{itf}-{c}" / task_name
                if not reset_dir(tdir, overwrite):
                    continue
                env = tdir / "environment"
                env.mkdir()
                (env / "inputs.json").write_text(json.dumps(inputs))
                (tdir / "instruction.md").write_text(render_instruction(inputs))
                write_task_toml(tdir, name=task_name, description="variant panel (opaque episode)",
                                metadata={"episode_id": episode_id, "interface": itf, "benchmark": "vep_panel",
                                          "access": access, "role": role}, sif=sif)
                write_verifier(tdir, score_py, gold)
                (tdir / "tests" / "scoring.py").write_text(scoring_py)
                write_solution(tdir, ",".join(gold_path) if gold_path else "none")
                n_written += 1

    (meta / "handles.json").write_text(json.dumps(handles, indent=0, sort_keys=True))
    with open(meta / "sequences.jsonl", "w") as fh:
        for sha in sorted(seqs):
            fh.write(json.dumps({"sha": sha, "seq": seqs[sha]}) + "\n")
    with open(meta / "index.jsonl", "w") as fh:
        for tn in sorted(index):
            fh.write(json.dumps(index[tn]) + "\n")
    sizes = [len(p) for p in panels]
    return {"family": family, "panels": len(panels), "sizes": [min(sizes), max(sizes)],
            "variants": int(sum(sizes)), "tasks_written": n_written, "index_size": len(index),
            "handles": len(handles), "out": str(out_dir), "sif": sif}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--interfaces", nargs="+", default=list(INTERFACES), choices=INTERFACES)
    ap.add_argument("--conditions", nargs="+", default=["wt"], choices=CONDITIONS)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N panels only")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--sif", default=None, help="sandbox image recorded in task.toml (default: paths.yaml sandbox_sif)")
    a = ap.parse_args(argv)
    print(json.dumps(run(a.family, a.interfaces, a.conditions, Path(a.output_dir) if a.output_dir else None,
                         a.limit, a.overwrite, a.sif), indent=2))


if __name__ == "__main__":
    main()
