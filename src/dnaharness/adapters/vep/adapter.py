"""Harbor adapter: VEP manifest rows -> Harbor task directories (task_kind "vep", prompt version vep-v1).

Families (top-level dirs under <datasets>; access classes in configs/data_access.yaml):
  vep-indel, vep-brca1           eval rows          (purpose: eval)
  vep-indel-dev, vep-brca1-dev   dev rows           (purpose: dev)
  vep-smoke                      5 dev rows/source  (purpose: plumbing)
  vep-indel-train, vep-brca1-train   class-balanced train_pool samples for harness-SFT teacher runs (access train;
                                 the native SFT data is still exported from the manifest, never from task dirs)

One Harbor dataset per (interface, DNA condition, text level): <family>/<interface>-<dna>-<level>/<task>
  DNA conditions  wt [ref, var] | no_dna [] | revert_ref [ref, ref] (locus, no variant) |
                  scramble [shuffle(ref), shuffle(var)] | swap_geom [donor ref, donor var] (opposite label,
                  same geometry class, other gene/exon; harness-subset rows only)
  text levels     gene  "A variant in gene G on chromosome C. Is this variant benign or pathogenic?"
                  chr   "A variant on chromosome C. ..."                       (no gene: no text gene prior)
                  geom  "A variant on chromosome C: <geometry/consequence>. ..." (the shallow baseline as text)
One fixed template per level, never varied with the label; the source's own question text is never shown.
Inputs: question, task_kind, + DNA keys per interface (geometry fields are never agent-visible).
Host-only metadata in <family>/_meta: index.jsonl (task: vep, gold, cluster, ...), handles.json, sequences.jsonl.

    python -m dnaharness.adapters.vep.adapter --family vep-indel --interfaces native raw \
        --conditions wt:chr no_dna:chr revert_ref:chr wt:gene no_dna:gene no_dna:geom
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from dnaharness import config
from dnaharness.adapters.common import (hmac_hex, make_handle, reset_dir, seq_sha, sif_path, write_solution,
                                        write_task_toml, write_verifier)
from dnaharness.data.vep import build as B

TEMPLATES = Path(__file__).parent / "templates"
SCORING_PY = Path(__file__).resolve().parents[2] / "runtime" / "scoring.py"
INTERFACES = ("raw", "native", "native_raw")
DNA_CONDITIONS = ("wt", "no_dna", "revert_ref", "scramble", "swap_geom")
TEXT_LEVELS = ("gene", "chr", "geom")
SUBSET_ONLY = {"scramble", "swap_geom"}            # built for harness-subset rows only
TASK_KIND = "vep"
ALLOWED_KEYS = {
    "raw": {"question", "task_kind", "reference_sequence", "variant_sequence"},
    "native": {"question", "task_kind", "dna_handles"},
    "native_raw": {"question", "task_kind", "reference_sequence", "variant_sequence", "dna_handles"},
}
FAMILIES = {
    # family: (source or None for both, role, access, rows per source or 0 = all)
    "vep-indel": ("indel", "eval", "eval", 0),
    "vep-brca1": ("brca1", "eval", "eval", 0),
    "vep-indel-dev": ("indel", "dev", "dev", 0),
    "vep-brca1-dev": ("brca1", "dev", "dev", 0),
    "vep-smoke": (None, "dev", "plumbing", 5),
    # Recursion study (2026-11-24): teacher-trajectory tasks for harness SFT (access class train). A seeded,
    # class-balanced sample of the train pool (TRAIN_SEED); no gene / locus / exon shared with eval or dev.
    "vep-indel-train": ("indel", "train_pool", "train", 600),
    "vep-brca1-train": ("brca1", "train_pool", "train", 400),
}
TRAIN_SEED = 20261124
TEMPLATE_TEXT = {
    "gene": "A variant in gene {gene} on chromosome {chrom}. Is this variant benign or pathogenic?",
    "chr": "A variant on chromosome {chrom}. Is this variant benign or pathogenic?",
    "geom": "A variant on chromosome {chrom}: {geom_text}. Is this variant benign or pathogenic?",
}


def question(row, level: str) -> str:
    return TEMPLATE_TEXT[level].format(gene=row["gene"], chrom=row["chrom"], geom_text=row["geom_text"])


def _scramble(seq: str, seed_key: str) -> str:
    r = random.Random(seed_key)
    s = list(seq)
    r.shuffle(s)
    return "".join(s)


def dna_for(row, dna: str, windows: Dict[str, Tuple[str, str]], manifest_idx) -> Tuple[List[str], Optional[str]]:
    """(list of DNA windows, donor_row_id) for one row under a DNA condition."""
    ref, var = windows[row["row_id"]]
    if dna == "wt":
        return [ref, var], None
    if dna == "no_dna":
        return [], None
    if dna == "revert_ref":
        return [ref, ref], None
    if dna == "scramble":
        return [_scramble(ref, row["row_id"] + "|ref"), _scramble(var, row["row_id"] + "|var")], None
    if dna == "swap_geom":
        donor = row.get("swap_donor_row_id")
        if not isinstance(donor, str):
            return None, None
        return list(windows[donor]), donor
    raise ValueError(dna)


def build_inputs(q: str, seqs_in: List[str], interface: str, episode_id: str, key: str,
                 handles_out: Dict[str, str], seqs_out: Dict[str, str]) -> dict:
    inputs: dict = {"question": q, "task_kind": TASK_KIND}
    if seqs_in:
        ref, var = seqs_in
        if interface in ("raw", "native_raw"):
            inputs["reference_sequence"] = ref
            inputs["variant_sequence"] = var
        if interface in ("native", "native_raw"):
            hs = {}
            for role, s in (("reference", ref), ("variant", var)):
                sha = seq_sha(s)
                h = make_handle(key, episode_id, role, sha)
                handles_out[h] = sha
                seqs_out[sha] = s
                hs[role] = h
            inputs["dna_handles"] = hs
    assert set(inputs) <= ALLOWED_KEYS[interface], (interface, set(inputs))
    return inputs


def render_instruction(inputs: dict) -> str:
    lines, tools = [], ""
    if "reference_sequence" in inputs:
        lines.append("- `reference_sequence`, `variant_sequence`: reference and variant DNA "
                     "(the same 2,048-base window, centred on the variant).")
        tools = ("\nPython helpers for examining sequences are importable as "
                 "`from dnah_runtime import seqtools` (find_differences, show_alignment, subsequence, "
                 "reverse_complement, gc_content, translate, find_motif).\n")
    if "dna_handles" in inputs:
        lines.append("- `dna_handles`: opaque handles standing for the reference and variant DNA.")
    return (TEMPLATES / "instruction.md").read_text().format(
        input_lines="\n".join(lines) + ("\n" if lines else ""), tool_lines=tools)


def parse_conditions(specs: Iterable[str]) -> List[Tuple[str, str]]:
    out = []
    for s in specs:
        dna, _, level = s.partition(":")
        if dna not in DNA_CONDITIONS or level not in TEXT_LEVELS:
            raise ValueError(f"condition {s!r}: expected <{'|'.join(DNA_CONDITIONS)}>:<{'|'.join(TEXT_LEVELS)}>")
        out.append((dna, level))
    return out


def select_rows(man: pd.DataFrame, family: str, subset_only: bool = False) -> pd.DataFrame:
    src, role, _, n = FAMILIES[family]
    d = man[man.role == role]
    if src:
        d = d[d.source == src]
    if subset_only:
        d = d[d.harness_subset]
    if n and role == "train_pool":       # class-balanced seeded sample (n / 2 per label)
        d = pd.concat([g.sort_values("row_id").sample(n=n // 2, random_state=TRAIN_SEED)
                       for _, g in d.groupby("label")])
    elif n:
        d = pd.concat([g.sort_values("row_id").head(n) for _, g in d.groupby("source")])
    return d.sort_values("row_id")


def run(family: str, interfaces: Iterable[str], conds: List[Tuple[str, str]], out_dir: Optional[Path] = None,
        limit: int = 0, overwrite: bool = False, sif: Optional[str] = None) -> dict:
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; known: {sorted(FAMILIES)}")
    out_dir = Path(out_dir or config.path("datasets") / family)
    _, role, access, _ = FAMILIES[family]
    key = config.load_secrets(create=True)["handle_hmac_key"]
    man = B.load_manifest()
    w = B.load_windows()
    windows = dict(zip(w.row_id, zip(w.ref_w, w.var_w)))
    label_of = dict(zip(man.row_id, man.label))
    score_py = (TEMPLATES / "score.py").read_text()
    scoring_py = SCORING_PY.read_text()
    sif = sif or sif_path()

    meta = out_dir / "_meta"
    meta.mkdir(parents=True, exist_ok=True)
    handles: Dict[str, str] = json.loads((meta / "handles.json").read_text()) if (meta / "handles.json").exists() else {}
    seqs: Dict[str, str] = {}
    if (meta / "sequences.jsonl").exists():
        for line in (meta / "sequences.jsonl").read_text().splitlines():
            d = json.loads(line)
            seqs[d["sha"]] = d["seq"]
    index: Dict[str, dict] = {}
    if (meta / "index.jsonl").exists():
        for line in (meta / "index.jsonl").read_text().splitlines():
            d = json.loads(line)
            index[d["task_name"]] = d

    n_written = 0
    for dna, level in conds:
        rows = select_rows(man, family, subset_only=dna in SUBSET_ONLY)
        if limit:
            rows = rows.head(limit)
        for _, row in rows.iterrows():
            seqs_in, donor = dna_for(row, dna, windows, None)
            if seqs_in is None:                       # swap_geom without an eligible donor
                continue
            q = question(row, level)
            for itf in interfaces:
                cond = f"{dna}-{level}"
                episode_id = hmac_hex(key, f"vep|{row.row_id}|{cond}|{itf}", 12)
                task_name = f"vep-{episode_id}"
                tdir = out_dir / f"{itf}-{cond}" / task_name
                inputs = build_inputs(q, seqs_in, itf, episode_id, key, handles, seqs)
                gold = {"answer": row.label, "mode": "binary"}
                index[task_name] = {
                    "task_name": task_name, "episode_id": episode_id, "row_id": row.row_id, "task": TASK_KIND,
                    "condition": cond, "dna_condition": dna, "text_level": level, "interface": itf,
                    "dataset": f"{itf}-{cond}", "gold": gold, "source": row.source,
                    "geom_class": row.geom_class, "role": role,
                    "sample_weight": None if pd.isna(row.sample_weight) else float(row.sample_weight),
                    "donor_row_id": donor, "donor_label": label_of.get(donor) if donor else None,
                    "has_dna": bool(seqs_in), "dna_shas": [seq_sha(s) for s in seqs_in],
                    "handles": inputs.get("dna_handles"),
                }
                if not reset_dir(tdir, overwrite):
                    continue
                env = tdir / "environment"
                env.mkdir()
                (env / "inputs.json").write_text(json.dumps(inputs))
                (tdir / "instruction.md").write_text(render_instruction(inputs))
                write_task_toml(tdir, name=task_name, description="variant effect (opaque episode)",
                                metadata={"episode_id": episode_id, "interface": itf, "benchmark": "vep",
                                          "access": access, "role": role}, sif=sif)
                write_verifier(tdir, score_py, gold)
                (tdir / "tests" / "scoring.py").write_text(scoring_py)
                write_solution(tdir, row.label)
                n_written += 1

    (meta / "handles.json").write_text(json.dumps(handles, indent=0, sort_keys=True))
    with open(meta / "sequences.jsonl", "w") as fh:
        for sha in sorted(seqs):
            fh.write(json.dumps({"sha": sha, "seq": seqs[sha]}) + "\n")
    with open(meta / "index.jsonl", "w") as fh:
        for tn in sorted(index):
            fh.write(json.dumps(index[tn]) + "\n")
    return {"family": family, "tasks_written": n_written, "index_size": len(index), "handles": len(handles),
            "sequences": len(seqs), "out": str(out_dir)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--interfaces", nargs="+", default=["native"], choices=INTERFACES)
    ap.add_argument("--conditions", nargs="+", default=["wt:chr"], help="<dna>:<level>, e.g. wt:chr no_dna:geom")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--sif", default=None)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.family, a.interfaces, parse_conditions(a.conditions),
                         Path(a.output_dir) if a.output_dir else None, a.limit, a.overwrite, a.sif), indent=2))


if __name__ == "__main__":
    main()
