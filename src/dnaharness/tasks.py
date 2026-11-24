"""Task-family registry (host side). One entry per `task_kind`:

  kegg     KEGG variant -> disease, 37-label closed set (bio-mirage metric), manifest = paths.yaml `manifest`
  generic  non-biological harness pilot / train tasks (gold dict scored by collect.score_harness)
  vep      variant-effect prediction, benign | pathogenic (strict binary scorer), per-family manifest
  vep_panel  K variants from one region; answer = ids judged pathogenic (strict id-list scorer); per-variant
             rows live in the index (`variants`), analysis.vep_panel explodes trials into them

The prompt text and the in-sandbox scorer live in dnaharness.runtime (baked into bio-sandbox.sif, which
cannot import this module); this registry points at them and adds the host-only pieces: vocabulary,
authoritative scorer, prompt version, manifest location and the columns merged into collected trials.

Bootstrap clusters: metrics.py resamples `text_group_id` then `pair_id`. For VEP the manifest's
`cluster` (gene for indels, position block for BRCA1) is merged AS `text_group_id`, so every metric and
both bootstrap paths work unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Tuple

from dnaharness import config
from dnaharness.runtime import prompts


@dataclass(frozen=True)
class TaskSpec:
    kind: str
    prompt_version: str
    manifest: Optional[Callable[[], Path]] = None
    manifest_cols: Tuple[str, ...] = ()
    rename: dict = field(default_factory=dict)


def _vep_manifest() -> Path:
    return config.path("datasets") / "vep" / "_meta" / "manifest.parquet"


TASKS = {
    "kegg": TaskSpec(
        kind="kegg", prompt_version=prompts.prompt_version_for("kegg"),
        manifest=lambda: config.path("manifest"),
        manifest_cols=("row_id", "split", "text_group_id", "pair_id", "gene", "group_majority_label",
                       "is_minority_label", "in_cohort"),
        rename={"split": "orig_split"}),
    "generic": TaskSpec(kind="generic", prompt_version=prompts.prompt_version_for("generic")),
    "vep": TaskSpec(
        kind="vep", prompt_version=prompts.prompt_version_for("vep"), manifest=_vep_manifest,
        manifest_cols=("row_id", "source", "gene", "chrom", "cluster", "pair_id", "seen_gene", "geom_class",
                       "role", "is_minority_label"),
        rename={"cluster": "text_group_id"}),
    "vep_panel": TaskSpec(kind="vep_panel", prompt_version=prompts.prompt_version_for("vep_panel")),
}


def get(kind: str) -> TaskSpec:
    if kind not in TASKS:
        raise ValueError(f"unknown task_kind {kind!r}; known: {sorted(TASKS)}")
    return TASKS[kind]


def kind_of_index_row(idx: dict) -> Optional[str]:
    """Task kind of a dataset index row: explicit `task`, else legacy KEGG (`label`) / harness (`gold`)."""
    if idx.get("task"):
        return idx["task"]
    if idx.get("label") is not None:
        return "kegg"
    if idx.get("gold") is not None:
        return "generic"
    return None


def score(kind: str, answer: Optional[str], idx: dict) -> dict:
    """Authoritative host-side score of one trial answer against its index row."""
    if kind == "kegg":
        from dnaharness.data.kegg import label_vocabulary
        from dnaharness.data.labels import score_answer
        s = score_answer(answer, idx["label"], tuple(label_vocabulary())) if answer else None
        return {"predicted_label": s.predicted_label if s else None, "correct": bool(s and s.correct),
                "mapped": bool(s and s.mapped)}
    if kind == "vep":
        from dnaharness.data.labels import score_binary
        s = score_binary(answer, idx["gold"]["answer"])
        return {"predicted_label": s.predicted_label, "correct": s.correct, "mapped": s.mapped}
    if kind == "vep_panel":
        from dnaharness.runtime.scoring import score_panel
        g = idx["gold"]
        s = score_panel(answer, g["pathogenic"], g["ids"])
        return {"panel_valid": s["valid"], "panel_predicted": None if s["predicted"] is None else ",".join(s["predicted"]),
                "panel_f1": s["f1"], "panel_tp": s["tp"], "panel_fp": s["fp"], "panel_fn": s["fn"],
                "panel_n_correct": s["n_correct"], "panel_n": s["n"], "correct": s["exact"], "mapped": s["valid"]}
    raise ValueError(f"score(): no host scorer registered for {kind!r}")
