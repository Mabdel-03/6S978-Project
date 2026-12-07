"""M04 — PertReasonQA reference replication on D07 ``hf:yiminggao618/PertReasonQA@73ee605`` (spec §7 M04, §5.2;
decision DR-018).

Positive input allowlisting (mandatory). A PRIVATE step (``m04_index``) reads the locked release (every file is
hash-checked against ``locks/sources.lock.json``; a mismatch is a hard stop) and keeps ONLY these prompt fields per
item: cell type, perturbation type and text, effect gene, the discretized basal levels shown in the prompt, the
retrieved edges shown in the prompt (path-conditioned variant only) and the allowed entity set. Each test item is
accepted only if ``render_native`` re-creates the released prompt byte-for-byte from those fields, which proves the
prompt carries nothing else. Labels, ``triplets_ref``/``triplets_uncond``, reasoning text and raw basal values never
leave the private phase. The public builder reads only the allowlisted index (``derived/panels/<v>/M04/items.jsonl``)
under the private-read guard, which also covers ``raw/D07``.

Variants (spec: "no_path primary; reference_path_conditioned separate")
* ``no_path``: the release's ``prompt_no_path_jsonl``. Audit (DR-018): its entity set and basal listing equal
  ents(triplets_cell_cond) ∩ (basal_context ∪ perturbation ∪ effect gene) in every test item, i.e. they are selected
  through a graph field. It is the primary M04 view but NOT claimed outcome-blind.
* ``reference_path_conditioned``: the release's ``prompt_cell_cond_path_jsonl``, which shows triplets_cell_cond, a
  largely a superset of the outcome-consistent reference paths (triplets_ref ⊆ triplets_cell_cond in 91-98% of items
  per fold). Reported separately and never as clean forward prediction.

Partitions: the ten official test folds are ``test`` (strata = family × split_cell × split_pert); the official
``valid`` split (chemical, geneticRNv3; no released prompts) is ``dev`` with prompts RECONSTRUCTED from the same
template: levels from per-(cell type, family) thresholds fitted on the released test prompts' own basal values (input
fields only, no labels; reproduces 100% of test levels; values in a threshold gap are excluded and counted), entity
and listing order deterministic (perturbation first, then sorted) because the release orders them by set iteration.

Answer: one ``class_choice`` query over the release's declared order (up, down, unchanged). Original-metric
replication (outcome accuracy and macro-F1 over the 3 classes) and the standard class metrics with the predicted-class
distribution are host-side; the verifier scores class correctness plus a reference-path overlap DIAGNOSTIC for stated
claims (spec §M01: graph overlap is a reference-match diagnostic, not experimental causal truth).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from ..schemas.base import SCHEMA_VERSION
from .common import PROMPT_VERSION, TaskRecord, gene_annotation_evidence, opaque, output_contract, parent_id
from ..scoring.episode_scorer import SCORER_VERSION

RELEASE = "hf:yiminggao618/PertReasonQA@73ee605"
CLASSES = ["up", "down", "unchanged"]
VARIANT_DIRS = {"no_path": "prompt_no_path_jsonl", "reference_path_conditioned": "prompt_cell_cond_path_jsonl"}
VALID_DIR = "data_reasoning_jsonl"
FILE_RE = re.compile(r"^prqa_(?P<family>[A-Za-z0-9_]+)-split_cell_(?P<sc>id|ood_test)-split_pert_"
                     r"(?P<sp>train|valid|id_test|ood_test)-task_3way_(?P<nn>\d\d)\.jsonl$")
PROMPT_KEYS = {"id", "label", "pert_type", "prompt", "input", "output", "basal_context", "data_type"}
CELLS: dict[str, dict[str, str]] = {
    "hepg2": {"cell_line": "HepG2"}, "jurkat": {"cell_line": "Jurkat"}, "k562": {"cell_line": "K562"},
    "rpe1": {"cell_line": "RPE1"}, "a549": {"cell_line": "A549"}, "mcf7": {"cell_line": "MCF7"},
    "B cells": {"cell_type": "B cells"}, "Myeloid cells": {"cell_type": "Myeloid cells"},
    "NK cells": {"cell_type": "NK cells"}, "T cells": {"cell_type": "T cells"},
}
INSTR = {
    "no_path": ("Answer the question based on the context. You must reason using your own knowledge on the "
                "biological pathway that connects the perturbation to the effect gene."),
    "reference_path_conditioned": (
        "Answer the question based on the context and the retrieved knowledges. Note that the retrieved knowledges "
        "may contain irrelevant information. Focus only on pathways that causally connect the perturbation to the "
        "effect gene."),
}
EPISODE_INSTR = {
    "no_path": ("Answer from the supplied context and your own knowledge of the biological pathway that connects the "
                "perturbation to the effect gene."),
    "reference_path_conditioned": (
        "Answer from the supplied context and the retrieved knowledge edges, which may contain irrelevant "
        "information; focus on pathways that causally connect the perturbation to the effect gene."),
}
EXAMPLE = '[[\\"A\\", \\"inhibits\\", \\"B\\"], [\\"B\\", \\"activates\\", \\"C\\"], [\\"C\\", \\"regulates\\", \\"D\\"]]'
TASK_RE = re.compile(r"^Cell type: (?P<cell>.+) \| Perturbation \((?P<pt>genetic|chemical)\): (?P<desc>.+) \| "
                     r"Effect gene: (?P<gene>.+)$")
BASAL_PREFIX = "Basal expression levels in the unperturbed state, as discretized by the dataset authors: "
ENTITY_PREFIX = "Any causal edges you state must use only these entities: "
MAX_CLAIMS = 5
RATIONALE_MAX_WORDS = 400
LEVELS = ("low", "medium", "high")


class InventoryMismatch(RuntimeError):
    """Hard stop: a D07 file differs from the lock, or the release breaks a structural assumption."""


# ------------------------------------------------------------------------------------------------ files and folds
def fold_of(fname: str) -> dict[str, str]:
    m = FILE_RE.match(fname)
    if not m:
        raise InventoryMismatch(f"unexpected D07 file name {fname}")
    d = m.groupdict()
    return {"family": d["family"], "split_cell": d["sc"], "split_pert": d["sp"], "part": d["nn"],
            "fold": f"{d['family']}|cell_{d['sc']}|pert_{d['sp']}"}


def used_files(d07: Path) -> dict[str, list[Path]]:
    out = {v: sorted((d07 / d).glob("*.jsonl")) for v, d in VARIANT_DIRS.items()}
    out["valid"] = sorted((d07 / VALID_DIR).glob("*split_pert_valid*.jsonl"))
    return out


def verify_locked(d07: Path, lock_files: dict[str, dict[str, Any]], paths: Iterable[Path]) -> dict[str, str]:
    bad, got = [], {}
    for p in paths:
        rel = str(p.relative_to(d07))
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        got[rel] = h
        if rel not in lock_files or lock_files[rel].get("sha256") != h:
            bad.append(rel)
    if bad:
        raise InventoryMismatch(f"D07 files differ from locks/sources.lock.json: {bad}")
    return got


# ------------------------------------------------------------------------------------------------ native template
def render_native(f: dict[str, Any]) -> str:
    """The release's prompt template, re-created from allowlisted fields only."""
    g, pt, desc, cell, v = f["gene"], f["pert_type"], f["perturbation_text"], f["cell"], f["variant"]
    short = short_text(pt, desc)
    s = (f"You are an expert biologist. Your goal is to determine: Is the expression of {g} up, down, or unchanged "
         f"after {pt} perturbation {short} in {cell}?\n{INSTR[v]}\n\n## Task Information\n- **Cell Type:** {cell}\n"
         f"- **Perturbation ({pt}):** {desc}\n- **Effect Gene:** {g}\n\n## Basal Expression Context\n"
         "The basal gene expression levels in the pathway are:\n" + "".join(f"- {a}: {b}\n" for a, b in f["basal"]))
    if v == "reference_path_conditioned":
        s += "\n## Retrieved Knowledges\n" + "".join(f"- {' '.join(t)}\n" for t in f["retrieved"])
    s += (f"\n## Question\nIs the expression of {g} up, down, or unchanged after the {pt} perturbation {short} in "
          f"{cell}? Answer with either \"up\", \"down\", or \"unchanged\".\nPlease reason step by step. Structure "
          "your response in exactly 3 blocks:\n1. <thinking>Your step-by-step biological reasoning here.</thinking>\n"
          "2. <answer>up</answer> OR <answer>down</answer> OR <answer>unchanged</answer>\n3. <triplet>A JSON list of "
          f"causal edges from your reasoning, e.g., {EXAMPLE}. Entities must come from this set: "
          f"{json.dumps(f['entities'])}.</triplet>")
    return s


_GENETIC_NOTE = re.compile(r" \(CRISPR[ia] (?:represses|activates) .+\)$")


def short_text(pert_type: str, desc: str) -> str:
    """Head/question sentences drop the genetic parenthetical ("(CRISPRi represses X)"); chemicals are verbatim."""
    return desc if pert_type == "chemical" else _GENETIC_NOTE.sub("", desc)


def _perts(inp: dict[str, Any]) -> list[str]:
    p = inp["pert"]
    return [str(x) for x in p] if isinstance(p, list) else [str(p)]


def modality_of(pert_type: str, desc: str) -> str:
    if pert_type == "chemical":
        return "chemical"
    if desc.startswith("CRISPRi knockdown of "):
        return "crispri"
    if desc.startswith("CRISPRa overexpression of "):
        return "crispra"
    raise InventoryMismatch(f"unknown genetic perturbation text {desc!r}")


def genetic_text(modality: str, perts: list[str]) -> str:
    j = " and ".join(perts)
    if modality == "crispri":
        return f"CRISPRi knockdown of {j} (CRISPRi represses {j})"
    return f"CRISPRa overexpression of {j} (CRISPRa activates {j})"


def parse_released(rec: dict[str, Any], variant: str) -> dict[str, Any] | None:
    """Allowlisted fields of one released prompt record, or None if the prompt does not fit the template."""
    p, inp = rec["prompt"], rec["input"]
    pt = rec["pert_type"]
    m = re.search(r"^- \*\*Perturbation \((genetic|chemical)\):\*\* (.+)$", p, re.M)
    if not m or m.group(1) != pt:
        return None
    desc = m.group(2)
    try:
        sec = p.split("The basal gene expression levels in the pathway are:\n", 1)[1].split("\n## ", 1)[0]
        basal = [ln[2:].rsplit(": ", 1) for ln in sec.splitlines() if ln.startswith("- ")]
        tail = p.rsplit("Entities must come from this set: ", 1)[1]
        if not tail.endswith(".</triplet>"):
            return None
        entities = json.loads(tail[: -len(".</triplet>")])
    except (IndexError, ValueError):
        return None
    retrieved = None
    if variant == "reference_path_conditioned":
        cc = {f"{a} {r} {b}": [a, r, b] for a, r, b in (rec.get("output") or {}).get("triplets_cell_cond", [])}
        try:
            ksec = p.split("\n## Retrieved Knowledges\n", 1)[1].split("\n## ", 1)[0]
        except IndexError:
            return None
        lines = [ln[2:] for ln in ksec.splitlines() if ln.startswith("- ")]
        if any(ln not in cc for ln in lines):
            return None
        retrieved = [cc[ln] for ln in lines]
    f = {"cell": str(inp["cell_type"]), "pert_type": pt, "perturbation_text": desc, "gene": str(inp["gene"]),
         "perts": _perts(inp), "basal": [[a, b] for a, b in basal], "retrieved": retrieved, "entities": entities,
         "variant": variant}
    return f if render_native(f) == p else None


# ------------------------------------------------------------------------------------------------ dev reconstruction
def _ents(tr) -> set[str]:
    return {x for t in tr for x in (t[0], t[2])}


def fit_thresholds(obs: Iterable[tuple[str, str, float, str]]) -> dict[str, Any]:
    """obs = (cell, family, value, level) from RELEASED test prompts. Per key: max/min per level; must separate."""
    lv: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: {k: [] for k in LEVELS})
    for cell, fam, v, l in obs:
        lv[(cell, fam)][l].append(float(v))
    out = {}
    for (cell, fam), d in sorted(lv.items()):
        rng = {k: ([min(x), max(x)] if x else None) for k, x in d.items()}
        ok = all(rng[a] is None or rng[b] is None or rng[a][1] < rng[b][0] for a, b in (("low", "medium"),
                                                                                         ("medium", "high"),
                                                                                         ("low", "high")))
        out[f"{cell}|{fam}"] = {"range": rng, "n": {k: len(x) for k, x in d.items()}, "separable": ok}
    return out


def level_of(v: float, th: dict[str, Any]) -> str | None:
    r = th["range"]
    lo, me, hi = r["low"], r["medium"], r["high"]
    if lo and v <= lo[1]:
        return "low"
    if me and me[0] <= v <= me[1]:
        return "medium"
    if hi and v >= hi[0]:
        return "high"
    return None  # in a gap between observed level ranges: ambiguous


def reconstruct_valid(rec: dict[str, Any], family: str, thresholds: dict[str, Any], variant: str
                      ) -> tuple[dict[str, Any] | None, str | None]:
    inp, out = rec["input"], rec["output"]
    cell, gene, perts = str(inp["cell_type"]), str(inp["gene"]), _perts(inp)
    pt = "chemical" if inp["pert_type"] == "chemical" else "genetic"
    key = f"{cell}|{family}"
    th = thresholds.get(key)
    if th is None or not th["separable"]:
        return None, "no_threshold_for_cell_family"
    basal_ctx = rec["basal_context"]
    allow = set(basal_ctx) | set(perts) | {gene}
    ents = _ents(out["triplets_cell_cond"]) & allow
    entities = [p for p in perts if p in ents] + sorted(ents - set(perts))
    if entities[: len(perts)] != perts:
        return None, "perturbation_not_in_entity_set"
    basal = []
    for g in entities:
        if g in basal_ctx:
            lvl = level_of(float(basal_ctx[g]), th)
            if lvl is None:
                return None, "discretization_ambiguous"
            basal.append([g, lvl])
    desc = perts[0] if pt == "chemical" else genetic_text("crispri", perts)
    f = {"cell": cell, "pert_type": pt, "perturbation_text": desc, "gene": gene, "perts": perts, "basal": basal,
         "retrieved": [list(t) for t in out["triplets_cell_cond"]] if variant == "reference_path_conditioned"
         else None, "entities": entities, "variant": variant}
    return f, None


# ------------------------------------------------------------------------------------------------ public episode
def _target(p: str, resolve: Callable[[str], str | None]) -> str:
    h = resolve(p)
    return h if h else f"symbol:{p}"


def public_m04(row: dict[str, Any], resolve: Callable[[str], str | None],
               symbol_of: Callable[[str], str | None]) -> TaskRecord:
    f, v = row["fields"], row["variant"]
    if f["cell"] not in CELLS:
        raise InventoryMismatch(f"unknown cell type {f['cell']!r}")
    mod = modality_of(f["pert_type"], f["perturbation_text"])
    if mod == "chemical":
        inter = {"intervention_id": "i1", "kind": "chemical", "targets": [f["perts"][0]], "dose": None,
                 "compound": {"name": f["perts"][0], "smiles": None, "pubchem_cid": None}}
        ids = []
    else:
        inter = {"intervention_id": "i1", "kind": mod, "targets": [_target(p, resolve) for p in f["perts"]]}
        ids = [t for t in inter["targets"] if t.startswith("HGNC:")]
    readout = _target(f["gene"], resolve)
    ids += [readout] if readout.startswith("HGNC:") else []
    ev = [gene_annotation_evidence(ids, symbol_of),
          {"evidence_id": "task", "kind": "model_native_input", "source": f"{RELEASE} task fields (allowlisted)",
           "text": f"Cell type: {f['cell']} | Perturbation ({f['pert_type']}): {f['perturbation_text']} | "
                   f"Effect gene: {f['gene']}"},
          {"evidence_id": "basal", "kind": "measured_support", "source": f"{RELEASE} basal context (allowlisted)",
           "text": BASAL_PREFIX + "; ".join(f"{a}: {b}" for a, b in f["basal"]) + "."}]
    if v == "reference_path_conditioned":
        w = max(2, len(str(len(f["retrieved"]))))
        ev += [{"evidence_id": f"kg{i + 1:0{w}d}", "kind": "knowledge_graph_edge",
                "source": f"{RELEASE} retrieved cell-conditioned knowledge (contains the outcome-consistent "
                          "reference paths)", "text": f"{a} {r} {b}"} for i, (a, r, b) in enumerate(f["retrieved"])]
    ev.append({"evidence_id": "entities", "kind": "stipulated_rule", "source": f"{RELEASE} prompt constraint",
               "text": ENTITY_PREFIX + json.dumps(f["entities"])})
    question = (f"Is the expression of {f['gene']} up, down, or unchanged after the {f['pert_type']} perturbation "
                f"{short_text(f['pert_type'], f['perturbation_text'])} in {f['cell']}? {EPISODE_INSTR[v]}")
    ctx = {"species": "human", **CELLS[f["cell"]],
           "protocol": f"PertReasonQA item ({row['family']}); perturbation data as processed by the dataset authors"}
    eid = opaque("M04", v, row["fold"], row["orig_id"])
    ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid,
          "parent_episode_id": parent_id(f"M04|{row['fold']}|{row['orig_id']}", v), "task_family": "M04",
          "track": "mechanism", "information_regime": "knowledge" if v == "reference_path_conditioned" else "closed",
          "context": ctx, "interventions": [inter], "baseline_inputs": [], "evidence": ev,
          "support_observations": [],
          "queries": [{"query_id": "q01", "condition_id": "i1", "readout": {"kind": "gene", "id": readout},
                       "prediction_kind": "class_choice", "candidates": list(CLASSES), "effect_scale": "categorical",
                       "reference_frame": "matched_control"}],
          "output_contract": output_contract(max_claims=MAX_CLAIMS, claims_required=False,
                                             rationale_max_words=RATIONALE_MAX_WORDS),
          "prompt_version": PROMPT_VERSION, "question": question}
    meta = {"family": "M04", "profile": "D07_official", "partition": row["partition"], "view": v, "variant": v,
            "fold": row["fold"], "dataset_family": row["family"], "split_cell": row["split_cell"],
            "split_pert": row["split_pert"], "orig_id": row["orig_id"], "source_file": row["source_file"],
            "cell": f["cell"], "pert_type": f["pert_type"], "modality": mod, "is_combo": len(f["perts"]) > 1,
            "prompt_reconstructed": row["prompt_reconstructed"], "prompt_sha256": row["prompt_sha256"],
            "cluster_id": f"M04:{f['cell']}|{'+'.join(f['perts'])}", "lineage": row.get("lineage", {}),
            "graph_field_dependent_context": True}
    return TaskRecord("M04", ep, None, meta)


def native_prompt(ep: dict[str, Any]) -> str:
    """Re-create the release's native prompt from the PUBLIC episode alone (native-protocol adapters)."""
    by = {e["evidence_id"]: e for e in ep["evidence"]}
    v = next(k for k, s in EPISODE_INSTR.items() if ep["question"].endswith(s))
    m = TASK_RE.match(by["task"]["text"])
    if not m:
        raise ValueError("task evidence does not match the native field format")
    btxt = by["basal"]["text"]
    if not (btxt.startswith(BASAL_PREFIX) and btxt.endswith(".")):
        raise ValueError("basal evidence does not match the native field format")
    body = btxt[len(BASAL_PREFIX):-1]
    basal = [x.rsplit(": ", 1) for x in body.split("; ")] if body else []
    kg = sorted((e for e in ep["evidence"] if e["kind"] == "knowledge_graph_edge"), key=lambda e: e["evidence_id"])
    f = {"cell": m["cell"], "pert_type": m["pt"], "perturbation_text": m["desc"], "gene": m["gene"], "basal": basal,
         "retrieved": [[e["text"]] for e in kg] if v == "reference_path_conditioned" else None,
         "entities": json.loads(by["entities"]["text"][len(ENTITY_PREFIX):]), "variant": v}
    return render_native(f)


# ------------------------------------------------------------------------------------------------ gold
def gold_m04(rec: TaskRecord, label: str, ref_triplets: list[list[str]], entities: list[str],
             exposure: str) -> dict[str, Any]:
    if label not in CLASSES:
        raise InventoryMismatch(f"unexpected label {label!r}")
    m = rec.meta
    lin = m.get("lineage") or {}
    strata = {"fold": m["fold"], "dataset_family": m["dataset_family"], "split_cell": m["split_cell"],
              "split_pert": m["split_pert"], "variant": m["variant"], "partition": m["partition"],
              "cell": m["cell"], "pert_type": m["pert_type"], "modality": m["modality"],
              "is_combo": str(m["is_combo"]).lower(), "prompt_reconstructed": str(m["prompt_reconstructed"]).lower(),
              "graph_field_dependent_context": "true", "exposure": exposure,
              "lineage_source": str(lin.get("source", "none")),
              "public_release_exposure": "exposure_possible:pertreasonqa_public_release"}
    q = {"query_id": "q01", "eligible": True, "ineligibility_reason": None, "label_state": None,
         "categorical_label": label, "point_estimate": None, "interval": None,
         "eligible_metrics": ["accuracy", "macro_f1_3way", "reference_path_overlap_diagnostic"],
         "accepted_alternatives": [], "cluster_id": m["cluster_id"], "experimental_units": [m["orig_id"]],
         "strata": strata}
    cfg = {"class_order": list(CLASSES), "reference_triplets": [list(t) for t in ref_triplets],
           "entity_set": list(entities),
           "original_metrics": "accuracy and macro-F1 over up/down/unchanged (host-side); not documented in the "
                               "release at @73ee605, paper parity unverified",
           "reference_path_overlap": "diagnostic only: claim (subject, object) pairs and signs vs triplets_ref"}
    return {"schema_version": SCHEMA_VERSION, "episode_id": rec.episode_id, "truth_type": "measured_outcome",
            "inference_scope": "conditional_screen", "label_policy_id": "pertreasonqa@73ee605:3way",
            "label_policy_sha256": hashlib.sha256(b"pertreasonqa@73ee605:label in {up,down,unchanged}").hexdigest(),
            "scorer": {"family": "M04", "version": SCORER_VERSION, "config": cfg},
            "queries": [q], "mechanism_reference": None,
            "provenance": {"source_ids": ["D07"], "lineage_component_ids": [f"D07:{m['cluster_id']}"],
                           "split_profile": "D07_official", "partition": m["partition"],
                           "parent_episode_id": rec.episode["parent_episode_id"]}}


# ------------------------------------------------------------------------------------------------ audits
SIGN = {"activates": 1, "activates (AGONIST)": 1, "increases the amount of": 1, "inhibits": -1, "blocks": -1,
        "decreases the amount of": -1}


def implied_direction(triplets, perts: list[str], gene: str, modality: str, max_len: int = 6) -> str:
    """Majority sign over simple signed paths pert -> gene (unsigned edges break a path); knockdown flips."""
    adj: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for a, r, b in triplets:
        adj[a].append((b, SIGN.get(r, 0)))
    signs: list[int] = []

    def dfs(u: str, sg: int, seen: frozenset, d: int) -> None:
        if u == gene and d > 0:
            signs.append(sg)
            return
        if d >= max_len:
            return
        for w, s in adj[u]:
            if w not in seen and s != 0:
                dfs(w, sg * s, seen | {w}, d + 1)

    for p in perts:
        dfs(p, 1, frozenset({p}), 0)
    if not signs:
        return "none"
    tot = sum(signs) * (-1 if modality == "crispri" else 1)
    return "conflict" if tot == 0 else ("up" if tot > 0 else "down")


class AuditAccumulator:
    """Aggregates only (no per-item label leaves the private phase)."""

    def __init__(self) -> None:
        self.dep: dict[str, Counter] = defaultdict(Counter)
        self.sign: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
        self.labels: dict[str, Counter] = defaultdict(Counter)

    def add(self, fold: str, rec: dict[str, Any], f: dict[str, Any], modality: str) -> None:
        o = rec.get("output") or {}
        ref, cc, unc = o.get("triplets_ref", []), o.get("triplets_cell_cond", []), o.get("triplets_uncond", [])
        ents = set(f["entities"])
        allow = set(rec["basal_context"]) | set(f["perts"]) | {f["gene"]}
        c = self.dep[fold]
        c["n"] += 1
        c["entities==ents(cell_cond)&(basal|pert|gene)"] += ents == (_ents(cc) & allow)
        c["entities==ents(triplets_ref)"] += ents == _ents(ref)
        c["entities>=ents(triplets_ref)"] += ents >= _ents(ref)
        c["entities==ents(triplets_uncond)&(basal|pert|gene)"] += ents == (_ents(unc) & allow)
        c["basal_listed==entities&basal_keys"] += {a for a, _ in f["basal"]} == ents & set(rec["basal_context"])
        c["triplets_ref<=triplets_cell_cond"] += {tuple(t) for t in ref} <= {tuple(t) for t in cc}
        c["triplets_cell_cond==triplets_ref"] += {tuple(t) for t in ref} == {tuple(t) for t in cc}
        lab = rec["label"]
        self.labels[fold][lab] += 1
        for name, tr in (("triplets_ref", ref), ("triplets_cell_cond", cc), ("triplets_uncond", unc)):
            self.sign[fold][name][(lab, implied_direction(tr, f["perts"], f["gene"], modality))] += 1

    def report(self) -> dict[str, Any]:
        out = {}
        for fold in sorted(self.dep):
            sg = {}
            for name, c in self.sign[fold].items():
                dec = sum(v for (l, i), v in c.items() if l in ("up", "down") and i in ("up", "down"))
                agr = sum(v for (l, i), v in c.items() if l in ("up", "down") and i == l)
                sg[name] = {"decided_up_down": dec, "agree": agr, "agreement": agr / dec if dec else None,
                            "unchanged_items_implied": dict(sorted(
                                (i, v) for (l, i), v in c.items() if l == "unchanged"))}
            out[fold] = {"graph_dependence": dict(self.dep[fold]), "label_counts": dict(self.labels[fold]),
                         "sign_composition_vs_label": sg}
        return out


def lineage_index(exposure_rows: Iterable[dict[str, Any]], assignments: dict[str, dict[str, str]]
                  ) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """(cell_line lower, intervention key or chemical:<name lower>) -> our conditions (source, node, exposure,
    partition per built split profile)."""
    idx: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in exposure_rows:
        ctx = dict(kv.split("=", 1) for kv in r["context_key"].split("|") if "=" in kv)
        cl = ctx.get("cell_line", "").lower()
        ctx8 = r["condition_id"].split(":")[1]
        node = f"cond:{r['source_id']}:{r['store']}:{ctx8}:{r['intervention_key']}"
        parts = {p: a.get(node) for p, a in assignments.items() if node in a}
        ik = r["intervention_key"]
        keys = [ik]
        if ik.startswith("chemical:compound:"):
            keys.append("chemical:" + ik[len("chemical:compound:"):].rsplit("@", 1)[0].lower())
        for k in keys:
            idx[(cl, k)].append({"source": r["source_id"], "node": node, "status": r["status"], "level": r["level"],
                                 "partitions": parts})
    return idx


def _has_level(level: Any) -> bool:
    """Exposure rows without a level carry None or NaN (parquet null); NaN is truthy, so test explicitly."""
    return isinstance(level, str) and level != ""


def link_item(f: dict[str, Any], modality: str, resolve: Callable[[str], str | None],
              idx: dict[tuple[str, str], list[dict[str, Any]]], legacy: dict[str, dict[str, set[str]]]
              ) -> dict[str, Any]:
    cl = f["cell"].lower()
    if modality == "chemical":
        key = "chemical:" + f["perts"][0].lower()
    else:
        hs = [resolve(p) for p in f["perts"]]
        if any(h is None for h in hs):
            return {"source": "none", "reason": "unmapped_target"}
        key = "+".join(sorted(f"{modality}:{h}" for h in hs))
    hits = idx.get((cl, key), [])
    out: dict[str, Any] = {"source": "+".join(sorted({h["source"] for h in hits})) or "none", "key": key,
                           "n_nodes": len({h["node"] for h in hits})}
    if hits:
        out["exposure"] = sorted({f"{h['status']}:{h['level']}" if _has_level(h["level"]) else h["status"]
                                  for h in hits})
        prof: dict[str, set[str]] = defaultdict(set)
        for h in hits:
            for p, part in h["partitions"].items():
                prof[p].add(part)
        out["partitions"] = {p: sorted(v) for p, v in sorted(prof.items())}
    if modality == "crispri" and len(f["perts"]) == 1:
        sub = legacy.get(cl, {})
        h = resolve(f["perts"][0])
        out["perturbqa"] = ("test" if h in sub.get("test", set()) else
                            "train" if h in sub.get("train", set()) else "absent") if sub else "no_subset"
    return out
