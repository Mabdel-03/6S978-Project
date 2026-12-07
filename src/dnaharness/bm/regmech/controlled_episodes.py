"""C_grounded episodes (spec 9.5; plan B6) from the frozen controlled corpus -> release Episodes.

The corpus ($R/bm/regmech/controlled/<corpus_id>/{train,dev,eval}.jsonl + manifest.json, written by
`controlled build`) holds matched sets (E0 base, E1 DNA-necessity, E2 graph/context-necessity, E3 screened-off edit,
E4 irrelevant edit) and ATOM episodes, each with executor gold. One corpus episode is one item, rendered under every
C condition so the conditions pair exactly:

  facts   c_symbolic                facts.predicate_values = the exact atom values; definitions, context and graph;
                                    no DNA (composition only -- the ceiling for the extraction gap)
  raw     c_raw, c_raw_min          constructs[].dna + matching_rules + definitions + context + graph
  native  c_native, c_native_min    constructs[].dna_handle (native DNA interface); otherwise identical to raw
  atoms   c_atoms_raw, c_atoms_native  ATOM members: one predicate, no graph; the target is its value

Gold: target_output = the executor's output (ATOM: the predicate value). gold.evidence carries node_values (graph
nodes + atom values, for rule_application claims), contexts.synthetic_context (context_value claims), the shown
sequences and the planted element spans as relevant regions (substring claims). Generator metadata (planted
elements, structure flags, prior strata, set/twin ids) goes to the private index meta only; the public inputs are a
subset of controlled.PUBLIC_FIELDS.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from .contracts import ContractError
from .episodes import Episode, base_gold, base_inputs, edit_table, episode_meta, rng_for

DEFAULT_CORPUS = "controlled_v1"
MEMBER_ORDER = ("E0", "E1", "E2", "E3", "E4")
GOLD_TARGET = "target_output"


def corpus_dir(corpus_id: Optional[str] = None) -> Path:
    from .provenance import regmech_root
    return regmech_root() / "controlled" / (corpus_id or DEFAULT_CORPUS)


def corpus_provenance(corpus_id: Optional[str] = None) -> Optional[dict]:
    from .harbor_export import sha256_file
    d = corpus_dir(corpus_id)
    mp = d / "manifest.json"
    if not mp.exists():
        return None
    m = json.loads(mp.read_text())
    return {"corpus_id": d.name, "manifest_sha256": sha256_file(mp), "generator_version": m.get("generator_version"),
            "config_hash": m.get("config_hash"), "split_id": m.get("split_id"),
            "audit_all_pass": (m.get("audits") or {}).get("all_pass"),
            "split_sha256": {s: sha256_file(d / f"{s}.jsonl") for s in ("dev", "eval") if (d / f"{s}.jsonl").exists()}}


def load_split(split: str, corpus_id: Optional[str] = None) -> List[dict]:
    if split == "train":
        raise ContractError("controlled train episodes are never released as tasks")
    d = corpus_dir(corpus_id)
    m = json.loads((d / "manifest.json").read_text())
    if not (m.get("audits") or {}).get("all_pass"):
        raise ContractError(f"controlled corpus {d.name} did not pass its audits (G8)")
    eps = [json.loads(x) for x in (d / f"{split}.jsonl").read_text().splitlines() if x.strip()]
    if any(e["split"] != split for e in eps):
        raise ContractError(f"{split}.jsonl holds episodes of another split")
    return eps


def _ordered_sets(eps: List[dict]) -> Dict[str, List[dict]]:
    sets: Dict[str, List[dict]] = {}
    for e in eps:
        if e["member"] != "ATOM":
            sets.setdefault(e["set_id"], []).append(e)
    for sid, members in sets.items():
        members.sort(key=lambda e: MEMBER_ORDER.index(e["member"]))
        if [e["member"] for e in members] != list(MEMBER_ORDER):
            raise ContractError(f"matched set {sid} is incomplete: {[e['member'] for e in members]}")
    return dict(sorted(sets.items()))


def _relevant_regions(ep: dict) -> Dict[str, List[List[int]]]:
    out: Dict[str, List[List[int]]] = {}
    for p in ep.get("planted") or []:
        out.setdefault(p["construct_id"], []).append([int(p["start"]), int(p["end"])])
    return {k: sorted(v) for k, v in sorted(out.items())}


def to_episode(cond: dict, ep: dict, corpus_id: str) -> Episode:
    """One corpus episode under one C condition."""
    rep = cond["representation"]
    atoms = bool(cond.get("atoms_only"))
    if atoms != (ep["member"] == "ATOM"):
        raise ContractError(f"{cond['condition_id']}: member {ep['member']} does not fit atoms_only={atoms}")
    if rep not in ("facts", "raw", "native"):
        raise ContractError(f"C_grounded has no {rep} representation")
    if atoms and rep == "facts":
        raise ContractError("an atoms-only item with the predicate value shown is not a task")
    value = int(ep["answer"] if atoms else ep["output"])
    if value not in (0, 1):
        raise ContractError(f"C gold must be 0/1, got {value}")
    seqs = {c["construct_id"]: c["dna"] for c in ep["constructs"]} if rep in ("raw", "native") else {}
    pol = {"claims": "optional", "request_sequence_claim": rep in ("raw", "native"),
           "request_context_claim": False, "request_computation_claim": not atoms}
    inp = base_inputs(cond)
    inp.update({"predicate_definitions": ep["predicate_definitions"], "evidence_policy": pol,
                "targets": [{"target_id": GOLD_TARGET, "kind": "predicate_value" if atoms else "rule_output",
                             "answer_type": "binary"}]})
    if not atoms:
        inp["rule_graph"] = ep["rule_graph"]
        inp["synthetic_context"] = ep["synthetic_context"]
    if rep == "facts":
        inp["facts"] = {"predicate_values": {k: int(v) for k, v in sorted(ep["atom_values"].items())}}
    else:
        inp["matching_rules"] = ep["matching_rules"]
        inp["constructs"] = [{"construct_id": cid, "length_bp": len(s), **({"dna": s} if rep == "raw" else
                                                                           {"dna_handle": None})}
                             for cid, s in seqs.items()]
    nodes = {**{k: int(v) for k, v in (ep.get("node_values") or {}).items()},
             **{k: int(v) for k, v in (ep.get("atom_values") or {}).items()}}
    g = base_gold(cond)
    g.update({"targets": [{"target_id": GOLD_TARGET, "value": value, "answer_type": "binary", "tolerance": 0.0}],
              "required_target_ids": [GOLD_TARGET], "evidence_policy": pol,
              "evidence": {"visible_evidence": {}, "hidden_ids": [GOLD_TARGET], "sequences": seqs,
                           "relevant_regions": _relevant_regions(ep) if seqs else {},
                           "contexts": ({"synthetic_context": dict(ep["synthetic_context"])}
                                        if ep.get("synthetic_context") else {}),
                           "context_evidence_ids": [], "motif_hits": [], "node_values": nodes,
                           "edits": edit_table(seqs) if len(seqs) > 1 else {}}})
    st = ep.get("structure") or {}
    ps = ep.get("prior_stratum") or {}
    meta = episode_meta(cond, None, None, family_split=ep["split"], answer=value, c_corpus=corpus_id,
                        c_episode_key=ep["episode_key"], c_set_id=ep["set_id"], c_twin_id=ep["twin_id"],
                        c_member=ep["member"], c_relation=ep.get("relation_to_base"),
                        c_depth=st.get("depth_simplified"), c_depth_syntactic=st.get("depth_syntactic"),
                        c_class_pool=st.get("class_pool"), c_holdout_class=st.get("holdout_class"),
                        c_holdout_kind_op=st.get("holdout_kind_op"),
                        c_composition_decisive=st.get("composition_decisive"), c_atom_kind=st.get("atom_kind"),
                        c_np_signature=st.get("np_signature"), c_operators=st.get("operators"),
                        c_predicate_kinds=st.get("predicate_kinds"), c_n_constructs=len(ep["constructs"]),
                        c_prior_naming=ps.get("naming"), c_prior_pattern_kind=ps.get("pattern_kind"),
                        c_prior_direction=ps.get("prior_direction"), c_graph_change=ep.get("graph_change"),
                        c_edit=ep.get("edit"))
    item = f"C|{ep['episode_key']}"
    return Episode(condition=cond["condition_id"], item_id=item, query_id=item, track="C_grounded", inputs=inp,
                   gold=g, meta=meta, sequences=seqs, native=(rep == "native"))


def episodes_for_release(rel: dict, conditions: Dict[str, dict]) -> Dict[str, List[Episode]]:
    """Per C condition, the release's episodes in a deterministic order (set_id, member). The full conditions take
    every matched set of the split; a condition with `n_sets` takes one seeded subset of sets that is shared by all
    such conditions (so c_raw_min and c_native_min pair exactly). Smoke releases are sliced by the caller."""
    chosen = list(conditions) if rel.get("conditions") == "all" else list(rel["conditions"])
    cids = [c for c in chosen if conditions[c]["track"] == "C_grounded"]
    if not cids:
        return {}
    corpus_id = rel.get("controlled_corpus") or DEFAULT_CORPUS
    if not (corpus_dir(corpus_id) / "manifest.json").exists():
        raise ContractError(f"release {rel['name']} needs the controlled corpus {corpus_id} (run `controlled build`)")
    split = rel.get("c_split") or ("eval" if rel["tier"] == "eval" else "dev")
    eps = load_split(split, corpus_id)
    sets = _ordered_sets(eps)
    atoms = sorted((e for e in eps if e["member"] == "ATOM"), key=lambda e: e["set_id"])
    out: Dict[str, List[Episode]] = {}
    for cid in cids:
        cond = conditions[cid]
        if cond.get("atoms_only"):
            pool = atoms
        else:
            keep = list(sets)
            k = (cond.get("n_sets") or {}).get(rel["tier"])
            if k is not None and rel["tier"] != "smoke":
                rg = rng_for("c_subset_sets", rel["seed"], split)
                pick = list(keep)
                rg.shuffle(pick)
                chosen_sets = set(pick[: int(k)])
                keep = [s for s in keep if s in chosen_sets]
            pool = [e for s in keep for e in sets[s]]
        out[cid] = [to_episode(cond, e, corpus_id) for e in pool]
    return out
