"""Judge items on disk, the cost preflight, and blinded human review forms.

* ``items.jsonl`` holds the judge-visible part of each item; ``items.private.jsonl`` holds its meta (system, run,
  draw, episode). Only the first is ever read to build a request.
* ``project_cost`` counts tokens on a sample (``count_tokens``; offline it falls back to chars/4, flagged) and
  projects batch cost with packet-prefix caching; ``enforce_budget`` drops draws > 0 first if over ``max_usd``.
* ``export_forms`` writes blinded human forms (spec §10.3) keyed by a second salted id, with the key file
  separate, so a later human calibration subset can be added without exposing system identity.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from ..hashing import sha256_obj
from .canonicalize import Canonical
from .judge import JudgeItem, build_params


def item_to_json(it: JudgeItem) -> tuple[dict, dict]:
    pub = {"item_id": it.item_id, "kind": it.kind, "family": it.family, "packet_key": it.packet_key,
           "packet": it.packet, "answer": {"claims_table": it.answer.claims_table, "rationale": it.answer.rationale,
                                           "n_claims": it.answer.n_claims, "transforms": it.answer.transforms},
           "allowed_reference_ids": sorted(it.allowed_reference_ids), "allowed_arms": sorted(it.allowed_arms)}
    return pub, {"item_id": it.item_id, **it.meta}


def item_from_json(pub: dict, meta: dict | None = None) -> JudgeItem:
    a = pub["answer"]
    return JudgeItem(item_id=pub["item_id"], kind=pub["kind"], family=pub["family"], packet_key=pub["packet_key"],
                     packet=pub["packet"], answer=Canonical(a["claims_table"], a["rationale"], a["n_claims"],
                                                            a.get("transforms", {})),
                     allowed_reference_ids=frozenset(pub["allowed_reference_ids"]),
                     allowed_arms=frozenset(pub["allowed_arms"]), meta=meta or {})


def write_items(d: Path, items: Iterable[JudgeItem]) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    pubs, metas = [], []
    for it in items:
        p, m = item_to_json(it)
        pubs.append(p)
        metas.append(m)
    for name, rows in (("items.jsonl", pubs), ("items.private.jsonl", metas)):
        tmp = d / (name + ".tmp")
        tmp.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
        os.replace(tmp, d / name)
    os.chmod(d / "items.private.jsonl", 0o640)
    return {"n_items": len(pubs), "items_sha256": sha256_obj(pubs)}


def read_items(d: Path, with_meta: bool = False) -> list[JudgeItem]:
    pubs = [json.loads(x) for x in (d / "items.jsonl").read_text().splitlines() if x.strip()]
    metas = {}
    if with_meta and (d / "items.private.jsonl").exists():
        metas = {m["item_id"]: m for m in map(json.loads, (d / "items.private.jsonl").read_text().splitlines())}
    return [item_from_json(p, metas.get(p["item_id"])) for p in pubs]


# ------------------------------------------------------------------------------------------------ cost


def _offline_tokens(params: dict) -> int:
    return len(json.dumps(params)) // 4


def project_cost(items: list[JudgeItem], roles: list[str], cfg: dict,
                 count_fn: Callable[[dict], int] | None, sample_n: int = 24) -> dict[str, Any]:
    """Projected batch cost with the packet prefix written once per packet group (1 h cache) and read after."""
    groups: dict[str, list[JudgeItem]] = defaultdict(list)
    for it in items:
        groups[it.packet_key].append(it)
    sample = sorted(items, key=lambda x: sha256_obj({"cost": x.item_id}))[:sample_n]
    count = count_fn or _offline_tokens
    out: dict[str, Any] = {"n_items": len(items), "n_packet_groups": len(groups),
                           "token_source": "count_tokens" if count_fn else "estimated_offline_chars_div_4",
                           "roles": {}}
    total = 0.0
    for role in roles:
        model = cfg["judges"][role]["model"]
        price = cfg["cost"]["pricing_usd_per_mtok"][model]
        effort = cfg["judges"][role]["effort"]
        out_tok = float(cfg["cost"]["assumed_output_tokens"][effort])
        full, prefix = [], []
        for it in sample:
            p = build_params(it, role, cfg)
            full.append(count(p))
            empty = JudgeItem(it.item_id, it.kind, it.family, it.packet_key, it.packet,
                              Canonical("", "", 0), it.allowed_reference_ids, it.allowed_arms)
            prefix.append(count(build_params(empty, role, cfg)))
        mf = sum(full) / max(len(full), 1)
        mp = min(sum(prefix) / max(len(prefix), 1), mf)
        usd = 0.0
        for g in groups.values():
            n = len(g)
            usd += (mp * price["cache_write_1h"] + (n - 1) * mp * price["cache_read"]
                    + n * (mf - mp) * price["input"] + n * out_tok * price["output"]) / 1e6
        usd *= float(cfg["cost"]["batch_discount"])
        out["roles"][role] = {"model": model, "mean_input_tokens": round(mf, 1), "mean_prefix_tokens": round(mp, 1),
                              "assumed_output_tokens": out_tok, "projected_usd": round(usd, 2)}
        total += usd
    out["projected_usd_total"] = round(total, 2)
    out["max_usd"] = cfg["cost"]["max_usd"]
    out["within_budget"] = total <= float(cfg["cost"]["max_usd"])
    return out


def enforce_budget(items: list[JudgeItem], projected_usd: float, max_usd: float) -> tuple[list[JudgeItem], dict]:
    """Over budget: drop items whose private meta has draw > 0 first (the plan's order), then report."""
    if projected_usd <= max_usd:
        return items, {"dropped": 0, "rule": None}
    keep = [it for it in items if int(it.meta.get("draw", 0)) == 0 or it.meta.get("battery")]
    return keep, {"dropped": len(items) - len(keep), "rule": "drop draws > 0"}


# ------------------------------------------------------------------------------------------------ human forms


RUBRIC_ROWS = {
    "mechanism": ["input_grounding", "independent_support", "molecular_semantics", "context_uncertainty",
                  "support_status"],
    "interpretation": ["process_correctness", "unsupported_specificity", "membership_grounding",
                       "feature_direction_grounding", "independent_support"],
}


def export_forms(items: list[JudgeItem], out: Path, salt: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    key = {}
    for it in items:
        fid = "form-" + sha256_obj({"form": it.item_id, "s": salt})[:12]
        key[fid] = it.item_id
        rows = RUBRIC_ROWS[it.kind]
        units = range(max(it.answer.n_claims, 1)) if it.kind == "mechanism" else range(1)
        table = "| unit | " + " | ".join(rows) + " | notes |\n|" + "---|" * (len(rows) + 2) + "\n"
        table += "".join(f"| {u} |" + " |" * len(rows) + "  |\n" for u in units)
        (out / f"{fid}.md").write_text(
            f"# Blinded review form {fid}\n\nScores: 0, 1, 2 or unassessable (rubric: prompts/judge/"
            f"{'mechanism' if it.kind == 'mechanism' else 'interpretation'}_rubric.v1.md).\n\n## Reference packet\n\n"
            f"```\n{it.packet}\n```\n\n## Answer\n\n```\n{it.answer.as_block(fid)}\n```\n\n## Scores\n\n{table}")
    kp = out / "_key.private.json"
    kp.write_text(json.dumps(key, indent=1, sort_keys=True))
    os.chmod(kp, 0o600)
    return {"n_forms": len(key), "key": str(kp)}
