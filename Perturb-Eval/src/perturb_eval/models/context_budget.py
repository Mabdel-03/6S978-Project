"""T-M04 native context budgets (DR-045): measured prompt tokens of public episodes under each text system's served
tokenizer and chat template, against its budget = max_model_len - declared max_new_tokens (- a declared extra block,
e.g. the composite tool block).

    python -m perturb_eval.models.context_budget preflight --root $PE --system qwen3_8b_think [--system ...] \
        --family P05 [--family ...] [--ids FILE ...] [--extra composite=1310] --out receipt.json
    python -m perturb_eval.models.context_budget programs --root $PE --system ... --out p05_bound.json

``preflight``: every selected episode's exact prompt length; episodes over budget are listed (they are coverage gaps,
spec §9.7, never model failures). Exit 1 when any episode overflows. ``programs``: the P05 per-program cost and the
worst-case prompt for a shard of k programs (overhead + the k most expensive programs of a context), the rule that
sizes P05 shards. CPU only; HF_HUB_OFFLINE; snapshots by locked revision. Needs transformers (env pe-vllm).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

KS = (4, 5, 6, 7, 8, 10, 12, 16, 24, 32)


class PromptCounter:
    """Prompt-token counter for one chat system (served template, system-role handling, template kwargs)."""

    def __init__(self, system: str):
        from transformers import AutoTokenizer

        from .manifest import serve_spec, serving

        self.system = system
        self.cfg = serving()["chat_systems"][system]
        self.tok = AutoTokenizer.from_pretrained(serve_spec(system)["path"], local_files_only=True)
        self.budget = int(self.cfg["max_model_len"]) - int(self.cfg["max_new_tokens"])

    def __call__(self, msgs: list[dict[str, str]]) -> int:
        if self.cfg.get("system_role") == "merge_into_first_user":
            msgs = [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}] + msgs[2:]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                           **(self.cfg.get("chat_template_kwargs") or {}))
        return len(ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "input_ids") else ids)


class WorstToolBlock:
    """Upper bound of a composite tool block (models/composite.py, same layout): per queried condition, the top-k
    increases and decreases filled with the 2k LONGEST "SYMBOL (HGNC:id)" strings of the HGNC set, values at full
    width, queried genes and every queried program line at maximal width."""

    def __init__(self, root: Path, top_k: int, top_k_profile: int):
        from ..data.hgnc import HGNC

        h = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
        names = sorted((f"{r['symbol']} ({hid})" for hid, r in h.by_id.items() if r.get("symbol")),
                       key=lambda x: (-len(x), x))
        self.names = names[: 2 * max(top_k, top_k_profile)]
        self.top_k, self.top_k_profile = top_k, top_k_profile

    def __call__(self, ep) -> str:
        from .composite import TOOL_HEADER, _conditions, query_conditions
        from .prompting import _inter_text, _symbols

        sym = _symbols(ep)
        conds = _conditions(ep)
        prof = any(q.prediction_kind.value in ("numeric_delta", "signed_rank") for q in ep.queries)
        k = self.top_k_profile if prof else self.top_k
        genes = list(dict.fromkeys(q.readout.id for q in ep.queries if q.readout.kind == "gene"))
        progs = list(dict.fromkeys(q.readout.id for q in ep.queries if q.readout.kind == "program"))
        lines = [TOOL_HEADER]
        for cid in query_conditions(ep) or ["-"]:
            inters, _ = conds.get(cid, ([], None))
            head = f"- {cid} ({'; '.join(_inter_text(i, sym) for i in inters) or cid}): "
            parts = ["largest predicted increases: " + ", ".join(f"{n} -0.000" for n in self.names[:k]),
                     "largest predicted decreases: " + ", ".join(f"{n} -0.000" for n in self.names[k:2 * k])]
            if genes:
                parts.append("queried genes: " + "; ".join(f"{sym.get(g) or g} outside CellGemma's gene set"
                                                           for g in genes))
            if progs:
                parts.append("program activity computed from the prediction (mean over covered members of predicted "
                             "change / control s.d.): " + "; ".join(f"{n} -0.0000 (999 of 999 members)"
                                                                   for n in progs))
            lines.append(head + "; ".join(parts) + ".")
        return "\n".join(lines)


def _episodes(root: Path, task_set: str, family: str, ids: set[str] | None) -> Iterable[dict[str, Any]]:
    with open(root / "derived" / "tasks" / task_set / family / "public" / "episodes.jsonl") as f:
        for line in f:
            e = json.loads(line)
            if ids is None or e["episode_id"] in ids:
                yield e


def preflight(root: Path, systems: list[str], families: list[str], ids: set[str] | None, task_set: str = "v0.1.0",
              extra: dict[str, int] | None = None) -> dict[str, Any]:
    from ..schemas.episode import Episode
    from .prompting import PublicAssets, render

    from .manifest import serving

    assets = PublicAssets(root / "derived" / "public_assets" / task_set.split("-")[0])
    out: dict[str, Any] = {"version": "pe-context-budget-1", "task_set": task_set, "systems": {}}
    comp = serving().get("composite_systems") or {}
    counters, tools = {}, {}
    for s in systems:  # a composite system is its chat system's prompt plus the worst-case tool block
        counters[s] = PromptCounter(comp[s]["chat"] if s in comp else s)
        if s in comp:
            tools[s] = WorstToolBlock(root, int(comp[s]["top_k"]), int(comp[s]["top_k_profile"]))
    for fam in families:
        eps = [Episode.model_validate(e) for e in _episodes(root, task_set, fam, ids)]
        for s, cnt in counters.items():
            budget = cnt.budget - int((extra or {}).get(s, 0))
            n = {ep.episode_id: cnt(render(ep, assets, tool_blocks=[tools[s](ep)] if s in tools else None))
                 for ep in eps}
            over = sorted(eid for eid, t in n.items() if t > budget)
            v = sorted(n.values())
            out["systems"].setdefault(s, {"budget": budget, "composite_worst_tool_block": s in tools,
                                          "families": {}})["families"][fam] = {
                "n": len(v), "min": v[0] if v else None, "median": statistics.median(v) if v else None,
                "max": v[-1] if v else None, "n_over": len(over), "over": over[:200]}
    out["n_over"] = sum(f["n_over"] for e in out["systems"].values() for f in e["families"].values())
    return out


def _single_program(e: dict[str, Any], qi: int) -> dict[str, Any]:
    e1 = copy.deepcopy(e)
    q = e1["queries"][qi]
    q["query_id"] = "q01"
    e1["queries"] = [q]
    k = f"prog{qi + 1:02d}"
    e1["evidence"] = [x for x in e1["evidence"] if x["kind"] != "pathway_membership" or x["evidence_id"] == k]
    for x in e1["evidence"]:
        if x["evidence_id"] == k:
            x["evidence_id"] = "prog01"
    return e1


def program_bound(root: Path, systems: list[str], task_set: str = "v0.1.0") -> dict[str, Any]:
    """P05: per context (one parent suffices: programs and control rows are per context), each program's cost =
    single-program prompt - overhead, overhead = max over shards of (sum singles - full) / (n - 1); worst case for k
    programs = overhead + the k largest costs."""
    from ..schemas.episode import Episode
    from .prompting import PublicAssets, render

    assets = PublicAssets(root / "derived" / "public_assets" / task_set.split("-")[0])
    metas = {}
    with open(root / "derived" / "tasks" / task_set / "P05" / "index" / "meta.jsonl") as f:
        for line in f:
            m = json.loads(line)
            metas[m["episode_id"]] = m
    first: dict[str, tuple[str, list[dict]]] = {}
    by_parent: dict[str, list[dict]] = defaultdict(list)
    for e in _episodes(root, task_set, "P05", None):
        by_parent[e["parent_episode_id"]].append(e)
        ctx = metas[e["episode_id"]]["context_key"]
        if ctx not in first or e["parent_episode_id"] < first[ctx][0]:
            first[ctx] = (e["parent_episode_id"], [])
    counters = {s: PromptCounter(s) for s in systems}
    out: dict[str, Any] = {"version": "pe-p05-program-bound-1", "task_set": task_set, "ks": list(KS), "systems": {}}
    for ctx, (pid, _) in sorted(first.items()):
        shards = by_parent[pid]
        for s, cnt in counters.items():
            costs, overs = {}, []
            for e in shards:
                ep = Episode.model_validate(e)
                full = cnt(render(ep, assets))
                singles = [cnt(render(Episode.model_validate(_single_program(e, i)), assets))
                           for i in range(len(e["queries"]))]
                if len(singles) > 1:
                    overs.append((sum(singles) - full) / (len(singles) - 1))
                for i, t in enumerate(singles):
                    costs[e["queries"][i]["readout"]["id"]] = t
            o = max(overs) if overs else 0.0
            c = sorted((t - o for t in costs.values()), reverse=True)
            out["systems"].setdefault(s, {"budget": cnt.budget, "contexts": {}})["contexts"][ctx] = {
                "parent": pid, "n_programs": len(costs), "overhead": round(o), "max_cost": round(c[0]),
                "median_cost": round(c[len(c) // 2]), "worst_by_k": {k: round(o + sum(c[:k])) for k in KS}}
    for s, e in out["systems"].items():
        e["worst_by_k"] = {k: max(c["worst_by_k"][k] for c in e["contexts"].values()) for k in KS}
    return out


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    ap = argparse.ArgumentParser(prog="perturb_eval.models.context_budget")
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "programs"):
        p = sp.add_parser(name)
        p.add_argument("--root", required=True)
        p.add_argument("--system", action="append", required=True)
        p.add_argument("--task-set", default="v0.1.0")
        p.add_argument("--out", required=True)
        if name == "preflight":
            p.add_argument("--family", action="append", required=True)
            p.add_argument("--ids", action="append", default=[])
            p.add_argument("--extra", action="append", default=[], help="SYSTEM=TOKENS reserved for an extra block")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.cmd == "preflight":
        ids = set().union(*(set(Path(p).read_text().split()) for p in a.ids)) if a.ids else None
        extra = {k: int(v) for k, v in (x.split("=", 1) for x in a.extra)}
        rep = preflight(root, a.system, a.family, ids, a.task_set, extra)
    else:
        rep = program_bound(root, a.system, a.task_set)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    if a.cmd == "preflight":
        for s, e in rep["systems"].items():
            print(s, e["budget"], {f: (v["max"], v["n_over"]) for f, v in e["families"].items()})
        return 1 if rep["n_over"] else 0
    for s, e in rep["systems"].items():
        print(s, e["budget"], e["worst_by_k"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
