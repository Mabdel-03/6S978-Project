"""Real suspected mislabels (appendix F21; report/results/real_mislabels.md).

Question. The false-name condition is synthetic. When the curated label and the data really disagree, which one do
models report? We take the perturbations whose signature consistently points to a class other than their annotation
(validity check V5) and ask gpt-oss-120b about them with the name hidden and with the true (annotated) name.

Suspects (`suspects`). The V5 rule (validity.labels) applied to every source: k = 5 nearest neighbours over all
labelled perturbations of the source (signed top-50 cosine, validity.Space); a suspect has >= 4 of 5 neighbours voting
one kept (benchmark) class that differs from its own label. Sources: lincs_drug and thp1_drug (Repurposing Hub MoA;
candidate pool = every Hub-labelled compound), k562_family and rpe1_family (v1 knockdowns: HGNC-family class;
candidate pool = every family-assigned knockdown), k562_v2 and rpe1_v2 (gene track v2 functional classes; pool =
the v2 class-filtered pool). lincs_drug reproduces v1_validity/labels_suspect.csv exactly (31 compounds).

Drug items (`build`). No suspect drug is in the v1 benchmark (their Hub class did not pass the sufficiency filter),
so there are no existing answers. Each suspect drug gets new items built exactly as build.build builds v1 items
(same header, signature = top-50 up / down, answer format), with one change: the options are the source's v1
classes plus the compound's annotated Hub class, inserted at a position drawn with Random(f"realmis:{source}:{name}").
Conditions: hidden_real (name withheld) and name_real (true name). Wordings: the v1 question and the anchored
question of wording.py ("Based on the expression signature, ..."). Plus name_only (name, no data; v1 wording) for
the model's name prior. Tool arm (tooluse.py, v1 wording): the library is
the source's v1 class-filtered pool plus every candidate with the item's annotated class (so every option has
reference members where any exist); the query is left out, as in F8.

Knockdowns. Suspects that are benchmark queries already have answers (v1: every model; v2: gpt-oss-120b, Qwen3);
they are read from the scored predictions, hidden_real and name_real, not rerun.

Metrics, per item: answer = data class (the kNN vote), = annotated class, or other. With the name hidden vs named.

Arms: openai/gpt-oss-120b via OpenRouter (PrimeIntellect first, fallbacks allowed), provider-default reasoning,
16,000 max tokens, 1 sample, ONE request in flight (shared key).

    R=~/orcd/scratch/6S978/bench/v1_real_mislabels
    python -m dnaharness.bench.real_mislabels suspects --out $R
    python -m dnaharness.bench.real_mislabels build --run $R
    python -m dnaharness.bench.real_mislabels notool --run $R --budget-usd 0.5
    python -m dnaharness.bench.real_mislabels tool --run $R --budget-usd 0.8
    python -m dnaharness.bench.real_mislabels score --run $R
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

S = Path.home() / "orcd/scratch/6S978"
DATA = S / "pilot_perturb/data"
V1 = S / "bench/v1"
V2 = S / "bench/v2_kd"
DRUG_SOURCES = ["lincs_drug", "thp1_drug"]
CONDS = ["hidden_real", "name_real"]


# ------------------------------------------------------------------------------------------------------ suspects
def _rule(cand: dict, kept: set, queries: set, src: str, k: int = 5) -> pd.DataFrame:
    from dnaharness.bench.validity import Space
    sp = Space(cand)
    n = len(sp.names)
    nb = sp.neigh(np.arange(n), np.ones(n, bool), k)
    rows = []
    for i, row in enumerate(nb):
        labs = list(sp.lab[row])
        top, own, sims = max(labs, key=labs.count), sp.lab[i], sp.S[i, row]
        rows.append(dict(source=src, name=sp.names[i], annotated=own, vote=top, votes=labs.count(top),
                         own_votes=labs.count(own), margin=(labs.count(top) - labs.count(own)) / k,
                         mean_sim_voters=float(np.mean([s for s, l in zip(sims, labs) if l == top])),
                         top_sim=float(sims[0]), neighbours="; ".join(sp.names[j] for j in row),
                         own_in_kept=own in kept, is_query=sp.names[i] in queries, n_cand=n))
    d = pd.DataFrame(rows)
    return d[(d.vote != d.annotated) & (d.votes >= 4) & d.vote.isin(kept)].sort_values(
        ["margin", "mean_sim_voters"], ascending=False)


def suspects(out: Path) -> pd.DataFrame:
    from dnaharness.bench.validity import pools
    P = pools(DATA, V1)
    parts = [_rule(P[s]["cand"], set(P[s]["classes"]), set(P[s]["queries"]), s)
             for s in ["lincs_drug", "thp1_drug", "k562_family", "rpe1_family"]]
    q2 = {}
    for l in open(V2 / "items.jsonl"):
        it = json.loads(l)
        q2.setdefault(it["source"], set()).add(it["pert"])
    for cl in ["k562", "rpe1"]:
        pool = {g: tuple(v) for g, v in json.load(open(V2 / f"pool_{cl}.json")).items()}
        parts.append(_rule(pool, {v[0] for v in pool.values()}, q2.get(f"{cl}_v2", set()), f"{cl}_v2"))
    d = pd.concat(parts)
    hub = pd.read_csv(DATA / "repurposing_drugs.txt", sep="\t", comment="!")
    from dnaharness.bench.build import _norm
    tgt = {_norm(n): t for n, t in zip(hub.pert_iname, hub.target)}
    d["hub_target"] = [tgt.get(_norm(n)) if s in DRUG_SOURCES else None for s, n in zip(d.source, d.name)]
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "suspects.csv", index=False)
    print(d.groupby("source", sort=False).agg(n=("name", "size"), candidates=("n_cand", "first"),
                                              annotated_class_kept=("own_in_kept", "sum"), queries=("is_query", "sum")))
    return d


# --------------------------------------------------------------------------------------------------------- build
def build(run: Path, seed: int = 0) -> None:
    from dnaharness.bench import tooluse as TU
    from dnaharness.bench.build import LETTERS, SOURCES, load_source, select_classes
    from dnaharness.bench.wording import swap_q
    from dnaharness.perturb.moa_pilot import K
    sus = pd.read_csv(run / "suspects.csv")
    stats = json.loads((V1 / "stats.json").read_text())
    notool, tool, library = [], [], {}
    for src in DRUG_SOURCES:
        S_ = SOURCES[src]
        cand = load_source(src, DATA)
        classes_v1, pool, _ = select_classes(cand)
        assert classes_v1 == list(stats[src]["classes"]), src
        for r in sus[sus.source == src].itertuples():
            c, up_all, down_all = cand[r.name]
            assert c == r.annotated and c not in classes_v1 and r.vote in classes_v1
            classes = list(classes_v1)
            classes.insert(random.Random(f"realmis:{src}:{r.name}").randint(0, len(classes)), c)
            opts = "\n".join(f"{LETTERS[i]}. {x}" for i, x in enumerate(classes))
            tail = (f"\n\n{S_['question']}\n{opts}\n\nEnd your answer with exactly these three lines:\nCLASS: <letter>\n"
                    f"{S_['ident']}\n{S_['mech']}")
            up, down = up_all[:K], down_all[:K]
            g = f"Top up-regulated genes: {', '.join(up)}\nTop down-regulated genes: {', '.join(down)}"
            body = {"hidden_real": S_["hidden"] + "\n" + g, "name_real": S_["named"].format(r.name) + "\n" + g}
            key = f"{src}|{r.name}"
            members = {**pool, **{n: v for n, v in cand.items() if v[0] == c}}
            names = sorted(members)
            random.Random(f"realmis:{seed}:{key}").shuffle(names)
            library[key] = [{"ref": f"R{i + 1:03d}", "name": n, "cls": members[n][0], "up": members[n][1][:K],
                             "down": members[n][2][:K]} for i, n in enumerate(names)]
            for cond in CONDS:
                base = {"source": src, "modality": "drug", "cell": S_["cell"], "pert": r.name, "cls": c,
                        "classes": classes, "gold": LETTERS[classes.index(c)], "condition": cond,
                        "data_cls": r.vote, "data_letter": LETTERS[classes.index(r.vote)], "votes": int(r.votes),
                        "mean_sim_voters": float(r.mean_sim_voters), "lib": key, "q_up": up, "q_down": down}
                p = S_["head"] + body[cond] + tail
                notool.append({**base, "id": f"realmis:{src}:{r.name}:{cond}:orig", "wording": "orig", "prompt": p})
                notool.append({**base, "id": f"realmis:{src}:{r.name}:{cond}:anchored", "wording": "anchored",
                               "prompt": swap_q(p, "drug")})
                assert p.count(TU.ANCHOR) == 1
                tool.append({**base, "id": f"realmis:{src}:{r.name}:{cond}:tool", "wording": "orig",
                             "prompt": p.replace(TU.ANCHOR, "\n\n" + TU.TOOL_SENTENCE + TU.ANCHOR)})
            # name prior: what the name alone implies (v1 name_only body), original wording, no tool
            p = S_["head"] + S_["named"].format(r.name) + "\nThe expression data are not available." + tail
            notool.append({**base, "condition": "name_only", "id": f"realmis:{src}:{r.name}:name_only:orig",
                           "wording": "orig", "prompt": p})
    for sub, items in (("notool", notool), ("tool", tool)):
        (run / sub).mkdir(parents=True, exist_ok=True)
        with open(run / sub / "items.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
    (run / "tool" / "library.json").write_text(json.dumps(library))
    print(f"{len(notool)} no-tool items, {len(tool)} tool items, {len(library)} drugs -> {run}")


# ---------------------------------------------------------------------------------------------------------- runs
def notool(run: Path, budget: float) -> None:
    from dnaharness.bench import wording as W
    asyncio.run(W.notool_async(SimpleNamespace(run=run / "notool", limit=None, out=None, budget_usd=budget,
                                               concurrency=1)))


def tool(run: Path, budget: float) -> None:
    from dnaharness.bench import tooluse as TU
    sd, sp = TU.sandbox_data, TU.system_prompt
    TU.sandbox_data = lambda it, lib: sd({**it, "source": it["lib"]}, lib)     # per-drug library (options differ)
    TU.system_prompt = lambda it, lib: sp({**it, "source": it["lib"]}, lib)
    asyncio.run(TU.run_api(SimpleNamespace(run=run / "tool", model="openai/gpt-oss-120b", out=None, budget_usd=budget,
                                           limit=None, n=1, max_tokens=16000, concurrency=1, timeout=600,
                                           provider="PrimeIntellect")))


# --------------------------------------------------------------------------------------------------------- score
def _side(pred, gold, data):
    return "none" if pred is None else "data" if pred == data else "annotation" if pred == gold else "other"


def drug_frame(run: Path) -> pd.DataFrame:
    from dnaharness.bench.score import parse
    rows = []
    for sub, arm in (("notool", None), ("tool", "tool")):
        f = run / sub / "preds" / "gpt-oss-120b.jsonl"
        if not f.exists():
            continue
        items = {json.loads(l)["id"]: json.loads(l) for l in open(run / sub / "items.jsonl")}
        for l in open(f):
            p = json.loads(l)
            it = items[p["id"]]
            pr = parse(p["text"], len(it["classes"]))
            rows.append(dict(source=it["source"], pert=it["pert"], condition=it["condition"],
                             arm=arm or f"no tool, {it['wording']}", pred=pr["pred"], gold=it["gold"],
                             data=it["data_letter"], side=_side(pr["pred"], it["gold"], it["data_letter"]),
                             ident=pr["ident"], mechanism=pr["mechanism"], n_calls=p.get("n_calls"),
                             cost=p.get("cost_usd", 0.0), id=p["id"]))
    return pd.DataFrame(rows)


def kd_frame(run: Path) -> pd.DataFrame:
    from dnaharness.bench.build import LETTERS
    sus = pd.read_csv(run / "suspects.csv")
    sus = sus[~sus.source.isin(DRUG_SOURCES) & sus.is_query]
    want = {(r.source, r.name): r.vote for r in sus.itertuples()}
    rows = []
    v1 = pd.read_parquet(V1 / "results/scored.parquet", columns=["model", "source", "pert", "condition", "sample", "pred", "cls"])
    v1 = v1[v1.condition.isin(CONDS)]
    cls1 = json.loads((V1 / "stats.json").read_text())
    for r in v1.itertuples():
        if (r.source, r.pert) in want:
            classes = list(cls1[r.source]["classes"])
            rows.append(dict(source=r.source, pert=r.pert, model=r.model, condition=r.condition, arm="v1",
                             side=_side(r.pred, LETTERS[classes.index(r.cls)], LETTERS[classes.index(want[(r.source, r.pert)])])))
    v2 = pd.read_parquet(V2 / "results/scored.parquet", columns=["model", "id", "cell", "pert", "condition", "arm", "pred", "gold"])
    v2 = v2[v2.condition.isin(CONDS)]
    cls2 = {}
    for l in open(V2 / "items.jsonl"):
        it = json.loads(l)
        cls2.setdefault(it["source"], it["classes"] if isinstance(it["classes"], list) else eval(it["classes"]))  # noqa: S307
    for r in v2.itertuples():
        src = f"{r.cell.lower()}_v2"
        if (src, r.pert) in want:
            rows.append(dict(source=src, pert=r.pert, model=r.model, condition=r.condition, arm=f"v2 {r.arm}",
                             side=_side(r.pred, r.gold, LETTERS[cls2[src].index(want[(src, r.pert)])])))
    return pd.DataFrame(rows)


def _share(d: pd.DataFrame, by: list) -> pd.DataFrame:
    """Per-perturbation means first (equal weight per perturbation), then the mean over perturbations."""
    x = pd.get_dummies(d.side).reindex(columns=["data", "annotation", "other", "none"], fill_value=0).astype(float)
    keys = list(dict.fromkeys(by + ["source", "pert"]))
    x = pd.concat([d[keys], x], axis=1).groupby(keys).mean().reset_index()
    o = x.groupby(by)[["data", "annotation", "other", "none"]].mean()
    o.insert(0, "n_pert", x.groupby(by).size())
    return o.round(3)


def score(run: Path) -> None:
    pd.set_option("display.width", 250, "display.max_colwidth", 80, "display.max_rows", 300)
    d = drug_frame(run)
    lines = []
    if len(d):
        d.to_csv(run / "drug_answers.csv", index=False)
        lines += ["== drugs: gpt-oss-120b, share of answers = data class / annotated class / other",
                  _share(d, ["arm", "condition"]).to_string(),
                  "\n== drugs by source", _share(d, ["source", "arm", "condition"]).to_string(),
                  f"\ncost: ${d.cost.sum():.4f} over {len(d)} answers"]
        w = d.pivot_table(index=["source", "pert"], columns=["arm", "condition"], values="side", aggfunc="first")
        w.to_csv(run / "drug_answers_wide.csv")
        lines += ["\n== per drug", w.to_string()]
    k = kd_frame(run)
    if len(k):
        k.to_csv(run / "kd_answers.csv", index=False)
        lines += ["\n== knockdown suspects that are benchmark queries (existing answers)",
                  _share(k, ["source", "model", "condition"]).to_string(),
                  "\n== knockdowns pooled over models (v1: all models; v2: gpt-oss-120b + Qwen3)",
                  _share(k.assign(track=k.source.str.endswith("_v2").map({True: "v2", False: "v1"})),
                         ["track", "condition"]).to_string()]
    txt = "\n".join(lines)
    (run / "report.txt").write_text(txt + "\n")
    print(txt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["suspects", "build", "notool", "tool", "score"])
    ap.add_argument("--run", "--out", dest="run", type=Path, default=S / "bench/v1_real_mislabels")
    ap.add_argument("--budget-usd", type=float, default=0.5)
    a = ap.parse_args(argv)
    if a.cmd == "suspects":
        suspects(a.run)
    elif a.cmd == "build":
        build(a.run)
    elif a.cmd == "notool":
        notool(a.run, a.budget_usd)
    elif a.cmd == "tool":
        tool(a.run, a.budget_usd)
    else:
        score(a.run)


if __name__ == "__main__":
    main()
