"""The final eval (docs/FINAL_EVAL.md): one matrix of systems x benchmarks on the fixed sample, with the arms that
say WHY a system fails, not just that it does.

    python -m dnaharness.bm.final_eval [--out results/bm/final_eval]

Benchmarks are the OOD suite's splits (300 sampled `wt` items each, the same items for every system), grouped by
what they test:

  read         one fact from one biological input on held-out units          B atoms, M singles, R atoms
  compose-id   facts combined the way training combines them, new units       B flat-id, M k2
  compose-ood  a combination no training split contains                       B relational, R pairs-ood
  diagnostic   NO-GO at gate v7 overall, kept for one clean sub-axis each:    B flat-ood (xor), B nested (depth 2),
                                                                              M deep (k = 3..8), R pairs-id, R triads

Systems:

  native        a biological reasoning model, one call (bm.models.*_ood; from bm.ood_compare.MODELS)
  decompose     a recursive harness with that native model as the child: the criterion's exact tree, one child call
                per leaf (the `rulecomp-` / `regcomp-leafatoms` answers), combined in code. Unmapped leaf -> the item
                scores 0.5. Families B and R only (M's parts are not single-answer facts for these models)
  facts_true    a text root given the TRUE leaf facts (bm.facts_arms): the LLM's reasoning ceiling, perception removed
  facts_probe   a text root given the encoder probe's predicted facts: reasoning over the input's readable signal
  facts_probe_mismatch   the same with another unit's predictions: must be chance
  references    oracle (true rule over true facts; the additive rule on M), probe ceiling (true rule over the probe's
                thresholded facts, on the same 300 items), flat interpolator (gate metrics, full split)

Every accuracy scores an unmapped answer 0.5, so chance is 0.5 everywhere. 95% CIs: item bootstrap.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from dnaharness.bm import ood_compare as OC
from dnaharness.bm.models import ood_prompt as O
from dnaharness.config import REPO_ROOT

OUT = REPO_ROOT / "results" / "bm" / "final_eval"
FACTS = O.ROOT / "bm" / "final_eval" / "facts"

BENCH = [  # (dataset, group, input, short label)
    ("rulecomp-atoms", "read", "protein", "B atoms"),
    ("mutcomp-singles", "read", "protein", "M singles"),
    ("regcomp-atoms", "read", "dna", "R atoms"),
    ("rulecomp-flat-id", "compose-id", "protein", "B flat-id"),
    ("mutcomp-k2", "compose-id", "protein", "M k2"),
    ("rulecomp-relational", "compose-ood", "protein", "B relational"),
    ("regcomp-pairs-ood", "compose-ood", "dna", "R pairs-ood"),
    ("rulecomp-flat-ood", "diagnostic", "protein", "B flat-ood"),
    ("rulecomp-nested", "diagnostic", "protein", "B nested"),
    ("mutcomp-deep", "diagnostic", "protein", "M deep"),
    ("regcomp-pairs-id", "diagnostic", "dna", "R pairs-id"),
    ("regcomp-triads", "diagnostic", "dna", "R triads"),
]
LABEL = {d: l for d, _g, _i, l in BENCH}
ROOTS = [("qwen3-32b", "Qwen3-32B"), ("qwen3-32b-fp8", "Qwen3-32B (FP8 weights)"), ("qwen3-4b", "Qwen3-4B"), ("qwen3-1.7b", "Qwen3-1.7B")]
ARMS = [("factstrue", "true facts"), ("factsprobe", "probe facts"), ("factsprobemismatch", "mismatched probe facts")]
KIND_ORDER = ["text", "seqtext", "native", "harness", "harness-strict", "factstrue", "factsprobe",
              "factsprobemismatch", "native-factstrue", "native-factsprobe", "native-factsprobemismatch", "reference"]
BACKBONE = {"bioreason-pro-sft": "qwen3-4b", "bioreason-pro-rl": "qwen3-4b", "qwen3-4b-text-think": "qwen3-4b",
            "bioposttrain-1.7b-base": "qwen3-1.7b", "bioposttrain-1.7b-cpt": "qwen3-1.7b",
            "bioposttrain-1.7b-sft-evo2blocked": "qwen3-1.7b", "bioposttrain-1.7b-rl-evo2blocked": "qwen3-1.7b",
            "bioposttrain-1.7b-sft-evo2official": "qwen3-1.7b", "bioposttrain-1.7b-rl-evo2official": "qwen3-1.7b"}


def sample_index(ds: str) -> pd.DataFrame:
    """OC.sample_index with every index column kept (references need M's cand_ids / cand_codes)."""
    names = {n for c in O.sample_conditions(ds) for n in O.sample_names(ds, c)}
    rows = []
    with open(O.ROOT / "datasets" / f"bm-{ds}" / "_meta" / "index.jsonl") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r["task_name"] in names:
                    rows.append(r)
    return pd.DataFrame(rows)


def _cell(s: np.ndarray, mapped: Optional[np.ndarray] = None) -> dict:
    if len(s) == 0:
        return {"n": 0, "acc": np.nan, "lo": np.nan, "hi": np.nan, "mapped": np.nan}
    lo, hi = OC.boot(s)
    return {"n": len(s), "acc": float(np.mean(s)), "lo": lo, "hi": hi,
            "mapped": float(np.mean(mapped)) if mapped is not None else np.nan}


# ---- references on the sample, from the exported facts ---------------------------------------------------------

def _facts() -> Dict[str, dict]:
    return {f: json.load(open(FACTS / f"{f}.json")) for f in ("rulecomp", "regcomp", "mutcomp")
            if (FACTS / f"{f}.json").exists()}


def _unit_facts(fam: str, row: dict, facts: dict, src: str) -> Optional[dict]:
    """{prop: bool} for the rule's props, from 'true' or thresholded 'probe' facts."""
    from dnaharness.bm.families.rulecomp import rules as RL
    rule = RL.parse_rule(row["rule_id"])
    if fam == "rulecomp":
        units = {"A": row["protein_a"], "B": row.get("protein_b")}
    else:
        units = {"ABC"[i]: k for i, k in enumerate(row["elements"])}
    out = {}
    for p in rule.props:
        ent, prop = p.split(".", 1) if "." in p else ("A", p)
        v = facts["units"].get(units[ent], {}).get(src, {}).get(prop)
        if v is None:
            return None
        out[p] = (v >= 0.5) if src == "probe" else bool(v)
    return out


def _rule_ok(fam: str, row: dict, vals: dict) -> bool:
    from dnaharness.bm.families.rulecomp import rules as RL
    rule = RL.parse_rule(row["rule_id"])
    if isinstance(rule, RL.Atom):
        v = vals[rule.props[0]]
        return bool(v) == (row["gold"]["answer"] == "accept")
    return bool(rule.evaluate(vals)) == (row["gold"]["answer"] == "accept")


def references(ds: str, rows: List[dict], facts: Dict[str, dict]) -> Dict[str, np.ndarray]:
    fam = ds.split("-", 1)[0]
    if fam not in facts:
        return {}
    F = facts[fam]
    out = {"oracle": [], "probe ceiling": []}
    for r in rows:
        if fam == "mutcomp":
            def total(cid, src):
                vs = [F["units"].get(f"{r['DMS_id']}|{m}", {}).get(src) for m in cid.split(":")]
                return None if any(v is None for v in vs) else sum(vs)
            gold = r["gold"]["answer"]
            for name, src in (("oracle", "true"), ("probe ceiling", "probe")):
                t = [total(c, src) for c in r["cand_ids"]]
                if any(v is None for v in t):
                    out[name].append(0.5)
                else:
                    out[name].append(float(r["cand_codes"][int(np.argmax(t))] == gold))
        else:
            for name, src in (("oracle", "true"), ("probe ceiling", "probe")):
                v = _unit_facts(fam, r, F, src)
                out[name].append(0.5 if v is None else float(_rule_ok(fam, r, v)))
    return {k: np.array(v) for k, v in out.items()}


# ---- the decomposing harness over a native model's leaf answers ------------------------------------------------

def decomposed(fam: str, tag: str, rows: List[dict], leaf: Optional[pd.DataFrame],
               lenient: bool = True) -> Optional[np.ndarray]:
    """Score of the decomposing harness on every sampled item: the true rule over the child's leaf verdicts; an
    item with any unreadable leaf scores 0.5. `lenient` reads a prose verdict ("should be accepted") the way a root
    reading the child's reply would (OC.lenient_binary); strict uses only bm_scoring-mapped answers."""
    from dnaharness.bm.families.rulecomp import rules as RL
    from dnaharness.bm.ood_sample import leaf_keys
    if leaf is None:
        return None
    lv = {}
    for k, p, m, a in zip(leaf.leaf_key, leaf.predicted, leaf.mapped, leaf.answer):
        v = p if m else (OC.lenient_binary(a) if lenient else None)
        lv[k] = None if v is None else (v == "accept")
    s = []
    for r in rows:
        rule = RL.parse_rule(r["rule_id"])
        vals = {t.prop: lv.get(k) for t, k in zip(rule.leaves, leaf_keys(fam, r))}
        s.append(0.5 if any(v is None for v in vals.values())
                 else float(bool(rule.evaluate(vals)) == (r["gold"]["answer"] == "accept")))
    return np.array(s)


# ---- the matrix ------------------------------------------------------------------------------------------------

def run(out: Path) -> Dict[str, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    facts = _facts()
    gate = json.load(open(REPO_ROOT / "results" / "bm" / "ood_suite" / "metrics.json"))
    cells, deltas, bygroup = [], [], []
    leaf_idx = {fam: OC.sample_index(f"{fam}-leafatoms") for fam in ("rulecomp", "regcomp")}
    leaf_cache: Dict[tuple, Optional[pd.DataFrame]] = {}
    for ds, group, inp, label in BENCH:
        fam = ds.split("-", 1)[0]
        idx = sample_index(ds)
        wt_rows = idx[idx.condition == "wt"].to_dict("records")
        n_exp = len(O.sample_names(ds, "wt"))

        def add(system, kind, s, mapped=None, frame=None, **kw):
            extra = {}
            if frame is not None and "predicted" in frame.columns:
                fw = frame[(frame.role == "wt") & frame.mapped]
                if len(fw) and fw.gold.iloc[0]["scorer"] == "binary":
                    extra["says_accept"] = float((fw.predicted == "accept").mean())
                    extra["gold_accept"] = float(fw.gold.map(lambda g: g["answer"] == "accept").mean())
            if frame is not None and "s_lenient" in frame.columns:
                fw = frame[frame.role == "wt"]
                extra.update(acc_lenient=float(fw.s_lenient.mean()), mapped_lenient=float(fw.mapped_lenient.mean()))
            cells.append({"system": system, "kind": kind, "split": ds, "group": group, "input": inp,
                          "n_expected": n_exp, **_cell(np.asarray(s, float), mapped), **extra, **kw})
            if frame is None and len(s) == len(wt_rows):
                frame = pd.DataFrame(wt_rows).assign(role="wt", s=np.asarray(s, float), mapped=True)
            if frame is not None:
                for g in OC.breakdown(frame, ds):
                    bygroup.append({"system": system, "kind": kind, "split": ds, **g})
        # native models (and their text / sequence-as-text controls)
        for tag, name, minp, mkind in OC.MODELS:
            if minp != inp:
                continue
            df = OC.scored(ds, tag, idx)
            if df is None:
                continue
            wt = df[df.role == "wt"]
            add(name, mkind, wt.s.values, wt.mapped.values, frame=df, tag=tag)
            per = {role: g.set_index("item_id").s for role, g in df.groupby("role")}
            for other in ("shuf", "nobio"):
                if "wt" in per and other in per:
                    deltas.append({"system": name, "tag": tag, "split": ds, "vs": other,
                                   **OC.paired(per["wt"], per[other])})
        # the decomposing harness, for every model with leaf answers (whether or not it ran this composite split)
        if fam in leaf_idx and not ds.endswith("atoms"):
            for tag, name, minp, mkind in OC.MODELS:
                if minp != inp:
                    continue
                key = (fam, tag)
                if key not in leaf_cache:
                    leaf_cache[key] = OC.scored(f"{fam}-leafatoms", tag, leaf_idx[fam])
                for lenient, suffix, kind in ((True, "", "harness"), (False, ", strict leaf parsing", "harness-strict")):
                    dec = decomposed(fam, tag, wt_rows, leaf_cache[key], lenient)
                    if dec is not None:
                        add(f"decompose(child = {name}){suffix}", kind, dec, tag=tag)
        # text roots given facts
        for root, rname in ROOTS:
            for arm, aname in ARMS:
                tag = f"{root}-{arm}-think"
                df = OC.scored(ds, tag, idx)
                if df is None:
                    continue
                add(f"{rname} + {aname}", arm, df.s.values, df.mapped.values, frame=df.assign(role="wt"), tag=tag)
        # native models given the facts as text as well (their encoder still reads the sequences)
        for tag0, name, minp, mkind in OC.MODELS:
            if minp != inp or mkind != "native":
                continue
            for arm, aname in ARMS:
                df = OC.scored(ds, f"{tag0}-{arm}", idx)
                if df is not None:
                    add(f"{name} + {aname}", f"native-{arm}", df.s.values, df.mapped.values,
                        frame=df.assign(role="wt"), tag=f"{tag0}-{arm}")
        # references
        for name, s in references(ds, wt_rows, facts).items():
            add(name, "reference", s)
        g = gate.get(ds, {})
        if g.get("flat_mlp") is not None:
            cells.append({"system": "flat interpolator (gate, full split)", "kind": "reference", "split": ds,
                          "group": group, "input": inp, "n": g.get("n"), "acc": g["flat_mlp"], "lo": np.nan,
                          "hi": np.nan, "mapped": np.nan, "n_expected": n_exp})
        if g.get("ceiling") is not None:
            cells.append({"system": "probe ceiling (gate, full split)", "kind": "reference", "split": ds,
                          "group": group, "input": inp, "n": g.get("n"), "acc": g["ceiling"], "lo": np.nan,
                          "hi": np.nan, "mapped": np.nan, "n_expected": n_exp})
        print(f"[final_eval] {ds}: {sum(c['split'] == ds for c in cells)} systems", flush=True)
    T = {"cells": pd.DataFrame(cells), "deltas": pd.DataFrame(deltas), "by_group": pd.DataFrame(bygroup)}
    for k, v in T.items():
        v.to_csv(out / f"{k}.csv", index=False)
    (out / "summary.md").write_text(render(T))
    print((out / "summary.md").read_text())
    return T


def _fmt(c: Optional[pd.Series]) -> str:
    if c is None or pd.isna(c.acc):
        return "–"
    s = f"{c.acc:.3f}"
    if not pd.isna(c.lo) and c.lo > 0.5:
        s = f"**{s}**"
    if not pd.isna(c.get("mapped", np.nan)) and c.mapped < 0.9:
        s += f" ({c.mapped:.2f})"
    return s


DIAG_MODELS = [("bioreason-pro-rl", "qwen3-4b"), ("bioreason-pro-sft", "qwen3-4b"), ("bioreason-pro-2-9b-rl", None),
               ("evolla-10b-base", None), ("bioposttrain-1.7b-sft-evo2official", "qwen3-1.7b"),
               ("bioposttrain-1.7b-rl-evo2official", "qwen3-1.7b")]
DIAG_BENCH = ["rulecomp-atoms", "rulecomp-flat-id", "rulecomp-relational", "rulecomp-nested", "mutcomp-k2",
              "regcomp-atoms", "regcomp-pairs-ood"]


BIAS_BENCH = ["rulecomp-atoms", "rulecomp-flat-id", "rulecomp-relational", "rulecomp-nested", "regcomp-atoms",
              "regcomp-pairs-ood", "regcomp-triads"]


def bias(C: pd.DataFrame) -> List[str]:
    """Share of mapped answers that are `accept`, against the gold rate. A system that reasons stays near gold; a
    system that defaults to yes as the criterion gets more complex shows it here, and that is a text-pathway
    failure independent of whether it can read the biological input."""
    if "says_accept" not in C.columns:
        return []
    rows = C[C.says_accept.notna() & C.kind.isin(["native", "native-factstrue", "native-factsprobe",
                                                   "native-factsprobemismatch", "factstrue", "factsprobe",
                                                   "factsprobemismatch"])]
    if not len(rows):
        return []
    L = ["## Verdict bias: share of mapped answers that are `accept` (gold share in brackets)", "",
         "A reasoner tracks the gold rate (about 0.5 everywhere by construction). A model that answers `accept` more "
         "often as the criterion gains terms is not evaluating the criterion, whatever its chain of thought says. "
         "Binary benchmarks only (families B and R).", "",
         "| system | " + " | ".join(LABEL[b] for b in BIAS_BENCH) + " |", "|---|" + "---|" * len(BIAS_BENCH)]
    for sysname in dict.fromkeys(rows.system):
        r = rows[rows.system == sysname]
        vals = []
        for b in BIAS_BENCH:
            x = r[r.split == b]
            vals.append("–" if not len(x) else f"{x.says_accept.iloc[0]:.2f} ({x.gold_accept.iloc[0]:.2f})")
        if any(v != "–" for v in vals):
            L.append(f"| {sysname} | " + " | ".join(vals) + " |")
    return L + [""]


def diagnosis(C: pd.DataFrame) -> List[str]:
    """Per native model: where the end-to-end score is lost. Each cell: accuracy (strict)."""
    name = {t: n for t, n, *_ in OC.MODELS}
    root = dict(ROOTS)

    def get(system, ds):
        x = C[(C.system == system) & (C.split == ds)]
        return x.acc.iloc[0] if len(x) else np.nan

    L = ["## Diagnosis: where each native model loses", "",
         "Per benchmark: the model end to end; the decomposing harness with it as child; the model handed the true / "
         "probe facts as text (its encoder still reads the sequence); its own LLM backbone handed the same facts; the "
         "probe ceiling. Backbone gaps (backbone + facts − model + facts) are what bio post-training cost the LLM's "
         "reasoning; probe-facts arms against the end-to-end score are the headroom from using the input.", ""]
    cols = ["direct", "decompose", "+ true facts", "+ probe facts", "backbone + true", "backbone + probe",
            "probe ceiling"]
    for tag, bb in DIAG_MODELS:
        if tag not in name:
            continue
        n = name[tag]
        rows = []
        for ds in DIAG_BENCH:
            v = [get(n, ds), get(f"decompose(child = {n})", ds), get(f"{n} + true facts", ds),
                 get(f"{n} + probe facts", ds),
                 get(f"{root[bb]} + true facts", ds) if bb else np.nan,
                 get(f"{root[bb]} + probe facts", ds) if bb else np.nan, get("probe ceiling", ds)]
            if not np.isnan(v[0]) or not np.isnan(v[1]) or not np.isnan(v[2]):
                rows.append(f"| {LABEL[ds]} | " + " | ".join("–" if np.isnan(x) else f"{x:.3f}" for x in v) + " |")
        if rows:
            L += [f"**{n}**" + (f" (backbone {root[bb]})" if bb else " (backbone not run as a root)"), "",
                  "| benchmark | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)] + rows + [""]
    return L


def render(T: Dict[str, pd.DataFrame]) -> str:
    C, D = T["cells"], T["deltas"]
    order = [d for d, *_ in BENCH]
    L = ["# Final eval: systems x benchmarks", "",
         "Generated by `python -m dnaharness.bm.final_eval` (spec: `docs/FINAL_EVAL.md`). 300 sampled `wt` items per "
         "benchmark, the same items for every system. Accuracy with an unmapped answer scored 0.5 (chance = 0.5). "
         "**Bold**: 95% bootstrap CI excludes 0.5. A mapped rate below 0.90 is shown in brackets. Gate references "
         "marked *full split* are on the split's full eval set, not the sample.", ""]
    for inp, title in (("protein", "Protein benchmarks"), ("dna", "DNA benchmarks")):
        cols = [d for d in order if dict((b[0], b[2]) for b in BENCH)[d] == inp]
        sub = C[(C.input == inp) & (C.kind != "harness-strict")]          # strict rows: cells.csv only
        rank = {k: i for i, k in enumerate(KIND_ORDER)}
        systems = list(dict.fromkeys(sub.assign(_r=sub.kind.map(lambda k: rank.get(k, 99)))
                                     .sort_values("_r", kind="stable").system))
        L += [f"## {title}", "",
              "| system | kind | " + " | ".join(f"{LABEL[c]} ({dict((b[0], b[1]) for b in BENCH)[c]})"
                                              for c in cols) + " |",
              "|---|---|" + "---|" * len(cols)]
        for s in systems:
            r = sub[sub.system == s]
            kind = r.kind.iloc[0]
            vals = []
            for c in cols:
                x = r[r.split == c]
                vals.append(_fmt(x.iloc[0]) if len(x) else "–")
            L.append(f"| {s} | {kind} | " + " | ".join(vals) + " |")
        L.append("")
    L += bias(C)
    L += diagnosis(C)
    low = C[(C.mapped < 0.9) & C.get("acc_lenient", pd.Series(np.nan, index=C.index)).notna()]
    if len(low):
        L += ["## Format diagnostic: cells mapped below 0.90, re-read leniently", "",
              "`lenient` accepts an inflected verdict (\"should be accepted\", \"not accepted\" -> reject) where the "
              "requested one-word answer is missing (`bm.ood_compare.lenient_binary`). Diagnostic only: it shows whether "
              "format or content sets a low score; the reported number is always the strict one above.", "",
              "| system | benchmark | mapped | acc | mapped (lenient) | acc (lenient) |", "|---|---|---|---|---|---|"]
        for r in low.itertuples():
            L.append(f"| {r.system} | {LABEL[r.split]} | {r.mapped:.2f} | {r.acc:.3f} | {r.mapped_lenient:.2f} | "
                     f"{r.acc_lenient:.3f} |")
        L.append("")
    if len(D):
        L += ["## Input utilization (native systems): wt − shuffled / wt − input removed, item-paired", "",
              "| system | " + " | ".join(LABEL[c] for c in order) + " |", "|---|" + "---|" * len(order)]
        for s in dict.fromkeys(D.system):
            vals = []
            for c in order:
                a = D[(D.system == s) & (D.split == c) & (D.vs == "shuf")]
                b = D[(D.system == s) & (D.split == c) & (D.vs == "nobio")]
                fa = "–" if not len(a) else (f"**{a.delta.iloc[0]:+.2f}**" if a.lo.iloc[0] > 0 else
                                            f"{a.delta.iloc[0]:+.2f}")
                fb = "–" if not len(b) else f"{b.delta.iloc[0]:+.2f}"
                vals.append(f"{fa} / {fb}")
            L.append(f"| {s} | " + " | ".join(vals) + " |")
        L.append("")
    G = T["by_group"]
    if len(G):
        for ds, title in (("rulecomp-flat-ood", "B flat-ood by operator (xor is the split's clean test)"),
                          ("mutcomp-deep", "M deep by number of substitutions (the extrapolation curve)")):
            g = G[G.split == ds]
            if not len(g):
                continue
            groups = sorted(dict.fromkeys(g.group))
            L += [f"## {title}", "", "| system | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
            for s in dict.fromkeys(g.system):
                x = g[g.system == s]
                L.append(f"| {s} | " + " | ".join(
                    f"{x[x.group == k].acc.iloc[0]:.3f} (n {x[x.group == k].n.iloc[0]})" if (x.group == k).any()
                    else "–" for k in groups) + " |")
            L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    run(a.out)


if __name__ == "__main__":
    main()
