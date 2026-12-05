"""Reference harness arms for the final eval (docs/FINAL_EVAL.md): a text root given the leaf FACTS of each item.

The native arms (bm.models.*_ood) ask one question: does a biological reasoning model read its input and compose
what it reads? When the answer is "no" -- every released checkpoint on this suite -- they cannot say which half
failed. These arms split the two, on the same fixed sample (results/bm/ood_suite/sample.json, `wt` items):

  facts_true            the TRUE leaf facts, written into the prompt. A root that composes perfectly scores the
                        oracle (1.000 on every B / R composition split, the additive rate on M). What it scores
                        is the reasoning ceiling of that LLM backbone, with perception removed.
  facts_probe           the leaf facts as an encoder probe PREDICTS them from the biological input (P(true) per
                        statement; predicted single-substitution effects on M), as if a tool had been called on
                        each handle. The probe is the gate's extractor: the same features and fits that set the
                        `ceiling` metric. What a root scores here is what reasoning over the input's currently
                        readable signal can buy -- the target a native model that used its input would reach.
  facts_probe_mismatch  facts_probe values taken from OTHER units (another eval protein / element; another item's
                        parts with the same k). The root must fall to chance: the control that it reads the facts.

Stages (each in the environment that has what it needs):

    R/envs/bm-brp/bin/python -m dnaharness.bm.facts_arms facts       # probe fits -> R/bm/final_eval/facts/*.json
    R/envs/bm-brp/bin/python -m dnaharness.bm.facts_arms prompts     # -> R/bm/final_eval/prompts/<arm>/<ds>.jsonl
    R/envs/serve/bin/python  -m dnaharness.bm.facts_arms run --model <path> --tag qwen3-32b --arm facts_true --think

Answers land at R/bm_runs/<ds>/<tag>-<arm>[-think]/wt/answers.jsonl, the layout bm.ood_compare.scored reads, so the
arms are scored by bm_scoring exactly like every native model.

Prompt rule, as in bm.models.ood_prompt: the text is the text-only arm's prompt, unchanged (handles stay opaque,
the criterion is the same), with one FACTS block inserted before the closing "answer directly" line. For family M
the per-substitution values are listed per candidate without naming the substitutions, so no residue identity
enters as text.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
OUT = ROOT / "bm" / "final_eval"
FACTS = OUT / "facts"
PROMPTS = OUT / "prompts"
ARMS = ("facts_true", "facts_probe", "facts_probe_mismatch")
DATASETS = ["rulecomp-atoms", "rulecomp-flat-id", "rulecomp-flat-ood", "rulecomp-nested", "rulecomp-relational",
            "mutcomp-singles", "mutcomp-k2", "mutcomp-deep",
            "regcomp-atoms", "regcomp-pairs-id", "regcomp-pairs-ood", "regcomp-triads"]
SEED = 20261129
CLOSER = "You cannot read files or run code; answer directly."


def _sample_rows(ds: str) -> List[dict]:
    """Index rows of the sampled `wt` tasks of one dataset, in sample order."""
    from dnaharness.bm.models import ood_prompt as O
    names = O.sample_names(ds, "wt")
    want = set(names)
    rows = {}
    with open(ROOT / "datasets" / f"bm-{ds}" / "_meta" / "index.jsonl") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r["task_name"] in want:
                    rows[r["task_name"]] = r
    return [rows[n] for n in names if n in rows]


# ---- stage 1: facts (true and probe-predicted) for every unit the sample touches ----------------------------------

def _rulecomp_facts() -> dict:
    from dnaharness.bm.families.rulecomp import build_data as B
    from dnaharness.bm.families.rulecomp import corpus as C
    from dnaharness.bm.families.rulecomp import probes as P
    sp = json.load(open(C.V3 / "splits.json"))
    pbp = B.props_by_protein(B.load_props(1), P.KEYS)
    row, X = P.load_features("raw_body_mean")
    pr = P.property_probes(row, X, sp["train_proteins"], sp["eval_proteins"], pbp)
    need = set()
    for ds in DATASETS:
        if ds.startswith("rulecomp"):
            for r in _sample_rows(ds):
                need.update(x for x in (r.get("protein_a"), r.get("protein_b")) if x)
    out = {acc: {"true": {k: pbp[acc][k] for k in P.KEYS},
                 "probe": {k: pr["proba"][k].get(acc) for k in pr["proba"]}} for acc in sorted(need)}
    pool = sorted(set(sp["eval_proteins"]) & set(next(iter(pr["proba"].values()))))
    return {"units": out, "mismatch_pool": {a: {k: pr["proba"][k].get(a) for k in pr["proba"]} for a in pool},
            "per_property": pr["per_property"]}


def _regcomp_facts() -> dict:
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from dnaharness.bm import nt_embed as NT
    from dnaharness.bm.families.regcomp import common as G
    from dnaharness.bm.families.regcomp.probes import _clf
    els = {e["key"]: e for e in map(json.loads, open(G.V1 / "elements.jsonl"))}
    ids, X = NT.load(G.EMB, "v1", "nt_final")
    rb = {k: i for i, k in enumerate(ids)}
    row = {k: rb[e["emb_key"]] for k, e in els.items() if e["emb_key"] in rb}
    train = [k for k, e in els.items() if e["side"] == "train" and k in row]
    evalk = [k for k, e in els.items() if e["side"] == "eval" and k in row]
    proba, per = {}, {}
    for c in G.CELLS:
        trk = [k for k in train if els[k][f"fact_{c}"] is not None]
        m = _clf().fit(X[[row[k] for k in trk]], np.array([els[k][f"fact_{c}"] for k in trk], bool))
        proba[c] = dict(zip(evalk, m.predict_proba(X[[row[k] for k in evalk]])[:, 1].tolist()))
        evk = [k for k in evalk if els[k][f"fact_{c}"] is not None]
        per[c] = {"auroc": float(roc_auc_score([els[k][f"fact_{c}"] for k in evk], [proba[c][k] for k in evk]))}
        print(f"[facts] regcomp probe {c}: AUROC {per[c]['auroc']:.3f}", flush=True)
    need = set()
    for ds in DATASETS:
        if ds.startswith("regcomp"):
            for r in _sample_rows(ds):
                need.update(r["elements"])
    units = {k: {"true": {c: els[k][f"fact_{c}"] for c in G.CELLS}, "probe": {c: proba[c].get(k) for c in G.CELLS}}
             for k in sorted(need)}
    return {"units": units, "mismatch_pool": {k: {c: proba[c][k] for c in G.CELLS} for k in evalk},
            "per_property": per}


def _mutcomp_facts() -> dict:
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from dnaharness.bm import esm3_embed as E
    from dnaharness.bm.families.mutcomp import common as G
    ids, X = E.load(G.EMB, "v1", "raw_body_mean")
    row = {k: i for i, k in enumerate(ids)}
    split = json.load(open(G.V1 / "split.json"))
    var = pd.read_parquet(G.V1 / "variants.parquet")
    singles = var[var.k == 1]
    z = {(d, m): float(v) for d, m, v in zip(singles.DMS_id, singles.mutant, singles.z)}

    def emb(d, m):
        return X[row[f"{d}|{m}"]] if f"{d}|{m}" in row else None
    Xs, ys = [], []
    for d, g in singles[singles.DMS_id.isin(split["train_assays"])].groupby("DMS_id"):
        w = emb(d, "WT")
        if w is None:
            continue
        for m, v in zip(g.mutant, g.z):
            e = emb(d, m)
            if e is not None:
                Xs.append(e - w)
                ys.append(v)
    ext = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(np.array(Xs), np.array(ys))   # = probes.py

    def pred(d, m):
        e, w = emb(d, m), emb(d, "WT")
        return None if e is None or w is None else float(ext.predict((e - w)[None])[0])
    units = {}
    for ds in DATASETS:
        if ds.startswith("mutcomp"):
            for r in _sample_rows(ds):
                for cid in r["cand_ids"]:
                    for m in cid.split(":"):
                        key = f"{r['DMS_id']}|{m}"
                        if key not in units:
                            units[key] = {"true": z.get((r["DMS_id"], m)), "probe": pred(r["DMS_id"], m)}
    print(f"[facts] mutcomp: {len(units)} single substitutions; "
          f"{sum(v['true'] is None for v in units.values())} without a true z, "
          f"{sum(v['probe'] is None for v in units.values())} without a prediction", flush=True)
    return {"units": units}


def cmd_facts(a):
    FACTS.mkdir(parents=True, exist_ok=True)
    for fam, fn in (("rulecomp", _rulecomp_facts), ("regcomp", _regcomp_facts), ("mutcomp", _mutcomp_facts)):
        if a.only and fam not in a.only:
            continue
        d = fn()
        json.dump(d, open(FACTS / f"{fam}.json", "w"))
        print(f"[facts] {fam}: {len(d['units'])} units -> {FACTS / (fam + '.json')}", flush=True)


# ---- stage 2: prompts -----------------------------------------------------------------------------------------

def _fmt_true(v: Optional[bool]) -> str:
    return "unknown" if v is None else ("TRUE" if v else "FALSE")


def _fmt_p(v: Optional[float]) -> str:
    return "unavailable" if v is None else f"probability {v:.2f}"


HEAD = {
    "true": "Reference facts about the biological inputs behind the handles (ground truth from experimental "
            "annotation). Use them:",
    "probe": "Output of a sequence-analysis tool that was run on the biological input behind each handle. For each "
             "statement it reports its predicted probability that the statement is true; the tool is informative "
             "but imperfect:",
    "true_reg": "Reference facts about the regulatory elements behind the handles (ground truth from the "
                "measured activity: each element's expression level in each cell type is either HIGH or LOW). "
                "Use them:",
    "probe_reg": "Output of a sequence-analysis tool that was run on the DNA behind each handle. Each element's "
                 "expression level in a cell type is either HIGH or LOW; the tool reports its predicted probability "
                 "that the level is HIGH. The tool is informative but imperfect:",
    "mut_true": "Measured effect of each single substitution the candidates carry (ground truth: the within-assay "
                "z-score of that single mutant's measured fitness; higher means it performs better in the assay). "
                "Each candidate's values are listed in no particular order:",
    "mut_probe": "Output of a sequence-analysis tool that predicts the effect of each single substitution the "
                 "candidates carry (on the within-assay z-score scale of measured fitness; higher means better in "
                 "the assay). The tool is informative but imperfect. Each candidate's values are listed in no "
                 "particular order:",
}


def _roles(fam: str, row: dict, inputs: dict, payload: dict):
    """role -> (label, unit, handle). Presentation order is shuffled by the task writers, so roles come from each
    handle's payload ("role", "accession" / "element"), checked against the index's role-ordered units."""
    if fam == "rulecomp":
        if "proteins" in inputs:
            ents = [(f"protein {e['code']}", e["protein"]) for e in inputs["proteins"]]
        else:
            ents = [("the protein", inputs["protein"])]
        index_units = {"A": row["protein_a"], "B": row.get("protein_b")}
        unit_key = "accession"
    else:
        ents = [(f"element {e['code']}", e["dna"]) for e in inputs["elements"]]
        index_units = {"ABC"[i]: k for i, k in enumerate(row["elements"])}
        unit_key = "element"
    out = {}
    for label, h in ents:
        role, unit = payload[h]["role"], payload[h][unit_key]
        if unit != index_units[role]:
            raise ValueError(f"{row['task_name']}: handle {h} role {role} is {unit}, index says {index_units[role]}")
        out[role] = (label, unit, h)
    return out


def _binary_block(fam: str, row: dict, inputs: dict, facts: dict, kind: str, rng: random.Random,
                  pool_keys: List[str], payload: dict) -> str:
    """Facts block for families B (rulecomp) and R (regcomp): one line per (entity, property) the criterion uses."""
    from dnaharness.bm.families.rulecomp import rules as RL
    rule = RL.parse_rule(row["rule_id"])
    roles = _roles(fam, row, inputs, payload)
    label = {e: v[0] for e, v in roles.items()}
    units = {e: v[1] for e, v in roles.items()}
    handles = {e: v[2] for e, v in roles.items()}
    if fam == "rulecomp":
        from dnaharness.bm.families.rulecomp import common as G
        ph = G.phrasing(1)

        def statement(ent, prop):
            return f"{label[ent]} {ph[prop][0]}"
    else:
        from dnaharness.bm.families.regcomp import common as G

        def statement(ent, prop):
            return f"{label[ent]}'s expression level in {G.CELL_TEXT[prop]}"
    swap = {}
    if kind == "mismatch":                       # each entity reads another eval unit's predictions
        for e, u in units.items():
            while True:
                o = rng.choice(pool_keys)
                if o != u:
                    break
            swap[e] = o
    lines = [HEAD[("true" if kind == "true" else "probe") + ("_reg" if fam == "regcomp" else "")]]
    by_ent: Dict[str, List[str]] = {}
    for p in rule.props:
        ent, prop = p.split(".", 1) if "." in p else ("A", p)
        if prop in by_ent.get(ent, []):
            continue
        by_ent.setdefault(ent, []).append(prop)
    for ent in sorted(by_ent):
        lines.append(f"{handles[ent]} ({label[ent]}):")
        for prop in by_ent[ent]:
            if kind == "true":
                v = facts["units"][units[ent]]["true"][prop]
                val = _fmt_true(v) if fam == "rulecomp" else ("unknown" if v is None else ("HIGH" if v else "LOW"))
            else:
                p = (facts["units"][units[ent]]["probe"].get(prop) if kind == "probe"
                     else facts["mismatch_pool"][swap[ent]].get(prop))
                val = _fmt_p(p) if fam == "rulecomp" else ("unavailable" if p is None
                                                             else f"probability of HIGH {p:.2f}")
            lines.append(f"  - {statement(ent, prop)}: {val}")
    return "\n".join(lines)


def _mut_block(row: dict, facts: dict, kind: str, donor: Optional[dict]) -> str:
    src = donor if kind == "mismatch" else row
    lines = [HEAD["mut_true" if kind == "true" else "mut_probe"]]
    for code, cid, dcid in zip(row["cand_codes"], row["cand_ids"], src["cand_ids"]):
        vals = []
        for m in dcid.split(":"):
            v = facts["units"].get(f"{src['DMS_id']}|{m}", {}).get("true" if kind == "true" else "probe")
            vals.append("unavailable" if v is None else f"{v:+.2f}")
        n = len(cid.split(":"))
        lines.append(f"  - candidate {code} ({n} substitution{'s' if n > 1 else ''}): {', '.join(vals)}")
    return "\n".join(lines)


def cmd_prompts(a):
    from dnaharness.bm.models import ood_prompt as O
    facts = {f: json.load(open(FACTS / f"{f}.json")) for f in ("rulecomp", "regcomp", "mutcomp")}
    for arm in ARMS:
        kind = {"facts_true": "true", "facts_probe": "probe", "facts_probe_mismatch": "mismatch"}[arm]
        (PROMPTS / arm).mkdir(parents=True, exist_ok=True)
        for ds in DATASETS:
            fam = ds.split("-", 1)[0]
            rng = random.Random(f"{SEED}|{arm}|{ds}")
            rows = _sample_rows(ds)
            tasks = {t.name: t for t in O.iter_sample(ds, "wt")}
            pool_keys = sorted(facts[fam].get("mismatch_pool", {}))
            by_k: Dict[int, List[dict]] = {}
            for r in rows:
                by_k.setdefault(r.get("k") or 0, []).append(r)
            n = 0
            with open(PROMPTS / arm / f"{ds}.jsonl", "w") as fh:
                for r in rows:
                    t = tasks[r["task_name"]]
                    instr = (Path(t.dir) / "instruction.md").read_text()
                    base = O.text_prompt(instr, t.inputs, parts=False)
                    assert base.endswith(CLOSER), base[-120:]
                    if fam == "mutcomp":
                        donor = None
                        if kind == "mismatch":
                            others = [o for o in by_k[r.get("k") or 0] if o["task_name"] != r["task_name"]]
                            donor = rng.choice(others)
                        block = _mut_block(r, facts[fam], kind, donor)
                    else:
                        block = _binary_block(fam, r, t.inputs, facts[fam], kind, rng, pool_keys, t.payload)
                    text = base[: -len(CLOSER)] + block + "\n\n" + CLOSER
                    fh.write(json.dumps({"task_name": r["task_name"], "dataset": ds, "arm": arm, "prompt": text}) + "\n")
                    n += 1
            print(f"[prompts] {arm:<22} {ds:<20} {n} prompts", flush=True)


# ---- stage 3: run a text root over the prompts -----------------------------------------------------------------

def cmd_run(a):
    from vllm import LLM, SamplingParams
    from dnaharness.bm.runner import AnswerWriter
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              tensor_parallel_size=a.tp, enable_prefix_caching=True, seed=0,
              **({"quantization": a.quantization} if a.quantization else {}))
    tok = llm.get_tokenizer()
    # 12k thinking tokens: at 4k, 20-50% of the probe-facts answers on the depth-2 splits were cut off mid-thought
    # (the roots deliberate over uncertain probabilities), which scores a reasoning budget, not reasoning
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens or (12288 if a.think else 64), seed=0)

    def chat(text):
        msgs = [{"role": "user", "content": text}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=a.think)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    for arm in a.arm:
        tag = f"{a.tag}-{arm.replace('_', '')}" + ("-think" if a.think else "")
        for ds in a.datasets or DATASETS:
            w = AnswerWriter(ROOT / "bm_runs" / ds / tag / "wt" / "answers.jsonl")
            recs = [json.loads(l) for l in open(PROMPTS / arm / f"{ds}.jsonl")]
            if a.retry_truncated:
                # re-ask items whose LATEST answer hit the token limit; the new line is appended and wins in
                # bm.ood_compare.scored (later lines overwrite earlier ones per task)
                last = {}
                if w.path.exists():
                    for line in open(w.path):
                        d = json.loads(line)
                        last[d["task_name"]] = d.get("meta", {}).get("finish")
                recs = [r for r in recs if last.get(r["task_name"]) == "length"]
            else:
                recs = [r for r in recs if r["task_name"] not in w.done]
            recs = recs[: a.limit or None]
            print(f"[run] {tag} {ds}: {len(recs)} prompts ({len(w.done)} done)", flush=True)
            if recs:
                outs = llm.generate([chat(r["prompt"]) for r in recs], sp)
                for r, o in zip(recs, outs):
                    text = o.outputs[0].text
                    w.write(r["task_name"], answer=text, raw=text,
                            meta={"model": a.tag, "arm": arm, "think": a.think, "max_tokens": sp.max_tokens,
                                  "n_out_tokens": len(o.outputs[0].token_ids),
                                  "finish": o.outputs[0].finish_reason})
            w.close()


# ---- stage 2b: check the generated prompts carry no shortcut ---------------------------------------------------

def cmd_check(a):
    """Shortcut audit of the generated prompts. For family M: is the first-listed candidate the gold answer more
    often than chance (a positional leak), and does "the larger sum of stated values wins" reproduce the probe
    ceiling (it should, exactly -- that IS the rule the prompt makes available). For B / R: does the facts block
    name only the criterion's own properties, and never the words accept / reject."""
    import re
    bad = 0
    for arm in ARMS:
        for ds in DATASETS:
            pf = PROMPTS / arm / f"{ds}.jsonl"
            if not pf.exists():
                continue
            rows = [json.loads(l) for l in open(pf)]
            idx = {r["task_name"]: r for r in _sample_rows(ds)}
            if ds.startswith("mutcomp"):
                first, larger, n = 0, 0, 0
                for r in rows:
                    g = idx[r["task_name"]]["gold"]["answer"]
                    lines = [x for x in r["prompt"].splitlines() if x.strip().startswith("- candidate ")]
                    codes = [x.split("candidate ")[1].split(" (")[0] for x in lines]
                    sums = [sum(float(v) for v in x.split("): ")[1].split(", ") if v != "unavailable")
                            for x in lines]
                    first += codes[0] == g
                    larger += codes[int(sums[1] > sums[0])] == g
                    n += 1
                flag = "  <-- POSITIONAL LEAK" if abs(first / n - 0.5) > 0.08 else ""
                bad += bool(flag)
                print(f"[check] {arm:<22} {ds:<20} n={n} first-listed-is-gold {first / n:.3f}"
                      f"  larger-stated-sum-is-gold {larger / n:.3f}{flag}", flush=True)
            else:
                from dnaharness.bm.families.rulecomp import rules as RL
                leak = extra = 0
                for r in rows:
                    # cmd_prompts builds base[:-len(CLOSER)] + block + "\n\n" + CLOSER, and base ends with the
                    # inputs.json fence, so the block is what sits between the LAST fence and the closing line
                    blk = r["prompt"].rsplit("```", 1)[-1].split(CLOSER)[0]
                    for h in HEAD.values():
                        blk = blk.replace(h, "")
                    if re.search(r"\b(accept|reject|yes|no)\b", blk, re.I):
                        leak += 1
                    props = {p.split(".", 1)[-1] for p in RL.parse_rule(idx[r["task_name"]]["rule_id"]).props}
                    stated = [x for x in blk.splitlines() if x.strip().startswith("- ")]
                    extra += len(stated) > len(props) * 3        # at most one line per (entity, property)
                flag = ("  <-- VERDICT WORD IN FACTS BLOCK" if leak else
                        "  <-- FACTS BEYOND THE CRITERION" if extra else "")
                bad += bool(leak or extra)
                print(f"[check] {arm:<22} {ds:<20} n={len(rows)} verdict-word {leak}  over-listed {extra}{flag}",
                      flush=True)
    print(f"[check] {'FAILED' if bad else 'clean'}")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("facts")
    f.add_argument("--only", nargs="*", default=None)
    sub.add_parser("prompts")
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--arm", nargs="+", default=["facts_true", "facts_probe"], choices=ARMS)
    r.add_argument("--datasets", nargs="*", default=None)
    r.add_argument("--think", action="store_true")
    r.add_argument("--max_tokens", type=int, default=0)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--tp", type=int, default=1)
    r.add_argument("--gpu_mem", type=float, default=0.90)
    r.add_argument("--max_model_len", type=int, default=16384)
    r.add_argument("--quantization", default=None, help="e.g. fp8: vLLM dynamic FP8 weights (Hopper); tag it")
    r.add_argument("--retry_truncated", action="store_true",
                   help="only re-run items whose latest answer stopped at the token limit")
    a = ap.parse_args(argv)
    rc = {"facts": cmd_facts, "prompts": cmd_prompts, "check": cmd_check, "run": cmd_run}[a.cmd](a)
    if rc:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
