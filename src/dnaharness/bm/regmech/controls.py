"""RegMech C7 control systems (plan C7): three deterministic answerers that go through the SAME planner -> expected
ledger -> collector -> host scorer -> analysis path as the models, to show that the B_missing contrasts can return
both outcomes and are not produced by the pipeline itself.

  control-b4       negative control. B4 (strong no-DNA GBT, fit on TRAIN) for the recipient, copied into every
                   condition: full vs annotations_only and full vs matched wrong DNA must differ by exactly 0, so H1/H2
                   cannot be rejected (a pipeline that "found" DNA use here would be broken).
  control-dnahash  sensitivity-only control. Additive forecast + a deterministic N(0, sd_train(eps)) draw seeded by a
                   hash of the DNA shown (no DNA -> additive). It reacts to the DNA but carries no information about
                   the outcome, so it must FAIL H1/H2: sensitivity to the input is not use of it.
  control-b10      positive control. B10 (non-negative stack of B4..B9 with DNA features) on the DNA SHOWN: the full
                   condition uses the item's own quartet, matched wrong DNA the donor's quartet (as a virtual family:
                   recipient visible values + donor sequences), and the no-DNA conditions fall back to B4. It must
                   pass H1/H2 when G9 passes (its full-vs-annotations gap is the dev ISV).

Inputs a control may use: the task's public inputs.json (visible values, DNA text, answer protocol, targets) and
step-0 models fit on train only. The release index is read for KEYS only (family_id, day, donor_family_id) to look
up baseline features -- never gold.

    python -m dnaharness.bm.regmech.controls --run <run_id>      # writes batch/<label>/answers.jsonl per control
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CONTROLS = ("control-b4", "control-dnahash", "control-b10")
MIN_SCHEMA = "regmech.answer_min.v1"
ANSWER_SCHEMA = "regmech.answer.v1"
RUN_SCHEMA = "regmech.batch_answer.v1"


# ----------------------------------------------------------------------------------------------- answers

def visible(inputs: dict) -> Tuple[float, Optional[str]]:
    """(additive forecast from the DISPLAYED singles, DNA shown in design-state order or None)."""
    state = {c["construct_id"]: c.get("design_state") for c in inputs.get("constructs") or []}
    v = {}
    for o in inputs.get("observations") or []:
        if o.get("kind") == "measured_activity" and o.get("status") == "observed" and o.get("value") is not None:
            v[state.get(o["construct_id"])] = float(o["value"])
    if not {"00", "10", "01"} <= set(v):
        raise ValueError(f"episode {inputs.get('episode_id')}: visible singles missing ({sorted(map(str, v))})")
    cons = sorted(inputs.get("constructs") or [], key=lambda c: str(c.get("design_state")))
    dna = "|".join(c["dna"] for c in cons if c.get("dna"))
    return v["10"] + v["01"] - v["00"], (dna or None)


def answer_text(inputs: dict, y11: float) -> str:
    add, _ = visible(inputs)
    y11 = float(np.round(y11, 4))
    if inputs["answer_protocol"] == MIN_SCHEMA:
        return f"Answer: {y11!r}\n"
    preds = []
    for t in inputs["targets"]:
        tid = t["target_id"]
        if tid.endswith("y11"):
            preds.append({"target_id": tid, "point": y11})
        elif tid.endswith("epsilon"):
            preds.append({"target_id": tid, "point": float(np.round(y11 - add, 4))})
    return json.dumps({"schema_version": ANSWER_SCHEMA, "episode_id": inputs["episode_id"], "predictions": preds,
                       "claims": [], "limitations": []}, allow_nan=False) + "\n"


def dnahash_eps(dna: Optional[str], sd: float) -> float:
    if not dna:
        return 0.0
    seed = int(hashlib.sha256(dna.encode()).hexdigest()[:16], 16)
    return float(np.random.default_rng(seed).normal(0.0, sd))


# ------------------------------------------------------------------------------------------- predictions

def baseline_predictions(keys: List[Tuple[str, int, Optional[str]]], seed: Optional[int] = None) -> dict:
    """eps_hat for (family_id, day, donor or None): B4 on the recipient, B10 on the recipient's own DNA or (donor
    given) on the donor's DNA with the recipient's visible values. One fit on TRAIN (step-0 seed)."""
    from dnaharness import config
    from . import baselines as BL
    data = BL.load()
    # a donor contributes only its DNA: donors whose own measurements fail QC (so absent from the step-0 family
    # table) are still valid donors -> take their rows from the curated table so their features exist
    fam_all = pd.read_parquet(BL.root() / "curated" / BL.BUILD_ID / "families.parquet").set_index("family_id",
                                                                                                    drop=False)
    need = sorted({k[2] for k in keys if k[2] and k[2] not in data.fam.index} & set(fam_all.index))
    if need:
        data.fam = pd.concat([data.fam, fam_all.loc[need]])
    feats = BL.construct_features(data, Path(config.path("root")) / "evo2_cache_te")
    items = data.items.set_index(["family_id", "day"], drop=False)
    tr = data.items[data.items["split"] == "train"].reset_index(drop=True)
    rows, vfam, order, vids = [], [], [], set()
    for f, d, donor in keys:
        if (f, d) not in items.index:
            continue
        r = items.loc[(f, d)].copy()
        if donor:
            vid = f"{f}@{donor}"
            if donor not in data.fam.index:
                continue
            if vid not in vids:                       # one virtual family per (recipient, donor), all days
                fr = data.fam.loc[donor].copy()
                fr["family_id"] = vid
                fr.name = vid
                vfam.append(fr)
                vids.add(vid)
            r["family_id"] = vid
        rows.append(r)
        order.append((f, d, donor))
    if vfam:
        data.fam = pd.concat([data.fam, pd.DataFrame(vfam)])
        data.fam.index.name = None
    te = pd.DataFrame(rows).reset_index(drop=True)
    models = [m for m in BL.STACK_INPUTS if m != "B8" or "evo2_mean" in feats]
    out = BL.fit_predict(data, feats, tr, te, BL.OOF_SEEDS[0] if seed is None else seed, models=models)
    sd = float(np.std(tr["epsilon"], ddof=1))
    preds = {k: {"B4": float(out["B4"][i]), "B10": float(out["B10"][i])} for i, k in enumerate(order)}
    return {"preds": preds, "sd_train_eps": sd, "models": models, "n_train": int(len(tr))}


def control_answer(model: str, cond: str, inputs: dict, key: Tuple[str, int, Optional[str]], P: dict
                   ) -> Optional[str]:
    add, dna = visible(inputs)
    rec_key = (key[0], key[1], None)
    if model == "control-b4":
        p = P["preds"].get(rec_key)
        return None if p is None else answer_text(inputs, add + p["B4"])
    if model == "control-dnahash":
        return answer_text(inputs, add + dnahash_eps(dna, P["sd_train_eps"]))
    if model == "control-b10":
        if not dna:                                          # no DNA shown -> the strong no-DNA baseline
            p = P["preds"].get(rec_key)
            return None if p is None else answer_text(inputs, add + p["B4"])
        p = P["preds"].get(key)
        return None if p is None else answer_text(inputs, add + p["B10"])
    raise ValueError(model)


# ---------------------------------------------------------------------------------------------------- run

def run(run_id: str) -> dict:
    from dnaharness import config
    from .planner import runs_root
    rdir = runs_root() / run_id
    man = json.loads((rdir / "run_manifest.json").read_text())
    fam, rel = man["release"].split("/")
    root = Path(config.path("datasets")) / fam / rel
    index = {}
    for x in (root / "_meta" / "index.jsonl").read_text().splitlines():
        r = json.loads(x)
        m = r["meta"] or {}
        index[r["task_name"]] = (m.get("family_id"), m.get("day"), m.get("donor_family_id"))   # keys only
    ledger = [json.loads(x) for x in (rdir / "expected_ledger.jsonl").read_text().splitlines()]
    todo = [r for r in ledger if r["expected"] and r["model"] in CONTROLS]
    keys = set()
    for r in todo:
        f, d, donor = index[r["task_name"]]
        if f is None or d is None:
            continue
        keys.add((f, int(d), None))
        if donor:
            keys.add((f, int(d), donor))
    t0 = time.time()
    P = baseline_predictions(sorted(keys, key=lambda k: (k[0], k[1], k[2] or "")))
    print(f"[controls] fit on {P['n_train']} train items ({P['models']}): {time.time() - t0:.0f}s", flush=True)
    counts: Dict[str, int] = {}
    shards: Dict[str, list] = {}
    for r in todo:
        f, d, donor = index[r["task_name"]]
        inputs = json.loads((root / r["condition"] / r["task_name"] / "environment" / "inputs.json").read_text())
        ans = control_answer(r["model"], r["condition"], inputs, (f, int(d), donor), P) if f is not None else None
        rec = {"schema_version": RUN_SCHEMA, "task_name": r["task_name"], "label": r["label"], "model": r["model"],
               "attempt_index": r["attempt_index"], "condition": r["condition"], "episode_id": r["episode_id"],
               "status": "completed", "seed_base": None, "render_sha256": None,
               "dnaharness": {"seed": None, "policy": "control", "decoding": None, "handles_resolved": 0,
                              "handles_neutralized": 0, "dna_shas": [], "prompt_fingerprint": None,
                              "finish_reason": "stop", "truncated_in_think": False, "completion_tokens": 0},
               "answer": ans, "t": time.time()}
        shards.setdefault(r["label"], []).append(rec)
        counts[r["model"]] = counts.get(r["model"], 0) + (ans is not None)
    for label, recs in shards.items():
        od = rdir / "batch" / label
        od.mkdir(parents=True, exist_ok=True)
        with open(od / "answers.jsonl.part", "w") as fh:
            for rec in recs:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        (od / "answers.jsonl.part").replace(od / "answers.jsonl")
    res = {"run_id": run_id, "answered": counts, "n_expected": len(todo), "sd_train_eps": P["sd_train_eps"],
           "stack_inputs": P["models"], "runtime_s": round(time.time() - t0, 1)}
    (rdir / "controls.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.run), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
