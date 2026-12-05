"""Which covariate carries the covariate leak? (bm-rulecomp v3 diagnostic; R/envs/bm-brp)

The pre-registered covariate probe (organism group, length, InterPro count, annotation score, reference
count, each with the rule encoding) scored 0.60-0.71 on the atoms and flat splits, against a bar of 0.55.
Per-protein balance makes any function of the protein ALONE exactly 0.5, so the leak must be an interaction
between a covariate and the rule. Who can exploit it depends on which covariate it is:

  organism group      SHOWN to the agent: an exploitable prompt leak
  length              derivable from the sequence by any model that reads it: part of the biological input
  annotation score,   invisible to model and agent alike; a leak here means the LABELS track how well studied
  reference count,    a protein is (the annotation-completeness bias), not a shortcut anyone can take
  InterPro count

    python -m dnaharness.bm.families.rulecomp.leakdiag [--tag v3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.rulecomp import common as G       # noqa: E402
from dnaharness.bm.families.rulecomp import probes as PR      # noqa: E402

GROUPS = {"organism": ["org"], "length": ["len"], "annotation metadata": ["score", "refs", "nipr"],
          "all (as registered)": ["org", "len", "score", "refs", "nipr"]}


def covariate_block(p, which):
    parts = []
    if "org" in which:
        org = np.zeros(len(PR.ORGS), np.float32)
        org[PR.ORGS.index(p["coarse_organism"]) if p["coarse_organism"] in PR.ORGS else -1] = 1.0
        parts.append(org)
    if "len" in which:
        parts.append(np.array([np.log1p(p["length"])], np.float32))
    if "score" in which:
        parts.append(np.array([float(str(p.get("annotation_score") or "0").split()[0] or 0)], np.float32))
    if "refs" in which:
        parts.append(np.array([np.log1p(p["n_refs"])], np.float32))
    if "nipr" in which:
        parts.append(np.array([p["n_interpro"]], np.float32))
    return np.concatenate(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3_dir", default=str(G.FAM / "v3"))
    ap.add_argument("--out", default=str(PR.OUT / "covariate_leak_by_group.json"))
    a = ap.parse_args(argv)
    from dnaharness.bm.families.rulecomp import rules as RL
    v3 = Path(a.v3_dir)
    pool = {p["accession"]: p for p in map(json.loads, open(G.POOL))}
    items = {s: [json.loads(l) for l in open(v3 / f"{s}.items.jsonl")]
             for s in ("train-atoms", "train-flat", "atoms", "flat-id", "flat-ood", "nested")}
    train = items["train-atoms"] + items["train-flat"]

    def design(its, which):
        X = [np.concatenate([covariate_block(pool[it["protein_a"]], which),
                             PR.rule_encoding(RL.parse_rule(it["rule_id"]))]) for it in its]
        return np.array(X, np.float32), np.array([it["answer"] == "accept" for it in its])
    out = {}
    for name, which in GROUPS.items():
        Xtr, ytr = design(train, which)
        m = PR._mlp(G.SEED + 7).fit(Xtr, ytr)
        out[name] = {}
        for s in ("atoms", "flat-id", "flat-ood", "nested"):
            Xe, ye = design(items[s], which)
            out[name][s] = float((m.predict(Xe) == ye).mean())
        print(f"[leakdiag] {name:<22} " + "  ".join(f"{s} {v:.3f}" for s, v in out[name].items()), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[leakdiag] -> {a.out}")


if __name__ == "__main__":
    main()
