"""Score a human rater's CSV from human_rating.html against the judge, Claude and (if present) Codex.

    /orcd/pool/005/hmor/6S978/envs/main/bin/python report/judge_validation/score_human.py human_labels_XX.csv [more.csv ...]
        [--codex report/judge_validation/codex_labels.csv]

item_id "jvNN" = row NN (0-based) of sample_ids.csv. Field: flags_conflict. Judge and Claude labels come from
report/judge_validation_frontier.csv. "unsure" and blank labels are dropped from each comparison (counts printed);
a sensitivity line also scores unsure as flag and as no-flag against the judge.
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODELS = ["claude-opus-5.5", "claude-sonnet-5.5", "gemini-3.8-flash", "gpt-oss-120b"]
LAB = {"flag": 1, "no_flag": 0, "1": 1, "0": 0, "true": 1, "false": 0, "yes": 1, "no": 0}


def kappa(x, y):
    x, y = np.asarray(x, int), np.asarray(y, int)
    if not len(x):
        return np.nan
    po = (x == y).mean()
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def to01(v):
    return LAB.get(str(v).strip().lower(), np.nan)


def load_codex(path: Path, sample: pd.DataFrame):
    """Accept either item_id-keyed or (id, model)-keyed files; label column codex|label|flags_conflict|rater."""
    if not path.exists():
        return None
    c = pd.read_csv(path)
    if "field" in c.columns:
        c = c[c.field == "flags_conflict"]
    col = next((k for k in ("codex", "label", "flags_conflict", "rater") if k in c.columns), None)
    if col is None:
        print(f"[codex] {path}: no label column found in {list(c.columns)}; skipped")
        return None
    c = c.assign(codex=c[col].map(to01))
    if "item_id" in c.columns:
        return c.set_index("item_id").codex
    keyed = sample.reset_index().merge(c[["id", "model", "codex"]], on=["id", "model"], how="left")
    return keyed.set_index("item_id").codex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--codex", default=str(HERE / "codex_labels.csv"))
    a = ap.parse_args()

    sample = pd.read_csv(HERE / "sample_ids.csv")
    sample["item_id"] = [f"jv{i:02d}" for i in range(len(sample))]
    sample = sample.set_index("item_id")
    F = pd.read_csv(REPO / "report/judge_validation_frontier.csv")
    F = F[F.field == "flags_conflict"].set_index(["id", "model"])
    sample["judge"] = [F.judge.get((i, m), np.nan) for i, m in zip(sample.id, sample.model)]
    sample["claude"] = [F.rater.get((i, m), np.nan) for i, m in zip(sample.id, sample.model)]
    cx = load_codex(Path(a.codex), sample)
    if cx is not None:
        sample["codex"] = cx.reindex(sample.index)
    others = ["judge", "claude"] + (["codex"] if cx is not None else [])

    for path in a.csv:
        H = pd.read_csv(path, dtype=str, keep_default_na=False)
        bad = set(H.item_id) - set(sample.index)
        if bad:
            sys.exit(f"{path}: unknown item ids {sorted(bad)}")
        rater = ", ".join(sorted(set(H.rater) - {""})) or "?"
        S = sample.join(H.set_index("item_id")[["label", "note"]], how="inner")
        S["human"] = S.label.map(to01)
        print(f"\n=== {path}  (rater: {rater})  n={len(S)}  flag={int((S.human == 1).sum())} "
              f"no_flag={int((S.human == 0).sum())} unsure={int((S.label == 'unsure').sum())} "
              f"blank={int((S.label == '').sum())}")
        rows = []
        for m in MODELS + ["pooled"]:
            q = S if m == "pooled" else S[S.model == m]
            r = {"model": m, "n": len(q), "unsure": int(q.human.isna().sum()), "human_pos": int((q.human == 1).sum())}
            for o in others:
                v = q[q.human.notna() & q[o].notna()]
                r[f"agree_{o}"] = (v.human == v[o]).mean() if len(v) else np.nan
                r[f"kappa_{o}"] = kappa(v.human, v[o])
            v = q[q.judge.notna() & q.claude.notna()]
            r["kappa_judge_claude"] = kappa(v.judge, v.claude)
            rows.append(r)
        print(pd.DataFrame(rows).round(2).to_string(index=False))
        for fill in (1, 0):
            v = S.assign(h=S.human.fillna(fill))
            print(f"sensitivity, unsure->{fill}: pooled kappa vs judge {kappa(v.h, v.judge):.2f}, "
                  f"vs claude {kappa(v.h, v.claude):.2f}")
        notes = S[S.note.str.strip() != ""]
        if len(notes):
            print("notes:")
            for i, r in notes.iterrows():
                print(f"  {i} [{r.model}] {r.label or 'blank'}: {r.note}")


if __name__ == "__main__":
    main()
