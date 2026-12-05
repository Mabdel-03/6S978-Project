"""Cross-check of the bm-prot2text probe numbers with the shared protocol, bm.probe.residual_signal, on the
12-way `category` target: X_bio = mean-pooled ESM2 output of Prot2Text-V2's encoder, X_text = the dense text
features (TF-IDF SVD + taxon one-hot + name-rule indicators), fit on the train pool (train_mask), scored on the
3,917 eval proteins, inner grouped CV by protein name, C in (0.001, 0.01, 0.1, 1). Writes
results/bm/prot2text/protocol_residual_category.json.

    python -m dnaharness.bm.families.prot2text.protocol [--n-train N]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from dnaharness.bm import probe
from dnaharness.bm.families.prot2text import RESULTS
from dnaharness.bm.families.prot2text.probes import load_emb, load_manifest, text_features


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=30000)
    ap.add_argument("--target", default="category")
    a = ap.parse_args(argv)
    man = load_manifest()
    tr = man[man.split == "train"].reset_index(drop=True).iloc[:a.n_train]
    ev = man[(man.split == "eval") & man.within_1021].reset_index(drop=True)
    (_, Xd_tr), (_, Xd_ev) = text_features(tr.name_str.values, tr.taxon_str.values, [ev.name_str.values],
                                           [ev.taxon_str.values])
    Xb = np.vstack([load_emb("p2t_esm_mean", tr.item_id), load_emb("p2t_esm_mean", ev.item_id)])
    Xt = np.vstack([Xd_tr, Xd_ev])
    y = np.concatenate([tr[f"y_{a.target}"].values, ev[f"y_{a.target}"].values])
    mask = np.r_[np.ones(len(tr), bool), np.zeros(len(ev), bool)]
    groups = np.concatenate([tr.name_str.str.lower().values, ev.name_str.str.lower().values])
    res = probe.residual_signal(Xb, Xt, y, train_mask=mask, groups=groups)
    out = {"target": a.target, "n_train": len(tr), "n_eval": res.n, "text": res.text, "bio": res.bio,
           "joint": res.joint, "resid_acc_joint_minus_text": res.resid_acc}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"protocol_residual_{a.target}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
