"""Zero-shot CellWhisperer CLIP reference (no LLM, no atlas supervision) on the bm-cellwhisperer eval cells.

Each cell's Z_CW (the L2-normalised 2,048-d CLIP transcriptome projection the chat model receives; intact and
count-shuffled seeds 0-2, from cellwhisperer_embed) is compared by cosine with the CLIP text-tower embedding
(model.embed_texts: BioBERT pooled -> text projection, L2-normalised) of each candidate answer of the atlas, and
the most similar candidate is the prediction. Candidates are the same canonical labels the chat model chooses
from (BioMirage LABEL_MAP: Tabula Sapiens / Cell Ontology names for the pancreas and lung study shorthand).
Templates: "Sample of a {label}" (CellWhisperer's own zero-shot annotation default, validation/zero_shot/
single_cell_annotation), "This cell is a {label}" (the chat model's answer string) and "{label}".

    python -m dnaharness.bm.models.cellwhisperer_clip_zeroshot --input R/bm/cellwhisperer/clip_zs_input.json \
        --emb_dir R/bm/cellwhisperer/emb --out R/bm/cellwhisperer/clip_zeroshot.csv
Runs on CPU in R/envs/bm-cw (cwd without a config.yaml).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

R = os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978")
CLIP_CKPT = Path(R) / "bm/cellwhisperer/repo/results/models/jointemb/cellwhisperer_clip_v1.ckpt"
TEMPLATES = {"sample_of_a": "Sample of a {}", "this_cell_is_a": "This cell is a {}", "plain": "{}"}
KEYS = ["zcw_intact", "zcw_shuffle_s0", "zcw_shuffle_s1", "zcw_shuffle_s2"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from cellwhisperer.utils.model_io import load_cellwhisperer_model
    pl_model, _tok, _proc = load_cellwhisperer_model(str(CLIP_CKPT))
    model = pl_model.model.eval()
    spec = json.load(open(a.input))
    rows = []
    for at, d in spec.items():
        z = np.load(Path(a.emb_dir) / f"{at}_eval.npz")
        cands = d["candidates"]
        gold = np.array([cands.index(g) for g in d["gold"]])
        er = np.array(d["emb_row"])
        for tname, tpl in TEMPLATES.items():
            with torch.no_grad():
                T = model.embed_texts([tpl.format(c) for c in cands]).float().cpu().numpy()
            for key in KEYS:
                Z = z[key][er]
                S = Z @ T.T
                pred = S.argmax(1)
                for i in range(len(er)):
                    rows.append({"atlas": at, "item_id": d["item_id"][i], "template": tname, "zcw": key,
                                 "pred": cands[pred[i]], "gold": cands[gold[i]], "correct": int(pred[i] == gold[i]),
                                 "margin": float(S[i, gold[i]] - np.max(np.delete(S[i], gold[i])))})
            acc = {k: np.mean([r["correct"] for r in rows if r["atlas"] == at and r["template"] == tname and r["zcw"] == k])
                   for k in KEYS}
            print(f"[clip-zs] {at} {tname}: " + " ".join(f"{k}={v:.3f}" for k, v in acc.items()), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
