"""Probe embeddings for bm-prot2text: the representation Prot2Text-V2 itself reads.

Loads ONLY the esm_encoder.* (ESM2-3B, 36 layers, 2,560-d, as fine-tuned/shipped inside the released
Prot2Text-V2 checkpoint) and adapter.* weights from the released safetensors, builds the same modules the
model's remote code builds (EsmModel(config.esm_config, add_pooling_layer=False), ModalityAdapter), and writes
per protein:
  emb/p2t_esm_mean.npz       mean of the last ESM layer over residue tokens (BOS/EOS excluded), 2,560-d
  emb/p2t_adapter_mean.npz   mean of the adapter output over all ESM tokens (what is spliced into the
                             Llama prompt, incl. BOS/EOS), 4,096-d
for every manifest protein (eval + train pool), sequences N-terminally truncated at 1,021 residues as the
released loader does; and the same two for the eval proteins' seed-0 shuffled sequences (BioMirage
shuffle_sequence(seq, 0, accession)) as *_shuf0.npz. Each npz: ids (item_id), X (float16).

    python -m dnaharness.bm.families.prot2text.embed [--limit N] [--token-budget 24000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bm.families.prot2text import BM

SNAP = "xiao-fei/Prot2Text-V2-11B-Instruct-hf"
REV = "ec57acd96f2a24912f30bf5596eb4cc435a92682"
ESM_TOK = ("biohub/esm2_t36_3B_UR50D", "476b639933c8baad5ad09a60ac1a87f987b656fc")


def snap(repo, rev):
    return Path(os.environ["HF_HOME"]) / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / rev


def load_modules(device="cuda"):
    import torch
    from safetensors import safe_open
    from transformers import EsmConfig, EsmModel
    p = snap(SNAP, REV)
    cfg = json.load(open(p / "config.json"))
    esm = EsmModel(EsmConfig(**cfg["esm_config"]), add_pooling_layer=False)
    ad = cfg["adapter_config"]
    adapter = torch.nn.ModuleDict({"fc1": torch.nn.Linear(ad["input_dim"], ad["intermediate_dim"]),
                                   "fc2": torch.nn.Linear(ad["intermediate_dim"], ad["output_dim"])})
    wmap = json.load(open(p / "model.safetensors.index.json"))["weight_map"]
    esd, asd = {}, {}
    for shard in sorted({v for k, v in wmap.items() if k.startswith(("esm_encoder.", "adapter."))}):
        with safe_open(str(p / shard), framework="pt") as f:
            for k in f.keys():
                if k.startswith("esm_encoder."):
                    esd[k[len("esm_encoder."):]] = f.get_tensor(k)
                elif k.startswith("adapter.") and k.split(".")[1] in ("fc1", "fc2"):
                    asd[k[len("adapter."):]] = f.get_tensor(k)
    missing, unexpected = esm.load_state_dict(esd, strict=False)
    missing = [m for m in missing if "pooler" not in m]
    assert not missing, missing[:5]
    adapter.load_state_dict(asd)
    esm = esm.to(device=device, dtype=torch.bfloat16).eval()
    adapter = adapter.to(device=device, dtype=torch.bfloat16).eval()
    return esm, adapter, {"unexpected_esm_keys": list(unexpected)[:10]}


def adapter_forward(adapter, h):
    """ModalityAdapter.forward in eval mode (dropout off): GELU(fc1) -> GELU(fc2) -> L2 normalise."""
    import torch
    x = torch.nn.functional.gelu(adapter["fc1"](h))
    x = torch.nn.functional.gelu(adapter["fc2"](x))
    return torch.nn.functional.normalize(x, p=2, dim=-1)


def embed(seqs, ids, esm, adapter, tok, token_budget=24000, max_bs=64, log_every=200):
    import torch
    order = np.argsort([-len(s) for s in seqs])
    E = np.zeros((len(seqs), esm.config.hidden_size), np.float16)
    A = np.zeros((len(seqs), adapter["fc2"].out_features), np.float16)
    i, nb, t0 = 0, 0, time.time()
    while i < len(order):
        L = len(seqs[order[i]]) + 2
        bs = max(1, min(max_bs, token_budget // L))
        idx = order[i:i + bs]
        batch = [seqs[j] for j in idx]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=True)
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.no_grad():
            h = esm(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
            a = adapter_forward(adapter, h)
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            # residue mask: drop BOS (pos 0) and EOS (last attended position)
            rm = enc["attention_mask"].clone()
            rm[:, 0] = 0
            lens = enc["attention_mask"].sum(1)
            rm[torch.arange(len(batch)), lens - 1] = 0
            rm = rm.unsqueeze(-1).to(h.dtype)
            e = (h.float() * rm.float()).sum(1) / rm.float().sum(1).clamp(min=1)
            am = (a.float() * m.float()).sum(1) / m.float().sum(1)
        E[idx] = e.cpu().numpy().astype(np.float16)
        A[idx] = am.cpu().numpy().astype(np.float16)
        i += bs
        nb += 1
        if nb % log_every == 0:
            print(f"  {i}/{len(seqs)} in {time.time() - t0:.0f}s", flush=True)
    return E, A


def embed_train_full(a):
    """All train-split proteins, in resumable parts of 20k (emb/trainfull_parts/), then one npz."""
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, os.environ["BM_DRIVER"])
    import common as C
    from dnaharness.bm.families.prot2text import BIOMIRAGE
    tr = pd.read_parquet(BIOMIRAGE / "data" / "train.parquet")
    if a.limit:
        tr = tr.iloc[:a.limit]
    out = BM / "emb" / "trainfull_parts"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(snap(*ESM_TOK)))
    esm, adapter, _ = load_modules()
    step = 20000
    for k, s in enumerate(range(0, len(tr), step)):
        f = out / f"part{k:03d}.npz"
        if f.exists():
            continue
        part = tr.iloc[s:s + step]
        t0 = time.time()
        E, A = embed([x[:C.OFFICIAL_MAX_SEQ] for x in part.sequence], part.accession.tolist(), esm, adapter, tok,
                     a.token_budget, log_every=10**9)
        np.savez(f, ids=part.accession.values.astype(str), E=E, A=A)
        print(f"part {k}: {len(part)} in {time.time() - t0:.0f}s", flush=True)
    parts = [np.load(f) for f in sorted(out.glob("part*.npz"))]
    ids = np.concatenate([p["ids"] for p in parts])
    np.savez(BM / "emb" / "p2t_esm_mean_trainfull.npz", ids=ids, X=np.concatenate([p["E"] for p in parts]))
    np.savez(BM / "emb" / "p2t_adapter_mean_trainfull.npz", ids=ids, X=np.concatenate([p["A"] for p in parts]))
    print("DONE trainfull", len(ids), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--token-budget", type=int, default=24000)
    ap.add_argument("--train-full", action="store_true",
                    help="embed every Prot2Text-Data train protein (248k) -> emb/p2t_*_trainfull.npz (ids = accession)")
    a = ap.parse_args(argv)
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, os.environ["BM_DRIVER"])
    import common as C  # bio-mirage prot2text_driver: shuffle_sequence, OFFICIAL_MAX_SEQ
    if a.train_full:
        return embed_train_full(a)
    man = pd.read_parquet(BM / "manifest.parquet")
    if a.limit:
        man = man.groupby("split").head(a.limit).reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(str(snap(*ESM_TOK)))
    esm, adapter, info = load_modules()
    print(json.dumps(info), torch.cuda.get_device_name(0), flush=True)
    out = BM / "emb"
    out.mkdir(parents=True, exist_ok=True)
    sfx = f".limit{a.limit}" if a.limit else ""

    seqs = [s[:C.OFFICIAL_MAX_SEQ] for s in man.sequence]
    t0 = time.time()
    E, A = embed(seqs, man.item_id.tolist(), esm, adapter, tok, a.token_budget)
    print(f"intact: {len(seqs)} proteins in {time.time() - t0:.0f}s", flush=True)
    np.savez(out / f"p2t_esm_mean{sfx}.npz", ids=man.item_id.values.astype(str), X=E)
    np.savez(out / f"p2t_adapter_mean{sfx}.npz", ids=man.item_id.values.astype(str), X=A)

    ev = man[(man.split == "eval") & man.within_1021].reset_index(drop=True)
    shuf = [C.shuffle_sequence(s, 0, pid) for s, pid in zip(ev.sequence, ev.item_id)]
    E, A = embed(shuf, ev.item_id.tolist(), esm, adapter, tok, a.token_budget)
    np.savez(out / f"p2t_esm_mean_shuf0{sfx}.npz", ids=ev.item_id.values.astype(str), X=E)
    np.savez(out / f"p2t_adapter_mean_shuf0{sfx}.npz", ids=ev.item_id.values.astype(str), X=A)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
