"""Probe features from ChatNT's OWN DNA path (runs in R/envs/bm-chatnt, GPU).

For every eval item (wt and shuf_dna sequence) and every probe-train item of R/bm/chatnt, from the released
ChatNT checkpoint. Its encoder is a fine-tuned NT-v2 500M: weights differ from the public
nucleotide-transformer-v2-500m-multi-species by 1-16% (relative Frobenius norm; scripts/bm/chatnt_compare_encoder.py):

  nt_final  ChatNT encoder output = what the Perceiver reads (NT-v2 500M, 29 blocks, + the RoBERTa head's first
            LayerNorm, as in chatNT.py TorchNucleotideTransformer.forward), mean over non-pad tokens incl. <cls>
  nt_l21    hidden state after block 21 (config.nt_config.embeddings_layers_to_save = [21]), mean-pooled
  nt_l12    hidden state after block 12, mean-pooled
  z_nt      the 64 resampled tokens inserted into Vicuna's prompt (Perceiver resampler, conditioned on the
            item's own question prompt), mean over the 64 tokens (4,096-d)

Inputs are tokenized exactly as in the native arm (released tokenizers; bio window 512 tokens with truncation;
English = the full prompt), but padded to the batch maximum; pads are masked in both the NT encoder and the
Perceiver, so outputs equal the 512-padded ones up to bf16 numerics (`--check` measures this against the full
ChatNT forward).

    python -m dnaharness.bm.models.chatnt_embed [--tasks ...] [--batch_size 64]  -> R/bm/chatnt/emb/<fm>/<task>.npz
    python -m dnaharness.bm.models.chatnt_embed --check                         -> smoke + equivalence report
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from dnaharness.bm.families.chatnt import common as C
from dnaharness.bm.models.chatnt import load_model

FMS = ("nt_final", "nt_l21", "nt_l12", "z_nt")
LAYERS = {"nt_l21": 21, "nt_l12": 12}


class Extractor:
    def __init__(self, bm, m):
        self.bm, self.m, self.torch = bm, m, m.torch
        self.model = m.model
        self.nt = self.model.biobrain_encoder.nt_model
        self._saved = {}
        for name, layer in LAYERS.items():
            self.nt.attention_blocks[layer - 1].register_forward_hook(self._hook(name))

    def _hook(self, name):
        def f(_mod, _inp, out):
            self._saved[name] = out["embeddings"]
        return f

    def english_ids(self, prompts):
        tok = self.m.english_tokenizer(prompts, return_tensors="pt", padding="longest").input_ids
        return tok

    def bio_ids(self, seqs):
        return self.m.bio_tokenizer(seqs, return_tensors="pt", padding="longest", truncation=True,
                                    max_length=self.bm.BIO_MAX_LENGTH).input_ids

    def features(self, prompts, seqs):
        torch = self.torch
        dev = self.m.device
        eng = self.english_ids(prompts).to(dev)
        assert self.m.english_tokenizer.padding_side == "right"
        bio = self.bio_ids(seqs).to(dev)
        # chatNT.py TorchMultiOmicsModel.forward remaps token ids before the projection
        V = self.model.gpt_config.vocab_size
        e = eng.clone()
        e[e == V - 1] = 0
        e[e == V] = V - 1
        with torch.no_grad():
            self._saved = {}
            emb = self.model.biobrain_encoder(bio_token_ids=bio)                  # (B, L, 1024)
            proj = self.model.projection_model(bio_token_ids=bio, bio_embeddings=emb, english_token_ids=e)
            mask = (bio != self.m.bio_pad_id).unsqueeze(-1).float()
            den = mask.sum(1)
            out = {"nt_final": (emb.float() * mask).sum(1) / den}
            for name in LAYERS:
                out[name] = (self._saved[name].float() * mask).sum(1) / den
            out["z_nt"] = proj.float().mean(1)                                    # (B, 4096)
        return {k: v.cpu().numpy() for k, v in out.items()}, proj


def check(bm, m, ex: Extractor, man):
    """Notebook example; first-token fast path == teacher forcing; dynamic-padding z_nt == full forward z_nt."""
    torch = m.torch
    rep = {}
    r = m.run_batch([bm.NOTEBOOK_ENGLISH], [bm.NOTEBOOK_DNA], max_new_tokens=20)[0]
    rep["notebook_generation"] = r["raw_generation"]
    rep["notebook_expected"] = bm.NOTEBOOK_EXPECTED
    rep["notebook_margin"] = r["L_yes"] - r["L_no"]
    sub = man.groupby("task").head(2).head(16)
    prompts = [bm.build_prompt(q) for q in sub.question]
    seqs = list(sub.sequence)
    t0 = time.time()
    rows = m.run_batch(prompts, seqs, generate=False)
    torch.cuda.synchronize()
    rep["first_token_batch16_s"] = time.time() - t0
    eng = m.tokenize_english(prompts).to(m.device)
    bio = m.tokenize_bio(seqs).to(m.device)
    with torch.no_grad():
        outs = m.model(multi_omics_tokens_ids=(eng, bio), projection_english_tokens_ids=eng,
                       projected_bio_embeddings=None)
    full_z = outs["projected_bio_embeddings"][:, 0].float().mean(1).cpu().numpy()
    feats, _ = ex.features(prompts, seqs)
    dz = np.abs(full_z - feats["z_nt"]).max()
    cos = (full_z * feats["z_nt"]).sum(1) / np.linalg.norm(full_z, axis=1) / np.linalg.norm(feats["z_nt"], axis=1)
    rep["z_nt_dynamic_vs_full_maxabs"] = float(dz)
    rep["z_nt_dynamic_vs_full_min_cos"] = float(cos.min())
    diffs = []
    for p, s, rr in list(zip(prompts, seqs, rows))[:3]:
        gy, _ = m.teacher_forced_logprob(p, s, " Yes")
        gn, _ = m.teacher_forced_logprob(p, s, " No")
        diffs.append(max(abs(gy - rr["L_yes"]), abs(gn - rr["L_no"])))
    rep["fast_vs_teacher_forced_maxabs"] = float(max(diffs))
    rep["first_token_rows"] = [{"task": t, "gold": g, "margin": x["L_yes"] - x["L_no"]}
                               for t, g, x in zip(sub.task, sub.gold, rows)]
    t0 = time.time()
    big = man.head(256)
    for i in range(0, 256, 64):
        ex.features([bm.build_prompt(q) for q in big.question[i:i + 64]], list(big.sequence[i:i + 64]))
    torch.cuda.synchronize()
    rep["embed_256_s"] = time.time() - t0
    return rep


def run(tasks, batch_size, check_only=False):
    import pandas as pd
    bm, m = load_model()
    ex = Extractor(bm, m)
    root = C.bm_dir()
    man = pd.read_parquet(root / "manifest.parquet")
    if check_only:
        rep = check(bm, m, ex, man)
        (root / "smoke_check.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps({k: v for k, v in rep.items() if k != "first_token_rows"}, indent=1, default=str))
        return
    cond = pd.read_parquet(root / "conditions.parquet")
    shuf = cond[cond.condition == "shuf_dna"].set_index("item_id").sequence
    train = pd.read_parquet(root / "probe_train.parquet")
    for task in tasks:
        outp = {fm: root / "emb" / fm / f"{task}.npz" for fm in FMS}
        if all(p.exists() for p in outp.values()):
            print(f"{task}: exists, skip", flush=True)
            continue
        t0 = time.time()
        e = man[man.task == task]
        tr = train[train.task == task]
        ids = list(tr.item_id) + list(e.item_id) + [f"{i}|shuf_dna" for i in e.item_id]
        qs = list(tr.question) + list(e.question) + list(e.question)
        ss = list(tr.sequence) + list(e.sequence) + [shuf[i] for i in e.item_id]
        order = np.argsort([len(s) for s in ss], kind="stable")
        buf = {fm: [None] * len(ids) for fm in FMS}
        for k in range(0, len(order), batch_size):
            idx = order[k:k + batch_size]
            feats, _ = ex.features([bm.build_prompt(qs[i]) for i in idx], [ss[i] for i in idx])
            for fm in FMS:
                for j, i in enumerate(idx):
                    buf[fm][i] = feats[fm][j]
        for fm in FMS:
            outp[fm].parent.mkdir(parents=True, exist_ok=True)
            X = np.stack(buf[fm]).astype(np.float16 if fm == "z_nt" else np.float32)
            np.savez(outp[fm], ids=np.array(ids), X=X)
        print(f"{task}: {len(ids)} rows ({len(tr)} train, {len(e)} eval x2) in {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    run(a.tasks or C.CLASSIFICATION_TASKS, a.batch_size, a.check)


if __name__ == "__main__":
    main()
