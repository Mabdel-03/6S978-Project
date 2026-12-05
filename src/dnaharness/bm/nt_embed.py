"""DNA probe features from ChatNT's OWN encoder, for any bm family. Runs in R/envs/bm-chatnt (GPU).

ChatNT is a DNA + text model whose encoder is a fine-tuned NT-v2 500M; `nt_final` is that encoder's output
mean-pooled over non-pad tokens -- exactly what ChatNT's Perceiver resampler reads -- so a probe on it
measures the signal the evaluated model actually receives (see bm/models/chatnt_embed.py, which this reuses).

Same contract as bm.esm3_embed: a jobs file of {"key", "sequence"} rows; output
`<out_dir>/<tag>.s<i>of<n>.part###.npz` with `ids` and `nt_final`; keys already present are skipped, and the
shard id is in the filename so concurrent shards cannot overwrite each other.

    python -m dnaharness.bm.nt_embed --jobs jobs.jsonl --out_dir R/bm/regcomp/emb --tag v1 --shard 0/4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

FEATURES = ("nt_final",)


def done_keys(out_dir: Path, tag: str) -> set:
    import numpy as np
    out = set()
    for p in sorted(out_dir.glob(f"{tag}.*part*.npz")):
        if ".tmp." not in p.name:
            out |= set(np.load(p)["ids"].tolist())
    return out


def load(out_dir: Path, tag: str, feature: str = "nt_final"):
    from dnaharness.bm.esm3_embed import load as _load
    return _load(out_dir, tag, feature)


def run(jobs, out_dir: Path, tag: str, shard: str = "0/1", batch: int = 64, flush_every: int = 2000):
    import numpy as np
    from dnaharness.bm.models.chatnt import load_model
    out_dir.mkdir(parents=True, exist_ok=True)
    done = done_keys(out_dir, tag)
    todo = [(j["key"], j["sequence"]) for j in jobs if j["key"] not in done]
    print(f"[nt] {len(todo)} to embed ({len(done)} already done for tag {tag!r})", flush=True)
    if not todo:
        return
    bm, m = load_model()
    torch = m.torch
    enc = m.model.biobrain_encoder
    stem = f"{tag}.s{shard.replace('/', 'of')}"
    existing = sorted(out_dir.glob(f"{stem}.part*.npz"))
    part = 1 + max([int(p.stem.rsplit("part", 1)[1]) for p in existing if ".tmp" not in p.name], default=-1)
    ids, feats = [], []
    t0 = time.time()

    def flush():
        nonlocal part, ids, feats
        if not ids:
            return
        tmp = out_dir / f"{stem}.part{part:03d}.tmp.npz"
        np.savez(tmp, ids=np.array(ids), nt_final=np.concatenate(feats).astype(np.float32))
        tmp.replace(out_dir / f"{stem}.part{part:03d}.npz")
        part += 1
        ids, feats = [], []

    n = 0
    for b in range(0, len(todo), batch):
        chunk = todo[b:b + batch]
        bio = m.bio_tokenizer([s for _, s in chunk], return_tensors="pt", padding="longest", truncation=True,
                              max_length=bm.BIO_MAX_LENGTH).input_ids.to(m.device)
        with torch.no_grad():
            emb = enc(bio_token_ids=bio)
            mask = (bio != m.bio_pad_id).unsqueeze(-1).float()
            z = (emb.float() * mask).sum(1) / mask.sum(1)
        ids += [k for k, _ in chunk]
        feats.append(z.cpu().numpy())
        n += len(chunk)
        if n % flush_every < batch:
            flush()
            print(f"[nt] {n}/{len(todo)}  {n / (time.time() - t0):.1f} seq/s", flush=True)
    flush()
    print(f"[nt] done {len(todo)} in {(time.time() - t0) / 60:.1f} min", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    i, n = (int(x) for x in a.shard.split("/"))
    run(jobs[i::n], Path(a.out_dir), a.tag, shard=a.shard, batch=a.batch)


if __name__ == "__main__":
    main()
