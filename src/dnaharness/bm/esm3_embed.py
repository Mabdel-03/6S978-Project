"""ESM3 probe features for any bm family, with BioReason-Pro's own encoder. Runs in R/envs/bm-brp.

The encoder is `bioreason2.models.protein_encoder.ESM3Encoder` (`esm3_sm_open_v1`, embedding_layer=37,
bf16) -- exactly the (L+2) x 1536 states BioReason-Pro projects into its language model -- so a probe on
these features measures the signal *the evaluated model actually receives*, not the signal some other
encoder could extract. Two features per sequence:

  raw_body_mean   mean of the layer-37 states over residues only (the standard probe feature)
  rl_all_mean     BioReason-Pro-RL's `protein_projection` applied per position, then mean: Z_ESM3,
                  the representation the RL model's language model reads

Input is a jobs file of {"key", "sequence"} rows; `key` is the caller's id (goprot uses
sha1(sequence)). Output is `<out_dir>/<tag>.s<i>of<n>.part###.npz` with `ids` plus the two features,
resumable: any key already present in ANY part file for this tag is skipped, so a preempted shard
restarts cleanly.

The shard id is in the filename because it has to be. The first version named parts `<tag>.part###`
and chose the next free number at startup; eight shards started together, all chose 000, and each
overwrote the others' files -- 64,112 sequences embedded, 13,528 kept, and no error anywhere.

    python -m dnaharness.bm.esm3_embed --jobs jobs.jsonl --out_dir R/bm/rulecomp/emb --tag pool --shard 0/8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BRP_REPO = REPO / "third_party" / "bio-posttrain" / "BioReason-Pro"
RL_SNAP = "24b20477670fb27e35e469b9a73197a81f9c53d0"      # the snapshot goprot's features used
FEATURES = ("raw_body_mean", "rl_all_mean")


def done_keys(out_dir: Path, tag: str) -> set:
    import numpy as np
    out = set()
    for p in sorted(out_dir.glob(f"{tag}.*part*.npz")):
        if ".tmp." not in p.name:
            out |= set(np.load(p)["ids"].tolist())
    return out


def load(out_dir: Path, tag: str, feature: str = "raw_body_mean"):
    """(ids, matrix) for every part file of `tag`, de-duplicated by first occurrence."""
    import numpy as np
    ids, mats, seen = [], [], set()
    for p in sorted(Path(out_dir).glob(f"{tag}.*part*.npz")):
        if ".tmp." in p.name:
            continue
        z = np.load(p)
        ks = [str(x) for x in z["ids"].tolist()]
        keep = [i for i, k in enumerate(ks) if k not in seen]
        seen.update(ks[i] for i in keep)
        ids += [ks[i] for i in keep]
        mats.append(z[feature][keep])
    if not mats:
        return [], np.zeros((0, 0), np.float32)
    return ids, np.concatenate(mats)


def run(jobs, out_dir: Path, tag: str, flush_every: int = 500, max_len: int = 1024, shard: str = "0/1"):
    import numpy as np
    import torch
    sys.path.insert(0, str(BRP_REPO))
    from bioreason2.models.protein_encoder import create_protein_encoder
    from huggingface_hub import snapshot_download

    out_dir.mkdir(parents=True, exist_ok=True)
    done = done_keys(out_dir, tag)
    todo, seen = [], set(done)
    for j in jobs:
        if j["key"] not in seen and len(j["sequence"]) <= max_len:
            seen.add(j["key"])
            todo.append((j["key"], j["sequence"]))
    todo.sort(key=lambda kv: len(kv[1]))          # similar lengths together: steadier memory
    print(f"[esm3] {len(todo)} to embed ({len(done)} already done for tag {tag!r})", flush=True)
    if not todo:
        return
    enc = create_protein_encoder("esm3_sm_open_v1", inference_mode=True, embedding_layer=37)
    enc.model = enc.model.to("cuda", dtype=torch.bfloat16)
    ck = snapshot_download("wanglab/bioreason-pro-rl", revision=RL_SNAP, allow_patterns=["protein_projection.pt"])
    proj = torch.nn.Sequential(torch.nn.Linear(1536, 2560), torch.nn.GELU(), torch.nn.Linear(2560, 2560))
    proj.load_state_dict(torch.load(f"{ck}/protein_projection.pt", map_location="cpu"), strict=True)
    proj = proj.to("cuda", dtype=torch.bfloat16).eval()

    stem = f"{tag}.s{shard.replace('/', 'of')}"
    existing = sorted(out_dir.glob(f"{stem}.part*.npz"))
    part = 1 + max([int(p.stem.rsplit("part", 1)[1]) for p in existing if ".tmp" not in p.name], default=-1)
    buf = {k: [] for k in ("ids",) + FEATURES}
    t0 = time.time()

    def flush():
        nonlocal part, buf
        if not buf["ids"]:
            return
        tmp = out_dir / f"{stem}.part{part:03d}.tmp.npz"
        np.savez(tmp, ids=np.array(buf["ids"]), **{k: np.stack(buf[k]).astype(np.float32) for k in FEATURES})
        tmp.replace(out_dir / f"{stem}.part{part:03d}.npz")
        part += 1
        buf = {k: [] for k in buf}

    for n, (k, seq) in enumerate(todo, 1):
        with torch.no_grad():
            h = enc.encode_sequences([seq], [0], 1)[0]           # (L+2, 1536)
            assert h.shape[0] == len(seq) + 2, (h.shape, len(seq))
            z = proj(h.to(torch.bfloat16))
            buf["ids"].append(k)
            buf["raw_body_mean"].append(h.float()[1:-1].mean(0).cpu().numpy())
            buf["rl_all_mean"].append(z.float().mean(0).cpu().numpy())
        if n % flush_every == 0:
            flush()
            print(f"[esm3] {n}/{len(todo)}  {n / (time.time() - t0):.1f} seq/s", flush=True)
    flush()
    print(f"[esm3] done {len(todo)} in {(time.time() - t0) / 60:.1f} min", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard", default="")
    a = ap.parse_args(argv)
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        jobs = jobs[i::n]
    run(jobs, Path(a.out_dir), a.tag, shard=a.shard or "0/1")


if __name__ == "__main__":
    main()
