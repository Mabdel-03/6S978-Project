"""Evo2-1B per-window features for the VEP family (host-side baselines and the Evo2 score tool).

ONE forward pass per distinct 2,048-bp window (the same encoder path as serving/evo2_cache.py: Transformer
Engine blocked, bf16, one sequence per pass) yields:
  logprobs  next-token log-probabilities, float16 [L-1] (position t scores base t+1). Window LL and the
            indel-aware aligned-region LLR are computed host-side from these (analysis/vep_baselines.py).
  pooled    blocks.20.mlp.l3 rows, float16 [1920] each: `site` (index 1024 = first differing base),
            `down32` (mean of [1024, 1056)), `up` (mean of [0, 1024): locus only, identical for ref and var
            up to bf16 noise), `mean` (all positions).
Full [L, 1920] rows (what the gateway serves) stay in serving/evo2_cache.py; this job stores ~16 KB/window.

Input : <datasets>/vep/_meta/windows.parquet (ref_w / var_w of every manifest row), de-duplicated by sha.
Output: <root>/evo2_vep/shard-<i>of<n>.npz  (shas, lengths, logprobs, site, down32, up, mean)

    python -m dnaharness.serving.evo2_vep --shard 0/4        # inside evo2.sif, see slurm/evo2_vep.sbatch
"""
from __future__ import annotations

import os

os.environ.setdefault("BIOREASON_USE_VORTEX_PYTORCH_LINEAR", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

SITE = 1024
DOWN = 32
LAYER = "blocks.20.mlp.l3"


def distinct_windows(windows_parquet: Path):
    import pandas as pd
    w = pd.read_parquet(windows_parquet)
    seen = {}
    for s in list(w.ref_w) + list(w.var_w):
        seen.setdefault(hashlib.sha256(s.encode()).hexdigest(), s)
    return sorted(seen.items())


def load_te_bf16(model_name: str):
    """Evo2 with Transformer Engine linears but FP8 input projections disabled (bf16 GEMMs). Same loading as
    bioreason.utils.evo2_compat.load_evo2's blocked branch, except TE is NOT blocked, so vortex uses TELinear
    instead of its pure-PyTorch fallback -- isolates 'FP8 numerics' from 'fallback implementation'."""
    import pkgutil
    from pathlib import Path as _P

    import yaml
    from evo2 import Evo2
    from evo2.utils import CONFIG_MAP, HF_MODEL_NAME_MAP
    from huggingface_hub import constants, hf_hub_download
    from vortex.model.model import StripedHyena
    from vortex.model.tokenizer import CharLevelTokenizer
    from vortex.model.utils import dotdict, load_checkpoint
    cfg = yaml.safe_load(pkgutil.get_data("evo2", CONFIG_MAP[model_name]))
    cfg["use_fp8_input_projections"] = False
    weights = _P(constants.HF_HUB_CACHE).parent / f"{model_name}.pt"
    if not weights.exists():
        weights = _P(hf_hub_download(repo_id=HF_MODEL_NAME_MAP[model_name], filename=f"{model_name}.pt"))
    model = StripedHyena(dotdict(cfg, Loader=yaml.FullLoader))
    load_checkpoint(model, str(weights))
    e = Evo2.__new__(Evo2)
    e.model = model
    e.tokenizer = CharLevelTokenizer(512)
    return e


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", default=None, help="default: <datasets>/vep/_meta/windows.parquet")
    ap.add_argument("--out", default=None, help="default: <root>/evo2_vep")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--bioreason-repo", default=None)
    ap.add_argument("--model-name", default="evo2_1b_base")
    ap.add_argument("--engine", default=None, choices=["blocked", "official", "te_bf16"],
                    help="blocked: TE import blocked -> vortex PyTorch-linear fallback (BioReason's setting); "
                         "official: Evo2() as shipped (TE FP8, Ada/Hopper GPU); te_bf16: TE linears with FP8 input "
                         "projections OFF (bf16 GEMMs; runs on A100). Default: from BIOREASON_USE_VORTEX_PYTORCH_LINEAR.")
    a = ap.parse_args(argv)
    i, n = (int(x) for x in a.shard.split("/"))
    if a.engine in ("official", "te_bf16"):
        os.environ["BIOREASON_USE_VORTEX_PYTORCH_LINEAR"] = "0"       # before the import hook is consulted
    elif a.engine == "blocked":
        os.environ["BIOREASON_USE_VORTEX_PYTORCH_LINEAR"] = "1"

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from dnaharness import config
    repo = a.bioreason_repo or str(Path(__file__).resolve().parents[3] / "third_party" / "bio-posttrain" / "BioReason")
    sys.path.insert(0, repo)
    from bioreason.utils.force_vortex_pytorch_linear import install_import_hook
    install_import_hook()                                       # must precede `import torch`
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("[evo2-vep] no CUDA device (run with --nv on a GPU node)")
    from bioreason.models.evo2_tokenizer import Evo2Tokenizer
    from bioreason.utils.evo2_compat import load_evo2

    windows = Path(a.windows) if a.windows else config.path("datasets") / "vep" / "_meta" / "windows.parquet"
    out = Path(a.out) if a.out else config.path("root") / "evo2_vep"
    out.mkdir(parents=True, exist_ok=True)
    from dnaharness.serving.evo2_cache import check_cache_mode
    mode = {"blocked": "te_blocked", "official": "official", "te_bf16": "te_bf16"}.get(a.engine)
    print(f"[evo2-vep] mode: {check_cache_mode(out, mode)}", flush=True)
    dest = out / f"shard-{i}of{n}.npz"
    if dest.exists():
        print(f"[evo2-vep] {dest} exists; nothing to do")
        return
    todo = distinct_windows(windows)[i::n]
    print(f"[evo2-vep] shard {i}/{n}: {len(todo)} windows -> {dest}", flush=True)

    device = torch.device("cuda")
    evo2 = load_te_bf16(a.model_name) if a.engine == "te_bf16" else load_evo2(a.model_name)
    evo2.model = evo2.model.to(device, dtype=torch.bfloat16).eval()
    tok = Evo2Tokenizer(evo2.tokenizer)
    L = 2048
    lp = np.full((len(todo), L - 1), np.nan, dtype=np.float16)
    feats = {k: np.zeros((len(todo), 1920), dtype=np.float16) for k in ("site", "down32", "up", "mean")}
    lengths = np.zeros(len(todo), dtype=np.int32)
    torch.cuda.synchronize()
    t0 = time.time()
    for k, (sha, seq) in enumerate(todo):
        enc = tok([seq], padding=True, truncation=True, max_length=L, return_tensors="pt",
                  return_attention_mask=True, add_special_tokens=False)
        ids = enc["input_ids"].to(device)
        m = int(enc["attention_mask"][0].sum())
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            logits, emb = evo2(ids, return_embeddings=True, layer_names=[LAYER])
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        logp = torch.log_softmax(logits[0, :m - 1].float(), dim=-1)
        tgt = ids[0, 1:m]
        lp[k, :m - 1] = logp.gather(1, tgt.unsqueeze(1)).squeeze(1).cpu().numpy().astype(np.float16)
        e = emb[LAYER][0, :m].float()
        feats["site"][k] = e[SITE].cpu().numpy()
        feats["down32"][k] = e[SITE:SITE + DOWN].mean(0).cpu().numpy()
        feats["up"][k] = e[:SITE].mean(0).cpu().numpy()
        feats["mean"][k] = e.mean(0).cpu().numpy()
        lengths[k] = m
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(todo)}  {(time.time() - t0) / (k + 1):.3f}s/window", flush=True)
    torch.cuda.synchronize()
    gpu_s = time.time() - t0
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, shas=np.array([s for s, _ in todo]), lengths=lengths, logprobs=lp, **feats)
    tmp.rename(dest)
    (out / f"shard-{i}of{n}.json").write_text(json.dumps({
        "n": len(todo), "gpu_seconds": round(gpu_s, 1), "gpu": torch.cuda.get_device_name(),
        "model": a.model_name, "layer": LAYER, "vortex_pytorch_linear": os.environ["BIOREASON_USE_VORTEX_PYTORCH_LINEAR"]}))
    print(f"[evo2-vep] done: {len(todo)} windows in {gpu_s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
