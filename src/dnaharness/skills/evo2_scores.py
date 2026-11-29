"""Per-position Evo2-1B log-likelihoods (and, if missing, the blocks.20.mlp.l3 embedding cache) for
every DNA window referenced by generated tasks. Runs inside evo2.sif on a GPU node with exactly the
encoder settings of serving/evo2_cache.py (Transformer Engine blocked, bf16, one sequence per pass,
char tokenizer, truncation 2048), so the embeddings it writes are interchangeable with that cache.

Output: <root>/evo2_scores/<sha>.npy   float32 [L-1]: log P(x[t+1] | x[:t+1]), t = 0..L-2
        <evo2_cache>/<sha>.pt          bf16 [L, 1920] (only when not already cached)
        <root>/evo2_scores/_stats.json

    sbatch slurm/evo2_scores.sbatch   (all _meta dirs under <datasets>)
"""
from __future__ import annotations

import os

os.environ.setdefault("BIOREASON_USE_VORTEX_PYTORCH_LINEAR", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

LAYER = "blocks.20.mlp.l3"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta-dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="<root>/evo2_scores")
    ap.add_argument("--emb-cache", required=True, help="<root>/evo2_cache")
    ap.add_argument("--bioreason-repo", required=True)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--model-name", default="evo2_1b_base")
    a = ap.parse_args(argv)

    sys.path.insert(0, a.bioreason_repo)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from bioreason.utils.force_vortex_pytorch_linear import install_import_hook
    install_import_hook()                               # must precede `import torch`

    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("[evo2-scores] torch sees no CUDA device (run with --nv on a GPU node)")
    from bioreason.models.evo2_tokenizer import Evo2Tokenizer
    from bioreason.utils.evo2_compat import load_evo2
    from dnaharness.serving.evo2_cache import iter_sequences

    out, emb_dir = Path(a.out), Path(a.emb_cache)
    out.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)
    todo = [(sha, s) for sha, s in iter_sequences(a.meta_dirs)
            if not (out / f"{sha}.npy").exists() or not (emb_dir / f"{sha}.pt").exists()]
    print(f"[evo2-scores] {len(todo)} sequences -> {out}", flush=True)
    if not todo:
        return
    device = torch.device("cuda")
    evo2 = load_evo2(a.model_name)
    evo2.model = evo2.model.to(device, dtype=torch.bfloat16).eval()
    tok = Evo2Tokenizer(evo2.tokenizer)
    t0 = time.time()
    for k, (sha, seq) in enumerate(todo):
        enc = tok([seq], padding=True, truncation=True, max_length=a.max_length,
                  return_tensors="pt", return_attention_mask=True, add_special_tokens=False)
        ids = enc["input_ids"].to(device)
        valid = int(enc["attention_mask"][0].sum())
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            # same call as bioreason.utils.evo2_inference.run_evo2_embeddings, keeping the logits too
            outputs, embs = evo2(ids, return_embeddings=True, layer_names=[LAYER])
            logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs     # [1, L, V]
            lp = torch.log_softmax(logits[0, : valid - 1].float(), dim=-1)
            nxt = ids[0, 1:valid]
            tok_lp = lp.gather(-1, nxt[:, None]).squeeze(-1).cpu().numpy().astype("float32")
        np.save(out / f"{sha}.npy", tok_lp)
        ep = emb_dir / f"{sha}.pt"
        if not ep.exists():
            rows = embs[LAYER].squeeze(0)[:valid].to(torch.bfloat16).cpu().contiguous()
            assert rows.shape == (min(len(seq), a.max_length), 1920), rows.shape
            torch.save(rows, ep)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    gpu_s = time.time() - t0
    sp = out / "_stats.json"
    stats = json.loads(sp.read_text()) if sp.exists() else {"runs": []}
    stats["runs"].append({"n": len(todo), "gpu_seconds": round(gpu_s, 2), "gpu": torch.cuda.get_device_name(),
                          "layer": LAYER, "ts": time.time()})
    sp.write_text(json.dumps(stats, indent=2))
    print(f"[evo2-scores] done: {len(todo)} in {gpu_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()
