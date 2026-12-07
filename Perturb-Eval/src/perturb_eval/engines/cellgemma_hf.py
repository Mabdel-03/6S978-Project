"""CellGemma HF reference worker (pe-vllm env: torch + transformers); G5 official-example and HF-vs-vLLM parity.

Modes
-----
card     The model card's "Getting Started" example verbatim (released K562 control cell 0, ``Gene knockdown: <MYC KG
         sentence>``, temperature 0.7 with the checkpoint's generation_config top-k/top-p, eos = <eos> or <turn|>),
         decoded output; LFC from the card's torch ``ExpressionDecoder`` and from ``models.cellgemma`` (numpy) on the
         same text -> max |difference| (must be <= 1e-5) and the parsed list statistics. Receipt JSON.
prompts  HF generations for a JSONL of {id, prompt} (the adapter's exact prompts), ``--draws`` samples each, batched
         with left padding (rows are independent samples; batch only changes speed). Output JSONL {id, draw, text,
         n_new_tokens, finish}. The vLLM side of the parity comparison is produced by the runtime itself.
generate PRODUCTION (DR-004: vLLM parity failed, so CellGemma is generated here). Input: a needed-profiles JSONL from
         ``perturb-eval run cellgemma-hf-plan`` ({key, draw, audit, prompt, decoder, handle, text_in, notes, engine}).
         Each row becomes one generation record ``pe-cellgemma-generation-1`` with ``engine: hf_batch``, written
         atomically to ``<cache>/{profiles|audit}/<key[:2]>/<key>.d<draw>.json`` -- the exact path and schema the
         runtime reads. Existing records are never overwritten (resume-safe; preemption loses at most one batch).
         Sampling is ``_generate`` unchanged (the parity reference). Rows are batched by prompt length; the batch seed
         is sha256 of the sorted member ids, so a record's seed is recorded but regeneration is not bitwise
         reproducible (bf16 batching); the stored record is the result of record.

Loads the LOCKED snapshot path offline (HF_HUB_OFFLINE=1), bfloat16, one GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _load(snapshot: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    return tok, model


def _card_decoder(snapshot: str, name: str):
    import safetensors.torch
    import torch
    from torch import nn

    class ExpressionDecoder(nn.Module):  # verbatim from the model card
        def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    root = Path(snapshot) / "decoders" / name
    cfg = json.loads((root / "config.json").read_text())
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(safetensors.torch.load_file(str(root / "model.safetensors")))
    return dec.eval().double(), json.loads((root / "mean_delta_global.json").read_text())


def _generate(tok, model, prompts: list[str], max_new: int, seed: int):
    import torch

    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", add_special_tokens=False, padding=True).to(model.device)
    eot = tok.convert_tokens_to_ids("<turn|>")
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.7,
                             pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot])
    res = []
    n_in = enc["input_ids"].shape[1]
    for row in out:
        new = row[n_in:]
        ids = new.tolist()
        stop = next((i for i, t in enumerate(ids) if t in (tok.eos_token_id, eot)), None)
        gen = ids[:stop] if stop is not None else [t for t in ids if t != tok.pad_token_id]
        res.append({"text": tok.decode(gen, skip_special_tokens=True).strip(), "n_new_tokens": len(gen),
                    "finish": "stop" if stop is not None else "length"})
    return res


def _card_prompt(pert: str, genes: list[str], ctrl32, base32) -> str:
    """The card's build_prompt verbatim (float32 arrays, ``np.argsort(v)[::-1]``: tie order is numpy-defined)."""
    import numpy as np

    from perturb_eval.models import cellgemma as cg

    def top(v, k=1000):
        return " ".join([genes[i] for i in np.argsort(v)[::-1] if v[i] > 0][:k])

    return (f"{cg.PREAMBLE}\n\n{pert}\n\nSource: {top(ctrl32)}\n\nMean Global prediction: {top(base32)}\nTarget: ")


def card(snapshot: str, out: Path, seed: int) -> dict:
    import hashlib

    import numpy as np
    import torch

    from perturb_eval.models import cellgemma as cg

    snap = Path(snapshot)
    controls = json.loads((snap / "controls_sample.json").read_text())["k562"]
    genes = [g.upper() for g in controls["genes"]]
    dec_np = cg.Decoder.load(snap, "k562")
    if genes != dec_np.genes:
        raise SystemExit("released control genes differ from the k562 decoder universe")
    ctrl32 = np.array(controls["cells"][0]["expression"], dtype=np.float32)
    dec_t, mean_deltas = _card_decoder(snapshot, "k562")
    md = {k.upper(): float(v) for k, v in mean_deltas.items()}
    base32 = np.maximum(0.0, ctrl32 + np.array([md[g] for g in genes], dtype=np.float32))
    kg = json.loads((snap / "kg_sentences.json").read_text())
    pert = f"Gene knockdown: {kg['MYC'].strip()}"
    card_body = _card_prompt(pert, genes, ctrl32, base32)
    ctrl = ctrl32.astype(np.float64)
    base = cg.baseline(ctrl, dec_np)
    ours_body = cg.build_prompt(pert, ctrl, base, dec_np)[len(cg.TURN_OPEN):-len(cg.TURN_CLOSE)]
    # prompt agreement: identical text, else the set/position agreement of the two ranked sections
    def sections(body):
        src = body.split("Source: ", 1)[1].split("\n\nMean Global prediction: ")
        return src[0].split(), src[1].split("\nTarget: ")[0].split()
    (cs, cb), (os_, ob) = sections(card_body), sections(ours_body)
    prompt_cmp = {"identical": card_body == ours_body, "source_same_set": set(cs) == set(os_),
                  "source_pos_agree": float(np.mean([a == b for a, b in zip(cs, os_)])) if cs else 1.0,
                  "mgp_same_set": set(cb) == set(ob),
                  "mgp_pos_agree": float(np.mean([a == b for a, b in zip(cb, ob)])) if cb else 1.0,
                  "n_source": len(cs), "n_mgp": len(cb),
                  "n_tied_values_source": int(len(cs) - len(set(np.round(ctrl32[[genes.index(g) for g in cs]], 7))))}
    tok, model = _load(snapshot)
    prompt = f"{cg.TURN_OPEN}{card_body}{cg.TURN_CLOSE}"  # the card's own prompt (official example)
    t0 = time.time()
    g = _generate(tok, model, [prompt], cg.MAX_NEW_TOKENS, seed)[0]
    wall = time.time() - t0
    # card reconstruction, torch float32 exactly as the card, and float64 for the numerical comparison
    gene_to_idx = {x: i for i, x in enumerate(genes)}
    toks = g["text"].split()
    up = [t[1:].upper() for t in toks if t.startswith("+") and t[1:].upper() in gene_to_idx]
    down = [t[1:].upper() for t in toks if t.startswith("-") and t[1:].upper() in gene_to_idx]
    feats, idxs = [], []
    for is_up, gl in ((1.0, up), (0.0, down)):
        for rank, x in enumerate(gl):
            feats.append([is_up, float(rank), float(len(up)), float(len(down))] + [0.0] * 7 + [1.0])
            idxs.append(gene_to_idx[x])
    lfc = {}
    for name, dt, b in (("card_f32", torch.float32, base32), ("card_f64", torch.float64, base)):
        resid = np.zeros(len(genes), dtype=np.float64)
        if feats:
            d = dec_t.to(dt)(torch.tensor(feats, dtype=dt), torch.tensor(np.asarray(b)[idxs], dtype=dt))
            resid[idxs] = d.detach().numpy().astype(np.float64).ravel()  # repeated gene: LAST delta wins (card)
        lfc[name] = np.asarray(b, np.float64) + resid - np.asarray(ctrl32 if dt == torch.float32 else ctrl, np.float64)
    parsed = cg.parse_output(g["text"], dec_np)
    lfc_np = cg.reconstruct(parsed, ctrl, base, dec_np)
    dup = len(up) + len(down) - (len(parsed.up) + len(parsed.down))
    d64 = float(np.max(np.abs(lfc["card_f64"] - lfc_np)))
    d32 = float(np.max(np.abs(lfc["card_f32"] - lfc_np)))
    rec = {"mode": "card", "seed": seed, "prompt_source": "card_build_prompt_verbatim",
           "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "prompt_vs_adapter": prompt_cmp,
           "n_prompt_tokens": len(tok(prompt, add_special_tokens=False)["input_ids"]), "wall_s": round(wall, 1),
           "n_new_tokens": g["n_new_tokens"], "finish": g["finish"], "n_up": len(parsed.up),
           "n_down": len(parsed.down), "n_unknown": parsed.n_unknown, "n_repeats": parsed.n_repeats,
           "n_other": parsed.n_other, "card_f64_vs_numpy_max_abs_lfc_diff": d64,
           "card_f32_vs_numpy_max_abs_lfc_diff": d32, "repeated_genes_in_text": dup,
           "lfc_nonzero_listed": int(len(set(idxs))), "text_head": g["text"][:400], "text": g["text"],
           "parity_pass": (d64 <= 1e-5) if dup == 0 else None,
           "note": ("repeated genes: card keeps the LAST occurrence's delta, the adapter the FIRST place; "
                    "compared only when no gene repeats") if dup else ""}
    out.write_text(json.dumps(rec, indent=1))
    return rec


def prompts(snapshot: str, inp: Path, out: Path, draws: int, batch: int, seed: int) -> dict:
    tok, model = _load(snapshot)
    rows = [json.loads(x) for x in inp.read_text().splitlines() if x.strip()]
    jobs = [(r["id"], d, r["prompt"]) for r in rows for d in range(draws)]
    done = set()
    if out.exists():
        done = {(j["id"], j["draw"]) for j in map(json.loads, out.read_text().splitlines()) if j}
    jobs = [j for j in jobs if (j[0], j[1]) not in done]
    t0 = time.time()
    with open(out, "a") as f:
        for k in range(0, len(jobs), batch):
            chunk = jobs[k:k + batch]
            res = _generate(tok, model, [p for _, _, p in chunk], 8192, seed + k)
            for (i, d, _), r in zip(chunk, res):
                f.write(json.dumps({"id": i, "draw": d, **r}) + "\n")
            f.flush()
            print(f"[cellgemma-hf] {k + len(chunk)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    return {"mode": "prompts", "n": len(jobs), "wall_s": round(time.time() - t0, 1)}


def _atomic_json(path: Path, rec: dict) -> bool:
    """Write once: False if the record already exists (never overwritten)."""
    import os

    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec, sort_keys=True))
    try:
        os.link(tmp, path)  # atomic create-if-absent (a concurrent writer of the same record loses cleanly)
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)
    return True


def record_path(cache: Path, key: str, draw: int, audit: bool) -> Path:
    return cache / ("audit" if audit else "profiles") / key[:2] / f"{key}.d{draw}.json"


def batch_seed(members: list[tuple[str, int, bool]]) -> int:
    import hashlib

    blob = json.dumps(sorted([k, d, bool(a)] for k, d, a in members)).encode()
    return int(hashlib.sha256(b"pe-cellgemma-hf-batch-v1|" + blob).hexdigest()[:8], 16) % (2 ** 31)


def plan_batches(rows: list[dict], batch: int) -> list[list[dict]]:
    """Deterministic batches: rows sorted by (prompt length, key, draw, audit), consecutive chunks."""
    rows = sorted(rows, key=lambda r: (len(r["prompt"]), r["key"], int(r["draw"]), bool(r["audit"])))
    return [rows[k:k + batch] for k in range(0, len(rows), batch)]


def generate(snapshot: str, inp: Path, cache: Path, batch: int, max_new: int, shard: int = 0,
             n_shards: int = 1) -> dict:
    import hashlib
    from datetime import datetime, timezone

    import torch
    import transformers

    rows = [json.loads(x) for x in inp.read_text().splitlines() if x.strip()]
    for r in rows:
        if r.get("engine") != "hf_batch":
            raise SystemExit(f"row {r['key'][:12]} is planned for engine {r.get('engine')!r}, not hf_batch")
    batches = [b for i, b in enumerate(plan_batches(rows, batch)) if i % n_shards == shard]
    todo = [[r for r in b if not record_path(cache, r["key"], int(r["draw"]), bool(r["audit"])).exists()]
            for b in batches]
    todo = [b for b in todo if b]
    n_rows = sum(len(b) for b in todo)
    print(f"[cellgemma-hf-gen] {len(rows)} planned, {n_rows} to generate in {len(todo)} batches "
          f"(shard {shard}/{n_shards})", flush=True)
    if not todo:
        return {"mode": "generate", "n_planned": len(rows), "n_generated": 0, "wall_s": 0.0}
    tok, model = _load(snapshot)
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "device": torch.cuda.get_device_name(0)}
    t0, done, written = time.time(), 0, 0
    for b in todo:
        members = [(r["key"], int(r["draw"]), bool(r["audit"])) for r in b]
        seed = batch_seed(members)
        tb = time.time()
        res = _generate(tok, model, [r["prompt"] for r in b], max_new, seed)
        wall = time.time() - tb
        for r, g in zip(b, res):
            ptoks = len(tok(r["prompt"], add_special_tokens=False)["input_ids"])
            rec = {"schema": "pe-cellgemma-generation-1", "engine": "hf_batch", "key": r["key"],
                   "draw": int(r["draw"]), "audit": bool(r["audit"]), "seed": seed, "batch_size": len(b),
                   "batch_members": [list(m) for m in members], "decoder": r["decoder"], "handle": r["handle"],
                   "text_in": r["text_in"], "notes": r["notes"],
                   "prompt_sha256": hashlib.sha256(r["prompt"].encode()).hexdigest(), "prompt_tokens": ptoks,
                   "completion_tokens": g["n_new_tokens"], "finish_reason": g["finish"], "text": g["text"],
                   "wall_s": round(wall / len(b), 3), "versions": versions,
                   "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
            written += _atomic_json(record_path(cache, r["key"], int(r["draw"]), bool(r["audit"])), rec)
        done += len(b)
        print(f"[cellgemma-hf-gen] {done}/{n_rows} {time.time() - t0:.0f}s", flush=True)
    return {"mode": "generate", "n_planned": len(rows), "n_generated": written, "wall_s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["card", "prompts", "generate"])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inp")
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    a = ap.parse_args(argv)
    if a.mode == "generate":
        from perturb_eval.models import cellgemma as cg  # the key's budget: never a free parameter

        rec = generate(a.snapshot, Path(a.inp), Path(a.out), a.batch, cg.MAX_NEW_TOKENS, a.shard, a.n_shards)
    elif a.mode == "card":
        rec = card(a.snapshot, Path(a.out), a.seed)
    else:
        rec = prompts(a.snapshot, Path(a.inp), Path(a.out), a.draws, a.batch, a.seed)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("text_head", "text")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
