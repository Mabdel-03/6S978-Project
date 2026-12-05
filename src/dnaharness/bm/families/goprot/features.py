"""GPU stage of bm-goprot: ESM3 layer-37 probe features and GO-GPT "initial GO term speculations" for every
unique (sequence, organism) in feature_jobs.jsonl. Runs in R/envs/bm-brp.

ESM3: BioReason-Pro's own encoder class (bioreason2.models.protein_encoder.ESM3Encoder, embedding_layer=37,
bf16 as in ProteinLLMModel), i.e. exactly the (L+2) x 1536 states the model projects. Stored per sequence:
  raw_all_mean   mean over all L+2 positions (BioMirage Fig. 4 / A.2 probe feature)
  raw_body_mean, raw_body_max   over residues only (BioMirage protein_family_probe.py uses mean||max)
  rl_all_mean    the RL checkpoint's protein_projection applied per position, then mean (Z_ESM3)
GO-GPT: gogpt_api.load_predictor("wanglab/gogpt") + predict_go_terms + format_go_output, the calls
BioReason-Pro's predict.py makes (beam 5).

    python -m dnaharness.bm.families.goprot.features --what esm3 gogpt --shard 0/4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.goprot import common as G  # noqa: E402

RL_SNAP = "24b20477670fb27e35e469b9a73197a81f9c53d0"


def load_jobs(shard: str):
    jobs = [json.loads(l) for l in open(G.FAM / "feature_jobs.jsonl") if l.strip()]
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        jobs = jobs[i::n]
    return jobs


def run_esm3(jobs, out: Path, flush_every: int = 500):
    import numpy as np
    import torch
    sys.path.insert(0, str(G.BRP_REPO))
    from bioreason2.models.protein_encoder import create_protein_encoder
    from huggingface_hub import snapshot_download

    done = set()
    parts = sorted(out.parent.glob(out.stem + ".part*.npz"))
    for p in sorted(out.parent.glob("esm3_*.part*.npz")):   # done by any job (shards may overlap)
        done |= set(np.load(p)["ids"].tolist())
    todo, seen = [], set(done)
    for j in jobs:
        k = G.emb_key(j["sequence"])
        if k not in seen:
            seen.add(k)
            todo.append((k, j["sequence"]))
    print(f"[esm3] {len(todo)} sequences to embed ({len(done)} already done)", flush=True)
    if not todo:
        return
    enc = create_protein_encoder("esm3_sm_open_v1", inference_mode=True, embedding_layer=37)
    enc.model = enc.model.to("cuda", dtype=torch.bfloat16)
    ck = snapshot_download("wanglab/bioreason-pro-rl", revision=RL_SNAP, allow_patterns=["protein_projection.pt"])
    proj = torch.nn.Sequential(torch.nn.Linear(1536, 2560), torch.nn.GELU(), torch.nn.Linear(2560, 2560))
    proj.load_state_dict(torch.load(f"{ck}/protein_projection.pt", map_location="cpu"), strict=True)
    proj = proj.to("cuda", dtype=torch.bfloat16).eval()
    buf = {k: [] for k in ("ids", "raw_all_mean", "raw_body_mean", "raw_body_max", "rl_all_mean")}
    t0, part = time.time(), len(parts)

    def flush():
        nonlocal part, buf
        if not buf["ids"]:
            return
        np.savez(out.parent / f"{out.stem}.part{part:03d}.npz", ids=np.array(buf["ids"]),
                 **{k: np.stack(v).astype(np.float32) for k, v in buf.items() if k != "ids"})
        part += 1
        buf = {k: [] for k in buf}

    for n, (k, seq) in enumerate(todo, 1):
        with torch.no_grad():
            h = enc.encode_sequences([seq], [0], 1)[0]           # (L+2, 1536) bf16
            assert h.shape[0] == len(seq) + 2, (h.shape, len(seq))
            z = proj(h.to(torch.bfloat16))
            hf = h.float()
            buf["ids"].append(k)
            buf["raw_all_mean"].append(hf.mean(0).cpu().numpy())
            buf["raw_body_mean"].append(hf[1:-1].mean(0).cpu().numpy())
            buf["raw_body_max"].append(hf[1:-1].max(0).values.cpu().numpy())
            buf["rl_all_mean"].append(z.float().mean(0).cpu().numpy())
        if n % flush_every == 0:
            flush()
            print(f"[esm3] {n}/{len(todo)}  {n / (time.time() - t0):.1f} seq/s", flush=True)
    flush()
    print(f"[esm3] done {len(todo)} in {(time.time() - t0) / 60:.1f} min", flush=True)


def _protein_cache(m, protein_embeddings, protein_mask):
    """Per-layer protein keys/values of GO-GPT. The protein stream never attends to GO positions (its
    attention mask is False there), so its states are the same at every decoding step; GO-GPT's
    generate_beam_search recomputes the whole 12-layer protein stream (1,024 tokens x beams) per step.
    Computing it once is the same arithmetic, ~10x faster."""
    import torch
    import torch.nn.functional as F
    C = m.config.n_embd
    ps = m.protein_projection(protein_embeddings)
    B, T, _ = ps.shape
    cache = []
    pmask = protein_mask.bool().view(B, 1, 1, T)
    for block in m.transformer.h:
        at = block.attn
        x = block.ln_1_protein(ps)
        q, k, v = at.protein_qkv(x).split(C, dim=2)
        H = at.n_head
        q = q.view(B, T, H, C // H).transpose(1, 2)
        k = k.view(B, T, H, C // H).transpose(1, 2)
        v = v.view(B, T, H, C // H).transpose(1, 2)
        cache.append((k, v))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=pmask, is_causal=False)
        o = o.transpose(1, 2).contiguous().view(B, T, C)
        if at.use_gated_attention:
            o = o * torch.sigmoid(at.protein_gate_proj(x))
        ps = ps + at.protein_proj(o)
        ps = ps + block.mlp_protein(block.ln_2_protein(ps))
    return cache


def _go_logits(m, cache, go_tokens, go_mask, organism_id, protein_mask):
    """GOGPT.forward's GO stream (last-position logits) against cached protein keys/values."""
    import torch
    import torch.nn.functional as F
    C = m.config.n_embd
    b, t = go_tokens.shape
    pos = torch.arange(0, t, device=go_tokens.device).unsqueeze(0).expand(b, -1)
    g = m.transformer.wte(go_tokens) + m.transformer.wpe(pos)
    if organism_id is not None:
        g = g + m.organism_embedding(organism_id).unsqueeze(1).expand(-1, t, -1)
    Tp = cache[0][0].shape[2]
    amask = torch.ones((b, 1, t, Tp + t), dtype=torch.bool, device=g.device)
    amask[:, :, :, :Tp] = protein_mask.bool().unsqueeze(1).unsqueeze(1)
    amask[:, :, :, Tp:] = torch.tril(torch.ones(t, t, device=g.device)).bool().view(1, 1, t, t)
    amask[:, :, :, Tp:] &= go_mask.unsqueeze(1).unsqueeze(1)
    valid = go_mask.view(b, 1, t, 1)
    for block, (pk, pv) in zip(m.transformer.h, cache):
        at = block.attn
        H = at.n_head
        x = block.ln_1_go(g)
        q, k, v = at.go_qkv(x).split(C, dim=2)
        q = q.view(b, t, H, C // H).transpose(1, 2) * valid.to(q.dtype)
        k = k.view(b, t, H, C // H).transpose(1, 2) * valid.to(q.dtype)
        v = v.view(b, t, H, C // H).transpose(1, 2) * valid.to(q.dtype)
        o = F.scaled_dot_product_attention(q, torch.cat([pk, k], 2), torch.cat([pv, v], 2), attn_mask=amask,
                                           is_causal=False)
        o = o * go_mask.unsqueeze(1).unsqueeze(-1).to(o.dtype)
        o = o.transpose(1, 2).contiguous().view(b, t, C)
        if at.use_gated_attention:
            o = o * torch.sigmoid(at.go_gate_proj(x))
        o = o * go_mask.unsqueeze(-1).to(o.dtype)
        g = g + at.go_proj(o)
        g = g + block.mlp_go(block.ln_2_go(g))
    g = m.transformer.ln_f_go(g)
    return m.lm_head(g[:, [-1], :])


def fast_beam_search(m, protein_mask, go_tokens, max_new_tokens, beam_size, length_penalty, organism_id,
                     protein_embeddings):
    """GOGPT.generate_beam_search line for line, with the per-step forward replaced by _go_logits over a
    protein cache computed once."""
    import torch
    import torch.nn.functional as F
    batch_size = go_tokens.size(0)
    device = go_tokens.device
    vocab_size = m.config.vocab_size
    pad_token_id = 0
    end_token_ids = [m.config.mf_end_token_id if hasattr(m.config, 'mf_end_token_id') else 2,
                     m.config.bp_end_token_id if hasattr(m.config, 'bp_end_token_id') else 4,
                     m.config.cc_end_token_id if hasattr(m.config, 'cc_end_token_id') else 6]
    cache = _protein_cache(m, protein_embeddings, protein_mask)
    cache = [(k.repeat_interleave(beam_size, 0), v.repeat_interleave(beam_size, 0)) for k, v in cache]
    pm = protein_mask.repeat_interleave(beam_size, dim=0)
    org = organism_id.repeat_interleave(beam_size, dim=0) if organism_id is not None else None
    beam_sequences = go_tokens.repeat_interleave(beam_size, dim=0)
    go_mask = torch.ones_like(beam_sequences, dtype=torch.bool)
    beam_scores = torch.zeros(batch_size * beam_size, device=device)
    beam_scores[1::beam_size] = float('-inf')
    finished_beams = torch.zeros(batch_size * beam_size, dtype=torch.bool, device=device)
    best_completed = [None] * batch_size
    best_completed_scores = [float('-inf')] * batch_size
    for step in range(max_new_tokens):
        logits = _go_logits(m, cache, beam_sequences, go_mask, org, pm)
        log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
        log_probs[finished_beams] = float('-inf')
        log_probs[finished_beams, pad_token_id] = 0.0
        next_scores = (beam_scores.unsqueeze(1) + log_probs).view(batch_size, beam_size * vocab_size)
        top_scores, top_indices = torch.topk(next_scores, beam_size, dim=1)
        beam_indices = top_indices // vocab_size
        token_indices = top_indices % vocab_size
        batch_offsets = torch.arange(batch_size, device=device).unsqueeze(1) * beam_size
        gidx = (batch_offsets + beam_indices).view(-1)
        new_sequences = beam_sequences[gidx]
        new_go_mask = go_mask[gidx]
        new_tokens = token_indices.view(-1, 1)
        beam_sequences = torch.cat([new_sequences, new_tokens], dim=1)
        beam_scores = top_scores.view(-1)
        new_finished = torch.zeros(batch_size * beam_size, dtype=torch.bool, device=device)
        for e in end_token_ids:
            new_finished = new_finished | (new_tokens.squeeze(-1) == e)
        old_finished = finished_beams[gidx]
        finished_beams = old_finished | new_finished
        go_mask = torch.cat([new_go_mask, (~finished_beams).unsqueeze(1)], dim=1)
        current_length = beam_sequences.size(1)
        nf, of = new_finished.tolist(), old_finished.tolist()
        for bb in range(batch_size):
            for kk in range(beam_size):
                idx = bb * beam_size + kk
                if nf[idx] and not of[idx]:
                    sl = current_length - 1
                    ns = beam_scores[idx].item() / (sl ** length_penalty)
                    if ns > best_completed_scores[bb]:
                        best_completed_scores[bb] = ns
                        best_completed[bb] = beam_sequences[idx].clone()
        if all(bc is not None for bc in best_completed):
            can_improve = False
            for bb in range(batch_size):
                em = ~finished_beams[bb * beam_size:(bb + 1) * beam_size]
                if em.any():
                    best_active = beam_scores[bb * beam_size:(bb + 1) * beam_size][em].max().item()
                    mfl = current_length + (max_new_tokens - step - 1)
                    if best_active / (mfl ** length_penalty) > best_completed_scores[bb]:
                        can_improve = True
                        break
            if not can_improve:
                break
        if finished_beams.all():
            break
    results = []
    for bb in range(batch_size):
        if best_completed[bb] is not None:
            results.append(best_completed[bb])
        else:
            es = beam_scores[bb * beam_size:(bb + 1) * beam_size]
            results.append(beam_sequences[bb * beam_size + es.argmax().item()])
    max_len = max(s.size(0) for s in results)
    out = []
    for s in results:
        if s.size(0) < max_len:
            s = torch.cat([s, torch.full((max_len - s.size(0),), pad_token_id, device=device, dtype=s.dtype)])
        out.append(s)
    return torch.stack(out, 0)


def predict_batched(pred, jobs, max_new_tokens=300, beam_size=5, length_penalty=0.3, fast=True):
    """GOGPTPredictor.predict for several proteins at once (same beam search, same defaults)."""
    import torch
    with torch.no_grad():
        ins = [pred._preprocess(j["sequence"], j["organism"]) for j in jobs]
        tok = torch.cat([x["protein_tokens"] for x in ins])
        msk = torch.cat([x["protein_mask"] for x in ins])
        org = torch.cat([x["organism_id"] for x in ins])
        m = pred.model
        out = m.esm(input_ids=tok, attention_mask=msk,
                    output_hidden_states=m.config.protein_layer_index != -1)
        if m.config.protein_layer_index != -1:
            li = m.config.protein_layer_index
            hs = out.hidden_states
            emb = hs[li if li >= 0 else len(hs) + li]
        else:
            emb = out.last_hidden_state
        emb = emb * msk.to(emb.dtype).unsqueeze(-1)
        res = [{} for _ in jobs]
        for aspect, key in (("MF", "mf_start_token_id"), ("BP", "bp_start_token_id"), ("CC", "cc_start_token_id")):
            go = torch.full((len(jobs), 1), pred.tokenizer_info[key], device=tok.device, dtype=torch.long)
            if fast:
                gen = fast_beam_search(m, msk, go, max_new_tokens, beam_size, length_penalty, org, emb)
            else:
                gen = m.generate_beam_search(protein_tokens=tok, protein_mask=msk, go_tokens=go,
                                             max_new_tokens=max_new_tokens, beam_size=beam_size,
                                             length_penalty=length_penalty, organism_id=org, protein_embeddings=emb)
            for b in range(len(jobs)):
                res[b][aspect] = pred._decode_tokens(gen[b:b + 1], aspect)
    return res


def _done_keys(d: Path):
    done = {}
    for f in sorted(d.glob("gogpt_*.jsonl")):
        for l in open(f):
            try:
                r = json.loads(l)
                if "error" not in r:
                    done[r["key"]] = r
            except Exception:
                pass
    return done


def run_gogpt_claim(jobs, out: Path, batch: int = 16, reverse: bool = False):
    """Cooperative batched GO-GPT: any number of workers (jobs or overlap steps) share the job list by
    claiming each key with an O_EXCL file under gogpt/claims/ before computing it."""
    import os
    sys.path.insert(0, str(G.BRP_REPO))
    sys.path.insert(0, str(G.BRP_REPO / "gogpt" / "src"))
    from gogpt_api import load_predictor, format_go_output
    cdir = out.parent / "claims"
    cdir.mkdir(exist_ok=True)
    done = set(_done_keys(out.parent))
    order = [(G.seq_key(j["sequence"], j["organism"]), j) for j in jobs]
    seen, todo = set(done), []
    for k, j in (reversed(order) if reverse else order):
        if k not in seen:
            seen.add(k)
            todo.append((k, j))
    print(f"[gogpt-claim] {len(todo)} candidates ({len(done)} done elsewhere)", flush=True)
    pred = load_predictor(cache_dir=None)
    t0, n, i = time.time(), 0, 0
    with open(out, "a") as fh:
        while i < len(todo):
            chunk = []
            while i < len(todo) and len(chunk) < batch:
                k, j = todo[i]
                i += 1
                try:
                    os.close(os.open(str(cdir / k), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                    chunk.append((k, j))
                except FileExistsError:
                    pass
            if not chunk:
                break
            try:
                res = predict_batched(pred, [j for _, j in chunk])
            except Exception as e:
                print(f"[gogpt-claim] batch failed: {e}", flush=True)
                res = [None] * len(chunk)
            for (k, j), p in zip(chunk, res):
                rec = ({"key": k, "terms": p, "text": format_go_output(p), "mode": "batched"} if p is not None
                       else {"key": k, "terms": {}, "text": "", "error": "failed", "mode": "batched"})
                fh.write(json.dumps(rec) + "\n")
                if p is None:
                    try:
                        os.remove(cdir / k)
                    except OSError:
                        pass
            fh.flush()
            n += len(chunk)
            print(f"[gogpt-claim] {n} done by this worker, {i}/{len(todo)} scanned, "
                  f"{n / (time.time() - t0):.2f} prot/s", flush=True)


def compare_batched(n: int = 48, batch: int = 16):
    """Agreement of the batched beam search with the exact per-protein results already on disk."""
    sys.path.insert(0, str(G.BRP_REPO))
    sys.path.insert(0, str(G.BRP_REPO / "gogpt" / "src"))
    from gogpt_api import load_predictor
    done = {k: r for k, r in _done_keys(G.FAM / "gogpt").items() if r.get("mode") == "exact"}
    jobs = {G.seq_key(j["sequence"], j["organism"]): j for j in load_jobs("")}
    keys = [k for k in done if k in jobs][:n]
    pred = load_predictor(cache_dir=None)
    t0 = time.time()
    same, tot, jac = 0, 0, []
    for b in range(0, len(keys), batch):
        ks = keys[b:b + batch]
        res = predict_batched(pred, [jobs[k] for k in ks], fast=True)
        for k, p in zip(ks, res):
            for asp in ("MF", "BP", "CC"):
                a, e = set(p.get(asp, [])), set(done[k]["terms"].get(asp, []))
                tot += 1
                same += a == e
                jac.append(len(a & e) / len(a | e) if a | e else 1.0)
    dt = time.time() - t0
    print(f"[compare] {len(keys)} proteins: identical aspect sets {same}/{tot}, mean Jaccard "
          f"{sum(jac) / max(len(jac), 1):.4f}; batched {len(keys) / dt:.2f} prot/s", flush=True)


def run_gogpt(jobs, out: Path, batch: int = 8):
    import torch
    sys.path.insert(0, str(G.BRP_REPO))
    sys.path.insert(0, str(G.BRP_REPO / "gogpt" / "src"))
    from gogpt_api import load_predictor, predict_go_terms, format_go_output

    done = set()
    for f in sorted(out.parent.glob("gogpt_*.jsonl")):   # done by any job (shards may overlap)
        for l in open(f):
            try:
                d = json.loads(l)
                if "error" not in d:
                    done.add(d["key"])
            except Exception:
                pass
    todo, seen = [], set(done)
    for j in jobs:
        k = G.seq_key(j["sequence"], j["organism"])
        if k not in seen:
            seen.add(k)
            todo.append((k, j))
    print(f"[gogpt] {len(todo)} (sequence, organism) to predict ({len(done)} done)", flush=True)
    if not todo:
        return
    pred = load_predictor(cache_dir=None)
    t0 = time.time()
    # Eval proteins (their GO-GPT text goes into BioReason-Pro's prompt): the exact per-protein call of
    # predict.py. Probe-pool proteins (features only): the same beam search batched over proteins, with
    # the ESM2 states computed once and shared by the three aspects.
    exact = [x for x in todo if x[1].get("tag") != "pool"]
    pool = [x for x in todo if x[1].get("tag") == "pool"]
    n = 0
    with open(out, "a") as fh:
        for k, j in exact:
            try:
                p = predict_go_terms(pred, j["sequence"], j["organism"])
                rec = {"key": k, "terms": p, "text": format_go_output(p), "mode": "exact"}
            except Exception as e:  # BioReason-Pro's pipeline writes "" on failure; keep the reason
                rec = {"key": k, "terms": {}, "text": "", "error": str(e)[:300], "mode": "exact"}
            fh.write(json.dumps(rec) + "\n")
            n += 1
            if n % 50 == 0:
                fh.flush()
                print(f"[gogpt] {n}/{len(todo)}  {n / (time.time() - t0):.2f} prot/s (exact)", flush=True)
        for i in range(0, len(pool), batch):
            chunk = pool[i:i + batch]
            try:
                res = predict_batched(pred, [j for _, j in chunk])
            except Exception as e:
                print(f"[gogpt] batch failed ({e}); falling back to per-protein", flush=True)
                res = []
                for _, j in chunk:
                    try:
                        res.append(predict_go_terms(pred, j["sequence"], j["organism"]))
                    except Exception:
                        res.append(None)
            for (k, j), p in zip(chunk, res):
                rec = ({"key": k, "terms": p, "text": format_go_output(p), "mode": "batched"} if p is not None
                       else {"key": k, "terms": {}, "text": "", "error": "failed", "mode": "batched"})
                fh.write(json.dumps(rec) + "\n")
            n += len(chunk)
            fh.flush()
            if (i // batch) % 10 == 0:
                print(f"[gogpt] {n}/{len(todo)}  {n / (time.time() - t0):.2f} prot/s (batched)", flush=True)
    del pred
    torch.cuda.empty_cache()
    print(f"[gogpt] done {len(todo)} in {(time.time() - t0) / 60:.1f} min", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", default=["esm3", "gogpt"])
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tags", nargs="*", default=None, help="only jobs with these tags (proteome/holdout/pair/pool)")
    ap.add_argument("--out_tag", default="", help="suffix that keeps concurrent jobs' files apart")
    ap.add_argument("--claim", action="store_true", help="cooperative batched GO-GPT (claims)")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--sample", type=int, default=0, help="seeded random subset of the (filtered) jobs")
    ap.add_argument("--compare", type=int, default=0, help="only compare batched vs exact on N proteins")
    a = ap.parse_args(argv)
    if a.compare:
        compare_batched(a.compare, a.batch)
        return
    jobs = load_jobs(a.shard)
    if a.tags:
        jobs = [j for j in jobs if j.get("tag") in set(a.tags)]
    if a.sample:
        import random
        jobs = sorted(jobs, key=lambda j: G.seq_key(j["sequence"], j["organism"]))
        jobs = random.Random(G.SEED).sample(jobs, min(a.sample, len(jobs)))
    if a.limit:
        jobs = jobs[:a.limit]
    tag = (a.shard.replace("/", "of") if a.shard else "all") + (f"_{a.out_tag}" if a.out_tag else "")
    (G.EMB).mkdir(parents=True, exist_ok=True)
    (G.FAM / "gogpt").mkdir(parents=True, exist_ok=True)
    # GO-GPT first for the eval jobs (they gate the Harbor tasks); jobs are ordered eval-first.
    if "gogpt" in a.what:
        if a.claim:
            run_gogpt_claim(jobs, G.FAM / "gogpt" / f"gogpt_{tag}.jsonl", batch=a.batch, reverse=a.reverse)
        else:
            run_gogpt(jobs, G.FAM / "gogpt" / f"gogpt_{tag}.jsonl")
    if "esm3" in a.what:
        run_esm3(jobs, G.EMB / f"esm3_{tag}.npz")


if __name__ == "__main__":
    main()
