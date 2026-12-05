"""Native arm for Prot2Text-V2 (xiao-fei/Prot2Text-V2-11B-Instruct-hf) over bm-prot2text Harbor tasks.

The prompt, tokenisation, batching and generation settings are BioMirage's own driver
(third_party/bio-mirage/input_use/models/prot2text_driver: common.py + generate.py), imported unmodified:
released system message, "Protein name: {name} ; Taxon: {taxon} ; Sequence embeddings: " + one placeholder per
ESM token, beam search with 4 beams, up to 1,024 new tokens, batches of <= 12 prompts / 14,000 prompt tokens,
longest-first. The prompt is built ONLY from the task's environment/inputs.json (protein_name, taxon, protein
handle) and the handle's payload (the amino-acid string the ESM2 encoder reads).

Run inside R/envs/bm-prot2text with R/bm/prot2text/env.sh sourced (INPUT_USE_RESULTS_DIR, INPUT_USE_CHECKPOINTS,
HF_HOME, HF_HUB_OFFLINE):

    python -m dnaharness.bm.models.prot2text_v2 --dataset R/datasets/bm-prot2text/wt [more condition dirs] \
        [--shard i/n] [--limit N]

Writes R/bm_runs/prot2text/prot2text-v2/<condition>/answers.jsonl (or answers.shard-i-of-n.jsonl with --shard;
merge with --merge).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from dnaharness.bm.runner import AnswerWriter, iter_tasks, out_dir_for

MODEL = "prot2text-v2"
FAMILY = "prot2text"
DRIVER = Path(os.environ.get("BM_DRIVER") or Path(__file__).resolve().parents[4] / "third_party" / "bio-mirage"
              / "input_use" / "models" / "prot2text_driver")


def _driver():
    sys.path.insert(0, str(DRIVER))
    import common as C  # noqa: E402  (bio-mirage prot2text_driver/common.py)
    import generate as G  # noqa: E402
    return C, G


def task_fields(t):
    """(name, taxon, sequence) the released loader would feed, from agent-visible inputs + payload only."""
    inp = t.inputs
    h = inp["protein"]
    seq = t.payload[h]["sequence"]
    return inp["protein_name"], inp["taxon"], seq


def out_path(cond: str, shard: str, tag: str = "") -> Path:
    d = out_dir_for(FAMILY, MODEL, cond)
    if tag:
        return d / f"answers.{tag}.jsonl"
    if shard:
        i, n = shard.split("/")
        return d / f"answers.shard-{i}-of-{n}.jsonl"
    return d / "answers.jsonl"


def merge(cond_dirs):
    """Merge answers.<tag|shard>.jsonl into answers.jsonl (dedup by task_name, keep first)."""
    for d in cond_dirs:
        d = out_dir_for(FAMILY, MODEL, Path(d).name)
        seen, rows = set(), []
        parts = sorted(p for p in Path(d).glob("answers.*.jsonl") if p.name != "answers.jsonl")
        for p in [d / "answers.jsonl"] + parts:
            if not p.exists():
                continue
            for line in open(p):
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["task_name"] not in seen:
                    seen.add(r["task_name"])
                    rows.append(line if line.endswith("\n") else line + "\n")
        tmp = d / "answers.jsonl.tmp"
        with open(tmp, "w") as fh:
            fh.writelines(rows)
        os.replace(tmp, d / "answers.jsonl")
        for p in parts:
            p.unlink()
        print(f"{d.name}: {len(rows)} answers", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", required=True, help="condition dirs under R/datasets/bm-prot2text")
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--token-budget", type=int, default=14000)
    ap.add_argument("--max-new-tokens", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--template", default="llama31")
    ap.add_argument("--merge", action="store_true", help="only merge shard files and exit")
    ap.add_argument("--tag", default="", help="write answers.<tag>.jsonl (several workers on the same conditions)")
    ap.add_argument("--reverse", action="store_true",
                    help="2nd worker: shortest-first within each condition (or last chunk first with --chunked)")
    ap.add_argument("--chunked", type=int, default=0,
                    help="order work by a seeded random permutation of proteins in chunks of N proteins (all "
                         "conditions of a chunk together, longest-first inside it), so any completed prefix is a "
                         "random protein subset with every condition")
    ap.add_argument("--sync-every", type=int, default=0,
                    help="every N batches re-read all answers*.jsonl and skip tasks another worker finished")
    a = ap.parse_args(argv)
    if a.merge:
        merge(a.dataset)
        return

    import torch
    C, G = _driver()

    # collect work over all requested conditions first (so the model loads once)
    work = []
    writers = {}
    for d in a.dataset:
        cond = Path(d).name
        w = AnswerWriter(out_path(cond, a.shard, a.tag))
        # every shard file of this condition counts as done
        for p in glob.glob(str(out_dir_for(FAMILY, MODEL, cond) / "answers*.jsonl")):
            for line in open(p):
                try:
                    w.done.add(json.loads(line)["task_name"])
                except Exception:
                    pass
        writers[cond] = w
        n0 = len(work)
        for t in iter_tasks(d, skip=w.done, limit=a.limit, shard=a.shard):
            name, taxon, seq = task_fields(t)
            work.append({"cond": cond, "task": t.name, "name": name, "taxon": taxon, "seq": seq})
        print(f"{cond}: {len(work) - n0} to do ({len(w.done)} done)", flush=True)
    if not work:
        print("nothing to do")
        return

    torch.manual_seed(C.GEN_SEED)
    torch.cuda.manual_seed_all(C.GEN_SEED)
    esm_tok, llama_tok = C.load_tokenizers(a.template)
    esm_pad_id = esm_tok.pad_token_id
    t0 = time.time()
    model = G.load_model()
    print(f"model loaded in {time.time() - t0:.0f}s; {torch.cuda.get_device_name(0)}", flush=True)
    gen_kwargs = dict(C.GEN_KWARGS)
    if a.max_new_tokens:
        gen_kwargs["max_new_tokens"] = a.max_new_tokens

    for r in work:
        seq = r["seq"][:C.OFFICIAL_MAX_SEQ]          # dataset.py: N-terminal truncation at 1,021 residues
        p, s = C.tokenize_request(esm_tok, llama_tok, r["name"], r["taxon"], seq)
        r["prompt_ids"], r["prot_ids"], r["request_id"] = p, s, r["task"]
        r["prompt_sha"] = hashlib.sha256(p.numpy().tobytes()).hexdigest()[:16]
    # conditions in the order given (so early conditions finish first); longest-first within a condition
    order = {Path(d).name: i for i, d in enumerate(a.dataset)}
    if a.chunked:
        # host-side ordering only (the prompt is still built from inputs.json + payload)
        import random
        item = {}
        with open(Path(a.dataset[0]).parent / "_meta" / "index.jsonl") as fh:
            for line in fh:
                d = json.loads(line)
                item[d["task_name"]] = d["item_id"]
        prots = sorted({item[r["task"]] for r in work})
        random.Random(20261126).shuffle(prots)
        chunk = {pid: i // a.chunked for i, pid in enumerate(prots)}
        nch = max(chunk.values()) + 1
        for r in work:
            c = chunk[item[r["task"]]]
            r["chunk"] = nch - 1 - c if a.reverse else c
        work.sort(key=lambda r: (r["chunk"], -r["prompt_ids"].numel(), r["task"]))
    else:
        sgn = 1 if a.reverse else -1
        work.sort(key=lambda r: (order[r["cond"]], sgn * r["prompt_ids"].numel(), r["task"]))
    batches, cur, cur_tok = [], [], 0
    for r in work:
        L = r["prompt_ids"].numel()
        brk = bool(cur) and ((cur[0].get("chunk") != r.get("chunk")) if a.chunked else (cur[0]["cond"] != r["cond"]))
        if cur and (len(cur) >= a.batch_size or cur_tok + L > a.token_budget or brk):
            batches.append(cur)
            cur, cur_tok = [], 0
        cur.append(r)
        cur_tok += L
    if cur:
        batches.append(cur)

    meta_common = {"model": C.MODEL_ID, "model_revision": C.MODEL_REV, "gen_kwargs": gen_kwargs,
                   "template": a.template, "device": torch.cuda.get_device_name(0),
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    for cond in writers:
        od = out_dir_for(FAMILY, MODEL, cond)
        (od / f"run_manifest{'.' + a.shard.replace('/', '-') if a.shard else ''}.json").write_text(
            json.dumps({**meta_common, "versions": C.versions(), "batch_size": a.batch_size,
                        "token_budget": a.token_budget}, indent=1))

    def others_done():
        d = set()
        for cond in writers:
            for p in glob.glob(str(out_dir_for(FAMILY, MODEL, cond) / "answers*.jsonl")):
                if Path(p) == writers[cond].path:
                    continue
                for line in open(p):
                    try:
                        d.add(json.loads(line)["task_name"])
                    except Exception:
                        pass
        return d

    n_done, t0, skipped = 0, time.time(), 0
    od_set = set()
    for bi, batch in enumerate(batches):
        tb = time.time()
        if a.sync_every and bi % a.sync_every == 0:
            od_set = others_done()
        if od_set:
            before = len(batch)
            batch = [b for b in batch if b["task"] not in od_set]
            skipped += before - len(batch)
            if not batch:
                continue
        try:
            res = G.generate_batch(model, llama_tok, batch, esm_pad_id, gen_kwargs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"OOM on batch of {len(batch)}; retrying one at a time", flush=True)
            res = []
            for b in batch:
                res += G.generate_batch(model, llama_tok, [b], esm_pad_id, gen_kwargs)
        by_id = {b["request_id"]: b for b in batch}
        for g in res:
            b = by_id[g["request_id"]]
            writers[b["cond"]].write(b["task"], answer=g["generation"], raw=g["generation"],
                                     meta={k: g[k] for k in ("n_new_tokens", "ended_with_eos", "prompt_len",
                                                             "protein_len", "prompt_sha", "batch_size")})
        n_done += len(res)
        if bi % 10 == 0 or bi == len(batches) - 1:
            el = time.time() - t0
            print(f"batch {bi + 1}/{len(batches)} n={len(batch)} maxlen={batch[0]['prompt_ids'].numel()} "
                  f"{time.time() - tb:.1f}s | {n_done}/{len(work)} done ({skipped} skipped), {el / 60:.1f} min, "
                  f"{el / n_done:.2f} s/gen, "
                  f"mem {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB", flush=True)
    for w in writers.values():
        w.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
