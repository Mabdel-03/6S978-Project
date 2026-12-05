"""Native-arm runner for BioReason-Pro (wanglab/bioreason-pro-{rl,sft}) over bm-goprot Harbor tasks.

Runs inside R/envs/bm-brp. The prompt is built ONLY from the task's environment/inputs.json
(organism, interpro, gogpt text) plus the payload behind the protein handle (the sequence ESM3 encodes),
with BioReason-Pro's own predict.py pieces: _build_chat_messages (CAFA5 reasoning template, with context
when InterPro or GO-GPT text is present, otherwise the plain template), the chat template with
enable_thinking=True, PLProcessor, _truncate_and_left_pad_batch and ProteinLLMModel.generate (ESM3 layer 37
-> protein_projection spliced at the protein pad tokens, cached GO-graph embedding, vLLM greedy decoding).
Generation settings follow BioMirage's runner (input_use/models/bioreason_pro/runner.py): temperature 0,
top_p 0.95, max_new_tokens 2000.

    python -m dnaharness.bm.models.bioreason_pro --model_type rl \
        --dataset R/datasets/bm-goprot/wt R/datasets/bm-goprot/shuf_esm3 --shard 0/2

answers.jsonl: answer = the full generation (BioMirage parses GO ids from the whole response).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dnaharness.bm.runner import AnswerWriter, iter_tasks, out_dir_for  # noqa: E402

BRP = Path(__file__).resolve().parents[4] / "third_party" / "bio-posttrain" / "BioReason-Pro"
SNAP = {"rl": "24b20477670fb27e35e469b9a73197a81f9c53d0", "sft": "b77bd65fdc3c3e95224dc977cc4d4480fdbf8f2b"}
REPO_ID = {"rl": "wanglab/bioreason-pro-rl", "sft": "wanglab/bioreason-pro-sft"}


def load_model(model_type: str, gpu_mem: float):
    sys.path.insert(0, str(BRP))
    sys.path.insert(0, str(BRP / "gogpt" / "src"))
    import predict as P  # BioReason-Pro inference pipeline
    from huggingface_hub import snapshot_download
    ckpt = snapshot_download(REPO_ID[model_type], revision=SNAP[model_type])
    from bioreason2.models.protein_vllm import ProteinLLMModel
    model = ProteinLLMModel(
        ckpt_dir=ckpt, go_obo_path=P.GO_OBO_PATH, precomputed_embeddings_path=None,
        max_length_protein=P.GEN_DEFAULTS["max_length_protein"], max_length_text=P.GEN_DEFAULTS["max_model_len"],
        max_model_len=P.GEN_DEFAULTS["max_model_len"], gpu_memory_utilization=gpu_mem,
        max_num_seqs=P.GEN_DEFAULTS["max_num_seqs"], text_model_finetune=False, protein_model_finetune=False,
        go_model_finetune=False, **P.MODEL_ARCH)
    return P, model, ckpt


def generate_batch(P, model, batch, args):
    """predict.run_bioreason_stage's inner loop for one batch of (organism, interpro, gogpt, sequence)."""
    import torch
    prompts, sequences, aspects = [], [], []
    for b in batch:
        messages = P._build_chat_messages(b["organism"], b["interpro"], b["gogpt"])
        prompts.append(model.text_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                                enable_thinking=True))
        sequences.append(b["sequence"])
        aspects.append("all")
    orig = model.text_tokenizer.padding_side
    model.text_tokenizer.padding_side = "left"
    processed = model.processor(text=prompts, batch_protein_sequences=[[s] for s in sequences],
                                batch_go_aspects=aspects, max_length_text=model.max_length_text,
                                max_length_protein=model.max_length_protein, return_tensors="pt")
    model.text_tokenizer.padding_side = orig
    ids = processed.get("input_ids").to(P.DEVICE)
    am = processed.get("attention_mask").to(P.DEVICE)
    ids, am = P._truncate_and_left_pad_batch(ids, am, model.text_tokenizer, P.DEVICE)
    with torch.inference_mode():
        outs = model.generate(input_ids=ids, attention_mask=am, protein_sequences=sequences,
                              batch_idx_map=list(range(len(batch))), go_aspects=aspects,
                              structure_coords=processed.get("structure_coords"), temperature=0.0, top_p=0.95,
                              max_new_tokens=args.max_new_tokens, repetition_penalty=1.0, stop=P.STOP_TOKENS)
    return [outs[i] if i < len(outs) else "" for i in range(len(batch))]


def run_safely(P, model, rows, a, name):
    """generate_batch with OOM recovery: free the cache and split the batch in halves; an item that fails
    on its own returns None."""
    import gc
    import torch
    try:
        return generate_batch(P, model, rows, a)
    except Exception as e:
        msg = str(e).split("\n")[0][:200]
        # A failure inside vLLM's generate leaves the batch's requests in the engine; later calls would
        # then carry them along (and fail again). Abort every unfinished request first.
        try:
            eng = model.text_model.llm_engine
            ids = []
            for sch in eng.scheduler:
                for q in (sch.waiting, sch.running, sch.swapped):
                    ids += [sg.request_id for sg in list(q)]
            for rid in ids:
                eng.abort_request(rid)
            if ids:
                print(f"[{name}]   aborted {len(ids)} leftover vLLM requests", flush=True)
        except Exception as e2:
            print(f"[{name}]   could not abort leftover requests: {e2}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        if len(rows) == 1:
            print(f"[{name}]   item failed: {msg}", flush=True)
            return [None]
        print(f"[{name}] batch of {len(rows)} failed ({msg}); splitting", flush=True)
        h = len(rows) // 2
        return run_safely(P, model, rows[:h], a, name) + run_safely(P, model, rows[h:], a, name)


def _done_in(out: Path):
    """task names already answered in any answers*.jsonl of this condition (shards + claim workers)."""
    import json
    done = set()
    for p in out.glob("answers*.jsonl"):
        for l in open(p):
            try:
                r = json.loads(l)
                if r.get("answer"):
                    done.add(r["task_name"])
            except Exception:
                pass
    return done


def task_row(t):
    inp = t.inputs
    h = inp["protein"]
    return {"organism": inp.get("organism", ""), "interpro": inp.get("interpro", "") or "",
            "gogpt": inp.get("gogpt", "") or "", "sequence": t.payload[h]["sequence"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=["rl", "sft"], default="rl")
    ap.add_argument("--dataset", nargs="+", required=True, help="condition dirs under R/datasets/bm-goprot")
    ap.add_argument("--run_family", default="goprot",
                    help="bm_runs subdirectory for the answers (e.g. goprot-oodfam keeps a side study apart)")
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=2000)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--claim", action="store_true",
                    help="cooperative mode: any number of workers share each condition by claiming task names")
    ap.add_argument("--exclude_shard", default="", help="i/n: leave this name-sorted shard to a fixed-shard job")
    ap.add_argument("--subset_order", default="",
                    help="e.g. 'family+go_not,holdout,proteome': run every --dataset on the first group, then the next")
    ap.add_argument("--subsets", nargs="*", default=None,
                    help="only tasks whose index row lists one of these subsets (scheduling only; read from "
                         "_meta/index.jsonl, never shown to the model)")
    a = ap.parse_args(argv)
    # Optional host-side override (lets queued jobs pick up a tuned batch size without resubmission).
    ov = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978")) / "bm" / "goprot" / "runner_overrides.json"
    if ov.exists() and not os.environ.get("BRP_NO_OVERRIDES"):
        import json as _json
        for k, v in _json.loads(ov.read_text()).get(a.model_type, {}).items():
            setattr(a, k, v)
        print(f"[runner] overrides from {ov}: batch_size={a.batch_size} gmu={a.gpu_memory_utilization}", flush=True)
    # Optional host-side scheduling override: conditions listed in `priority` run first (in that order).
    if ov.exists():
        import json as _json
        _ov = _json.loads(ov.read_text())
        pr = (_ov.get(a.model_type) or {}).get("priority") or _ov.get("priority", [])
        if pr:
            # conditions named in the priority list but not passed on the command line are added (same parent)
            have = {Path(d).name for d in a.dataset}
            parent = Path(a.dataset[0]).parent
            a.dataset += [str(parent / c) for c in pr if c not in have and (parent / c).is_dir()]
            rank = {c: i for i, c in enumerate(pr)}
            a.dataset = sorted(a.dataset, key=lambda d: rank.get(Path(d).name, len(pr)))
            print(f"[runner] condition order: {[Path(d).name for d in a.dataset]}", flush=True)
    name = f"bioreason-pro-{a.model_type}"
    P, model, ckpt = load_model(a.model_type, a.gpu_memory_utilization)
    # condition-major; within a condition the subset groups in order, then everything left (None = no filter)
    groups = ([g.split("+") for g in a.subset_order.split(",")] + [None]) if a.subset_order else [a.subsets]
    for d, grp in [(d, g) for d in a.dataset for g in groups]:
        a.subsets = grp
        d = Path(d)
        cond = d.name
        out = out_dir_for(a.run_family, name, cond)
        if a.claim:
            fn = f"answers.w{os.environ.get('SLURM_JOB_ID', os.getpid())}.jsonl"
        else:
            fn = "answers.jsonl" if not a.shard else f"answers.s{a.shard.replace('/', 'of')}.jsonl"
        w = AnswerWriter(out / fn)
        done_any = set(w.done) | _done_in(out)
        tasks = list(iter_tasks(d, skip=done_any, limit=a.limit, shard=a.shard))
        if a.subsets:
            import json as _json
            keep = set()
            for l in open(d.parent / "_meta" / "index.jsonl"):
                r = _json.loads(l)
                if r.get("condition") == cond and set(r.get("subsets") or []) & set(a.subsets):
                    keep.add(r["task_name"])
            tasks = [t for t in tasks if t.name in keep]
        if a.exclude_shard:
            xi, xn = (int(x) for x in a.exclude_shard.split("/"))
            names = sorted(p.name for p in d.iterdir() if (p / "environment" / "inputs.json").exists())
            excl = set(names[xi::xn])
            tasks = [t for t in tasks if t.name not in excl]
        # Long sequences together keeps the per-batch ESM3/prefill padding small.
        tasks.sort(key=lambda t: len(task_row(t)["sequence"]))
        print(f"[{name}] {cond} {a.subsets or ''}: {len(tasks)} tasks to run ({len(w.done)} done) -> {out / fn}",
              flush=True)
        t0, n_empty, n_written = time.time(), 0, 0
        cdir = out / "claims"
        cdir.mkdir(parents=True, exist_ok=True)
        i = 0
        while i < len(tasks):
            if a.claim:
                batch = []
                while i < len(tasks) and len(batch) < a.batch_size:
                    t = tasks[i]
                    i += 1
                    try:
                        os.close(os.open(str(cdir / t.name), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                        batch.append(t)
                    except FileExistsError:
                        pass
                if not batch:
                    break
            else:
                batch = tasks[i:i + a.batch_size]
                i += a.batch_size
            rows = [task_row(t) for t in batch]
            outs = run_safely(P, model, rows, a, name)
            import torch
            torch.cuda.empty_cache()
            for t, r, o in zip(batch, rows, outs):
                if o is None:          # failed (e.g. OOM even alone): not written, so a resumed run retries it
                    n_empty += 1
                    try:
                        os.remove(cdir / t.name)
                    except OSError:
                        pass
                    continue
                n_written += 1
                w.write(t.name, answer=o, raw=o, meta={"model": REPO_ID[a.model_type], "revision": SNAP[a.model_type],
                                                       "condition": cond, "len": len(r["sequence"]),
                                                       "has_interpro": bool(r["interpro"]),
                                                       "has_gogpt": bool(r["gogpt"])})
            done = min(i, len(tasks))
            el = time.time() - t0
            print(f"[{name}] {cond}: {done}/{len(tasks)}  {n_written / max(el, 1e-9):.2f} rows/s  "
                  f"written={n_written} empty={n_empty}", flush=True)
        w.close()
    print(f"[{name}] all done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    main()
