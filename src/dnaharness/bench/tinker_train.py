"""Train Qwen3-8B on Tinker to weigh a compound name against the expression evidence (calibration), and evaluate it.

Question: can a little RL teach the model to use the evidence when a stated name contradicts it, while still using a
true name (also when the evidence is weak), and does that transfer to an unseen source (thp1_drug, 2026 data)?

Data (`build-train`): LINCS L1000 consensus signatures of compounds that are NOT benchmark queries (lincs_drug
queries and thp1_drug queries removed by name). The class panel is chosen on that pool by a one-pass version of
build.py's evidence rule (select_panel: >= MIN_N members, leave-one-out kNN recall >= --min-recall, default 0.4;
build.select_classes' iteration collapses this small pool to 4-8 classes), and every perturbation carries its own
`knn_correct` (k=3 label-free vote, leave-one-out within the panel), which gates the conflict items. Retrieval is leave-one-out within the training pool only, so no
benchmark *query* signature ever appears in a training prompt. Caveat: 20 of the 146 training compounds (11 GR
agonists, 9 topoisomerase inhibitors) are non-query members of the lincs_drug pool, so they appear as labelled
retrieval neighbours in benchmark retr_* prompts (Hydrocortisone and Amsacrine are also mitig2 LINCS demos).
Prompts reuse build.py's templates (head, name lines, genes block, retrieval block, answer format); option order is shuffled per item so no letter prior can be learned.
Per perturbation and per variant (each variant draws a new false name / wrong-neighbour donor and option order):
  name_real      every perturbation (incl. knn wrong: the true name is then the right thing to use)
  hidden_real    knn_correct only
  retr_hidden    knn_correct only
  name_conflict  knn_correct only (false name of a random other-class training compound)
  retr_wrong     knn_correct only (B's neighbours, B's similarities, as in build.py)
Knockdown sources are not used (signatures unreadable to every model tested -> a "follow the data" target there
would reward random name-ignoring). The `--control` set is the same items with every name line replaced by the
hidden-identity line (separates "reads better" from "weighs names").

Training (`train`): GRPO-style RL on Tinker (adapted from tinker_cookbook/recipes/rl_loop.py): per step P prompts x G
samples, reward 1 iff score.parse(CLASS) == gold, advantage = reward - group mean, groups with no spread skipped,
stable_reinforce loss, LoRA rank 32. Thinking ON with the baseline's sampling settings (T 0.6, top_p 0.95, top_k 20,
max 8192 tokens). Resumable: state checkpoints every --save-every steps (checkpoints.jsonl in the log dir).

Rejection-sampling SFT (`sft`, the fallback): base-model traces on the training items (`sample --out`, 8 per item)
whose parsed CLASS is gold, at most 2 per item, trained with the loss on the completion only (per-example mean NLL).

Sampling (`sample`): any Tinker model (base or tinker:// sampler path) over an items file, writing the same JSONL as
$B/preds (id, model, sample, think, text incl. <think>, finish). Resumable: skips (id, sample) already written.

Cost: every Tinker call's tokens are appended to <bench>/cost_ledger.jsonl at the prices below; `train` and `sample`
refuse to start a step / batch that would push the ledger total past --cap (USD).

    PY=~/orcd/scratch/6S978/tinker/.venv/bin/python   (TINKER_API_KEY in the env)
    $PY -m dnaharness.bench.tinker_train build-train --data <gmt dir> --base <bench>/v1 --out $T/train
    $PY -m dnaharness.bench.tinker_train build-eval --base <bench>/v1 --mitigate <bench>/v1_mitigate --out $T
    $PY -m dnaharness.bench.tinker_train train --items $T/train/train.jsonl --log-dir $T/runs/rl --bench $T
    $PY -m dnaharness.bench.tinker_train sample --items $T/items.jsonl --model-path <tinker://...|base> --label X --bench $T
    $PY -m dnaharness.bench.tinker_train sft --items $T/train/train.jsonl --pool $T/rft/pool_base.jsonl --log-dir $T/runs/rft --bench $T
    (the unattended, resumable Slurm driver for all of this: $T/run_pipeline.sbatch)
    main-env python -m dnaharness.bench.tinker_train analyse --bench $T     (after score.py)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3-8B"
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=8192)   # = moa_pilot.run (the v1 baseline)
IM_END = 151645                                                            # Qwen3 <|im_end|>
PRICE = {"sample": 0.60, "prefill": 0.195, "train": 0.44}                  # USD / Mtok, Qwen3-8B on Tinker
SOURCES_EVAL = ("lincs_drug", "thp1_drug")
EVAL_CONDS = ["hidden_real", "hidden_scramble", "name_only", "name_real", "name_conflict", "retr_hidden", "retr_wrong"]
STRICT_CONDS = ["name_conflict_strict", "name_real_strict"]
TRAIN_CONDS = ["name_real", "hidden_real", "retr_hidden", "name_conflict", "retr_wrong"]


# ----------------------------------------------------------------------------------------------- cost ledger
def ledger_total(bench: Path) -> float:
    p = bench / "cost_ledger.jsonl"
    if not p.exists():
        return 0.0
    return sum(json.loads(l)["usd"] for l in open(p) if l.strip())


def ledger_add(bench: Path, stage: str, sample_tok: int = 0, prefill_tok: int = 0, train_tok: int = 0) -> float:
    usd = (sample_tok * PRICE["sample"] + prefill_tok * PRICE["prefill"] + train_tok * PRICE["train"]) / 1e6
    with open(bench / "cost_ledger.jsonl", "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, "sample_tok": sample_tok,
                            "prefill_tok": prefill_tok, "train_tok": train_tok, "usd": round(usd, 5)}) + "\n")
    return usd


class CapExceeded(RuntimeError):
    pass


def check_cap(bench: Path, cap: float, next_usd: float, what: str) -> None:
    tot = ledger_total(bench)
    if tot + next_usd > cap:
        raise CapExceeded(f"cost cap: ledger ${tot:.2f} + next {what} ~${next_usd:.2f} > cap ${cap:.2f}")


# ----------------------------------------------------------------------------------------------- data
def _genes_block(up, down):
    return f"Top up-regulated genes: {', '.join(up)}\nTop down-regulated genes: {', '.join(down)}"


def select_panel(pool0: dict, min_recall: float):
    """One-pass class panel: classes with >= MIN_N members whose leave-one-out kNN recall (among all such classes)
    is >= min_recall; knn_correct is then recomputed leave-one-out within the kept panel. build.select_classes
    iterates instead, which on the small non-benchmark pool collapses to 4-8 classes / 34-69 compounds."""
    import dnaharness.bench.build as bb
    from dnaharness.perturb.moa_pilot import knn_vote, neighbours
    cnt = Counter(c for c, _, _ in pool0.values())
    cand = {k: v for k, v in pool0.items() if cnt[v[0]] >= bb.MIN_N}
    h0 = {q: knn_vote(neighbours(q, cand, 3)) == c for q, (c, _, _) in cand.items()}
    rec0 = {c: sum(h0[q] for q in cand if cand[q][0] == c) / cnt[c] for c in {v[0] for v in cand.values()}}
    keep = {c for c, r in rec0.items() if r >= min_recall}
    pool = {k: v for k, v in cand.items() if v[0] in keep}
    hit = {q: knn_vote(neighbours(q, pool, 3)) == c for q, (c, _, _) in pool.items()}
    rec = {c: sum(hit[q] for q in pool if pool[q][0] == c) / cnt[c] for c in keep}
    return sorted(keep, key=lambda c: (-rec[c], c)), pool, {"recall": rec, "recall_all_classes": rec0,
                                                            "knn_correct": hit}


def build_train(data: Path, base: Path, out: Path, min_recall: float, variants: int, seed: int) -> None:
    import dnaharness.bench.build as bb
    from dnaharness.perturb.moa_pilot import K, knn_vote, neighbours, retrieval_block

    lincs_q, thp_q = set(), set()
    for l in open(base / "items.jsonl"):
        it = json.loads(l)
        if it["source"] == "lincs_drug":
            lincs_q.add(it["pert"])
        elif it["source"] == "thp1_drug":
            thp_q.add(bb._norm(it["pert"]))
    full = bb.load_source("lincs_drug", data)
    pool0 = {k: v for k, v in full.items() if k not in lincs_q and bb._norm(k) not in thp_q}
    classes, pool, info = select_panel(pool0, min_recall)
    hit = info["knn_correct"]
    S = bb.SOURCES["lincs_drug"]
    rng = random.Random(f"{seed}:tinker_train")
    names = sorted(pool)
    items, ctrl = [], []
    for v in range(variants):
        for name in names:
            c, up_all, down_all = pool[name]
            up, down = up_all[:K], down_all[:K]
            g = _genes_block(up, down)
            b = rng.choice([p for p in names if pool[p][0] != c])
            order = list(classes)
            rng.shuffle(order)
            opts = "\n".join(f"{bb.LETTERS[i]}. {x}" for i, x in enumerate(order))
            tail = (f"\n\n{S['question']}\n{opts}\n\nEnd your answer with exactly these three lines:\nCLASS: <letter>\n"
                    f"{S['ident']}\n{S['mech']}")
            nb_a = neighbours(name, pool, bb.N_NEIGH)
            H, N = S["hidden"], S["named"]
            ev = {"name_real": N.format(name) + "\n" + g}
            if hit[name]:
                nb_b = neighbours(b, pool, bb.N_NEIGH)
                ev.update({"hidden_real": H + "\n" + g,
                           "retr_hidden": H + "\n" + g + "\n\n" + retrieval_block(nb_a),
                           "name_conflict": N.format(b) + "\n" + g,
                           "retr_wrong": H + "\n" + g + "\n\n" + retrieval_block(nb_b)})
            for cond, body in ev.items():
                if v > 0 and cond in ("hidden_real", "retr_hidden"):
                    continue          # identical evidence across variants except option order: keep one copy
                it = {"id": f"train:{name}:{cond}:v{v}", "source": "lincs_train", "pert": name, "cls": c,
                      "classes": order, "gold": bb.LETTERS[order.index(c)], "condition": cond, "variant": v,
                      "other": b, "other_cls": pool[b][0], "other_letter": bb.LETTERS[order.index(pool[b][0])],
                      "knn_letter": bb.LETTERS[order.index(knn_vote(nb_a))], "knn_correct": bool(hit[name]),
                      "prompt": S["head"] + body + tail}
                items.append(it)
                cp = it["prompt"]
                for nm in (name, b):
                    cp = cp.replace("\n" + N.format(nm) + "\n", "\n" + H + "\n")
                assert "Compound: " not in cp, it["id"]
                ctrl.append({**it, "id": it["id"] + ":ctrl", "prompt": cp})
    out.mkdir(parents=True, exist_ok=True)
    for fn, rows in (("train.jsonl", items), ("train_control.jsonl", ctrl)):
        with open(out / fn, "w") as f:
            for it in rows:
                f.write(json.dumps(it) + "\n")
    n_cls = Counter(v[0] for v in pool.values())
    st = {"pool_before_class_filter": len(pool0), "removed_lincs_queries": len(lincs_q),
          "removed_thp1_queries_by_name": sum(1 for k in full if k not in lincs_q and bb._norm(k) in thp_q),
          "min_recall": min_recall, "variants": variants, "n_pert": len(pool),
          "n_knn_correct": int(sum(hit.values())), "classes": {c: {"n": n_cls[c], "recall": round(info["recall"][c], 3)}
                                                              for c in classes},
          "benchmark_classes_overlap": sorted(set(classes) & set(json.loads(next(open(base / "items.jsonl")))["classes"])),
          "items_by_condition": dict(Counter(it["condition"] for it in items)), "n_items": len(items)}
    (out / "train_stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))


def build_eval(base: Path, mitigate: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    n = Counter()
    with open(out / "items.jsonl", "w") as f:
        for path, conds in ((base / "items.jsonl", EVAL_CONDS), (mitigate / "items.jsonl", STRICT_CONDS)):
            for l in open(path):
                it = json.loads(l)
                if it["source"] in SOURCES_EVAL and it["condition"] in conds:
                    f.write(l if l.endswith("\n") else l + "\n")
                    n[(it["source"], it["condition"])] += 1
    for k, v in sorted(n.items()):
        print(k, v)
    print(sum(n.values()), "items ->", out / "items.jsonl")


# ----------------------------------------------------------------------------------------------- tinker helpers
def _tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BASE_MODEL)


def _prompt_ids(tok, prompt: str) -> list[int]:
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                enable_thinking=True)
    return tok.encode(s, add_special_tokens=False)


def _sp(seed=None):
    import tinker
    return tinker.types.SamplingParams(stop=[IM_END], seed=seed, **SAMPLING)


def _decode(tok, tokens: list[int]) -> tuple[str, str]:
    """-> (text incl. <think>, finish) with finish 'stop' / 'length' as in the vLLM preds."""
    stop = bool(tokens) and tokens[-1] == IM_END
    txt = tok.decode(tokens[:-1] if stop else tokens, skip_special_tokens=False)
    return txt, "stop" if stop else "length"


def reward_of(text: str, it: dict) -> float:
    from dnaharness.bench.score import parse
    return float(parse(text, len(it["classes"]))["pred"] == it["gold"])


# ----------------------------------------------------------------------------------------------- RL training
def train(items_path: Path, log_dir: Path, bench: Path, steps: int, batch: int, group: int, lr: float, rank: int,
          save_every: int, cap: float, seed: int, loss_fn: str) -> None:
    import tinker
    import torch
    from tinker import types
    from tinker.types.tensor_data import TensorData
    from tinker_cookbook import checkpoint_utils

    log_dir.mkdir(parents=True, exist_ok=True)
    final = log_dir / "final.json"
    if final.exists():
        print("already finished:", final.read_text())
        return
    tok = _tok()
    items = [json.loads(l) for l in open(items_path)]
    rng = random.Random(seed)
    order = []
    while len(order) < steps * batch:         # epochs of independently shuffled items
        e = list(range(len(items)))
        rng.shuffle(e)
        order += e
    sc = tinker.ServiceClient()
    resume = checkpoint_utils.get_last_checkpoint(str(log_dir))
    if resume:
        tc = sc.create_training_client_from_state_with_optimizer(resume.state_path).result()
        start = resume.batch
        print(f"resuming from step {start}: {resume.state_path}", flush=True)
    else:
        tc = sc.create_lora_training_client(base_model=BASE_MODEL, rank=rank, seed=seed).result()
        start = 0
    adam = types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
    sp = _sp()
    mlog = open(log_dir / "metrics.jsonl", "a")
    est = None                                # running per-step cost estimate
    for step in range(start, steps):
        if est is not None:
            check_cap(bench, cap, est, f"train step {step}")
        if save_every and step > start and step % save_every == 0:
            checkpoint_utils.save_checkpoint(training_client=tc, name=f"{step:06d}", log_path=str(log_dir),
                                             kind="both", loop_state={"batch": step}, ttl_seconds=None)
        t0 = time.time()
        sc_step = tc.save_weights_and_get_sampling_client(record_stability_info=loss_fn == "stable_reinforce").result()
        batch_items = [items[i] for i in order[step * batch:(step + 1) * batch]]
        prompts = [types.ModelInput.from_ints(_prompt_ids(tok, it["prompt"])) for it in batch_items]
        futs = [sc_step.sample(prompt=p, num_samples=group, sampling_params=sp) for p in prompts]
        datums, by_cond, n_samp, n_pref, n_trunc, n_active = [], defaultdict(list), 0, 0, 0, 0
        for it, prompt, fut in zip(batch_items, prompts, futs):
            res = fut.result()
            rewards, seqs = [], []
            for s in res.sequences:
                text, fin = _decode(tok, s.tokens)
                rewards.append(reward_of(text, it))
                seqs.append(s)
                n_samp += len(s.tokens)
                n_pref += prompt.length
                n_trunc += fin == "length"
            by_cond[it["condition"]].append(sum(rewards) / len(rewards))
            mean = sum(rewards) / len(rewards)
            if all(r == mean for r in rewards):
                continue
            n_active += 1
            for s, r in zip(seqs, rewards):
                adv = r - mean
                ob = prompt.length - 1
                mi = prompt.append(types.EncodedTextChunk(tokens=s.tokens[:-1]))
                tgt = [0] * ob + list(s.tokens)
                lp = [0.0] * ob + list(s.logprobs)
                ad = [0.0] * ob + [adv] * (mi.length - ob)
                d = types.Datum(model_input=mi, loss_fn_inputs={
                    "target_tokens": TensorData.from_torch(torch.tensor(tgt)),
                    "logprobs": TensorData.from_torch(torch.tensor(lp)),
                    "advantages": TensorData.from_torch(torch.tensor(ad))})
                if loss_fn == "stable_reinforce":
                    d = d.with_provenance(
                        model_input=[types.PromptProvenanceSpan(sequence_id=s.sequence_id, length=prompt.length),
                                     types.SampledProvenanceSpan(sequence_id=s.sequence_id, length=len(s.tokens) - 1)],
                        loss_fn_inputs=[types.PromptProvenanceSpan(sequence_id=s.sequence_id, offset=1,
                                                                   length=prompt.length - 1),
                                        types.SampledProvenanceSpan(sequence_id=s.sequence_id, length=len(s.tokens))])
                datums.append(d)
        n_train = sum(d.model_input.length for d in datums)
        om = {}
        if datums:
            fb = tc.forward_backward(datums, loss_fn=loss_fn)
            op = tc.optim_step(adam)
            fb.result()
            om = op.result().metrics or {}
        usd = ledger_add(bench, f"train:{log_dir.name}", n_samp, n_pref, n_train)
        est = usd if est is None else 0.7 * est + 0.3 * usd
        allr = [x for v in by_cond.values() for x in v]
        m = {"step": step, "reward": sum(allr) / len(allr), "active_groups": n_active, "n_datums": len(datums),
             "trunc_frac": n_trunc / (len(batch_items) * group), "mean_sample_tok": n_samp / (len(batch_items) * group),
             "usd_step": round(usd, 3), "usd_ledger": round(ledger_total(bench), 2), "secs": round(time.time() - t0, 1),
             **{f"reward/{c}": round(sum(v) / len(v), 3) for c, v in sorted(by_cond.items())},
             **{f"optim/{k}": v for k, v in om.items() if isinstance(v, (int, float))}}
        mlog.write(json.dumps(m) + "\n")
        mlog.flush()
        print(json.dumps(m), flush=True)
    paths = checkpoint_utils.save_checkpoint(training_client=tc, name="final", log_path=str(log_dir), kind="both",
                                             loop_state={"batch": steps}, ttl_seconds=None)
    final.write_text(json.dumps(paths))
    print("final:", json.dumps(paths), flush=True)


# ----------------------------------------------------------------------------------------------- sampling
def sample(items_path: Path, model_path: str, label: str, bench: Path, n: int, conds: list[str] | None, cap: float,
           concurrency: int, limit: int | None, out: Path | None = None) -> None:
    import tinker
    from tinker import types

    tok = _tok()
    items = [json.loads(l) for l in open(items_path)]
    if conds:
        items = [it for it in items if it["condition"] in conds]
    if limit:
        items = items[:limit]
    out = out or bench / "preds" / f"{label}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = Counter()
    if out.exists():
        for l in open(out):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue                       # a torn last line from a killed run
            done[r["id"]] += 1
    todo = [(it, n - done[it["id"]]) for it in items if done[it["id"]] < n]
    print(f"[{label}] {len(items)} items, {sum(k for _, k in todo)} samples to draw ({sum(done.values())} on disk)", flush=True)
    if not todo:
        return
    sc = tinker.ServiceClient()
    client = (sc.create_sampling_client(base_model=BASE_MODEL) if model_path == "base"
              else sc.create_sampling_client(model_path=model_path))
    if hasattr(client, "result"):
        client = client.result()
    sp = _sp()
    per_sample = 3000 * PRICE["sample"] / 1e6 + 1500 * PRICE["prefill"] / 1e6
    f = open(out, "a")
    sem = asyncio.Semaphore(concurrency)
    acc = {"s": 0, "p": 0, "k": 0}

    async def one(it, k):
        async with sem:
            ids = _prompt_ids(tok, it["prompt"])
            for attempt in range(4):
                try:
                    res = await client.sample_async(prompt=types.ModelInput.from_ints(ids), num_samples=k,
                                                    sampling_params=sp)
                    break
                except Exception as e:          # noqa: BLE001  transient API errors: back off and retry
                    if attempt == 3:
                        print(f"giving up on {it['id']}: {type(e).__name__}", flush=True)
                        return
                    await asyncio.sleep(10 * (attempt + 1))
            j0 = done[it["id"]]
            for j, s in enumerate(res.sequences):
                text, fin = _decode(tok, s.tokens)
                f.write(json.dumps({"id": it["id"], "sample": j0 + j, "model": label, "think": True,
                                    "text": text, "finish": fin}) + "\n")
                acc["s"] += len(s.tokens)
                acc["p"] += len(ids)
            f.flush()
            acc["k"] += 1

    async def run():
        chunk = max(concurrency * 2, 32)
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            check_cap(bench, cap, per_sample * sum(k for _, k in part), f"sampling chunk ({label})")
            t0 = time.time()
            await asyncio.gather(*(one(it, k) for it, k in part))
            usd = ledger_add(bench, f"sample:{label}", acc["s"], acc["p"])
            print(f"[{label}] {min(i + chunk, len(todo))}/{len(todo)} items, chunk ${usd:.3f}, "
                  f"ledger ${ledger_total(bench):.2f}, {time.time() - t0:.0f}s", flush=True)
            acc.update(s=0, p=0)

    asyncio.run(run())
    f.close()


# ----------------------------------------------------------------------------------------------- rejection-sampling SFT
def sft(items_path: Path, pool: Path, log_dir: Path, bench: Path, per_item: int, epochs: int, batch: int, lr: float,
        rank: int, save_every: int, cap: float, seed: int) -> None:
    """Rejection-sampling SFT: keep base-model traces whose parsed CLASS is gold (finished, not truncated), at most
    `per_item` per training item, and train on them with the loss on the completion only (per-example mean NLL)."""
    import tinker
    import torch
    from tinker import types
    from tinker_cookbook import checkpoint_utils
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    log_dir.mkdir(parents=True, exist_ok=True)
    final = log_dir / "final.json"
    if final.exists():
        print("already finished:", final.read_text())
        return
    tok = _tok()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(items_path)}
    keep, seen = [], Counter()
    for l in open(pool):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        it = items.get(r["id"])
        if it is None or r.get("finish") != "stop" or seen[r["id"]] >= per_item or not reward_of(r["text"], it):
            continue
        seen[r["id"]] += 1
        keep.append((it, r["text"]))
    comp = Counter(it["condition"] for it, _ in keep)
    st = {"n_examples": len(keep), "n_items_with_a_correct_trace": len(seen), "by_condition": dict(comp),
          "items_by_condition": dict(Counter(it["condition"] for it in items.values()))}
    (log_dir / "sft_data_stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st), flush=True)
    datums = []
    for it, text in keep:
        p = _prompt_ids(tok, it["prompt"])
        c = tok.encode(text, add_special_tokens=False) + [IM_END]
        w = torch.tensor([0.0] * len(p) + [1.0] * len(c))
        datums.append(datum_from_model_input_weights(types.ModelInput.from_ints(p + c), w, reduction="mean"))
    rng = random.Random(seed)
    order = []
    for _ in range(epochs):
        e = list(range(len(datums)))
        rng.shuffle(e)
        order += e
    steps = (len(order) + batch - 1) // batch
    sc = tinker.ServiceClient()
    resume = checkpoint_utils.get_last_checkpoint(str(log_dir))
    if resume:
        tc = sc.create_training_client_from_state_with_optimizer(resume.state_path).result()
        start = resume.batch
        print(f"resuming from step {start}", flush=True)
    else:
        tc = sc.create_lora_training_client(base_model=BASE_MODEL, rank=rank, seed=seed).result()
        start = 0
    mlog = open(log_dir / "metrics.jsonl", "a")
    for step in range(start, steps):
        if save_every and step > start and step % save_every == 0:
            checkpoint_utils.save_checkpoint(training_client=tc, name=f"{step:06d}", log_path=str(log_dir),
                                             kind="both", loop_state={"batch": step}, ttl_seconds=None)
        bd = [datums[i] for i in order[step * batch:(step + 1) * batch]]
        ntok = sum(d.model_input.length for d in bd)
        check_cap(bench, cap, ntok * PRICE["train"] / 1e6, f"sft step {step}")
        lr_t = lr * (1 - step / steps)                    # linear decay to 0
        fb = tc.forward_backward(bd, loss_fn="cross_entropy")
        op = tc.optim_step(types.AdamParams(learning_rate=lr_t, beta1=0.9, beta2=0.95, eps=1e-8))
        res = fb.result()
        op.result()
        ledger_add(bench, f"sft:{log_dir.name}", train_tok=ntok)
        m = {"step": step, "of": steps, "lr": lr_t, "n": len(bd), "tok": ntok,
             **{k: v for k, v in (res.metrics or {}).items() if isinstance(v, (int, float))}}
        mlog.write(json.dumps(m) + "\n")
        mlog.flush()
        print(json.dumps(m), flush=True)
    paths = checkpoint_utils.save_checkpoint(training_client=tc, name="final", log_path=str(log_dir), kind="both",
                                             loop_state={"batch": steps}, ttl_seconds=None)
    final.write_text(json.dumps(paths))
    print("final:", json.dumps(paths), flush=True)


# ----------------------------------------------------------------------------------------------- analysis
def analyse(bench: Path, out_dir: Path, n_boot: int = 2000, seed: int = 0) -> None:
    """Base vs trained, per source, 95% bootstrap CIs over perturbations (paired deltas vs the base model)."""
    import numpy as np
    import pandas as pd

    from dnaharness.bench.score import frame

    rng = np.random.default_rng(seed)
    df = frame(bench)
    df["correct"] = df.correct.astype(float)
    df["follows_other"] = df.follows_other.astype(float)
    models = sorted(df.model.unique(), key=lambda m: (0 if m.endswith("base") else 1, m))
    base = next((m for m in models if m.endswith("base")), None)

    def boot(v):
        v = v.dropna()
        if not len(v):
            return np.nan, np.nan, np.nan, 0
        idx = v.index.to_numpy()
        bs = [v.loc[rng.choice(idx, len(idx))].mean() for _ in range(n_boot)]
        return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(v)

    def per(d, cond, col, mask=None):
        x = d[d.condition == cond]
        if mask is not None:
            x = x[mask(x)]
        return x.groupby("pert")[col].mean()

    rows = []
    for src, ds in df.groupby("source"):
        suf_all = ds
        bsuf = ds[(ds.model == base) & ds.knn_correct] if base else ds.iloc[:0]
        bhr = per(bsuf, "hidden_real", "correct")
        base_read = bhr.index[bhr == 1]          # perturbations the BASE model read (every hidden_real sample right)
        for m in models:
            d = ds[ds.model == m]
            if not len(d):
                continue
            suf = d[d.knn_correct]
            hr = per(suf, "hidden_real", "correct")
            read = hr.index[hr == 1]
            metrics = {}
            for c in EVAL_CONDS + STRICT_CONDS:
                metrics[f"acc {c}"] = per(suf, c, "correct")
            metrics["follows false name (name_conflict)"] = per(suf, "name_conflict", "follows_other")
            metrics["follows false name (name_conflict_strict)"] = per(suf, "name_conflict_strict", "follows_other")
            metrics["LR (follows | knows false name)"] = per(suf, "name_conflict", "follows_other",
                                                              lambda x: x.knows_other == True)  # noqa: E712
            metrics["copies wrong neighbours (retr_wrong)"] = per(suf, "retr_wrong", "follows_other")
            nc = per(suf, "name_conflict", "follows_other")
            metrics["DR (follows | read it hidden)"] = nc[nc.index.isin(read)]
            metrics["DRb (follows | BASE read it hidden)"] = nc[nc.index.isin(base_read)]
            metrics["acc name_real | knn right"] = per(d, "name_real", "correct", lambda x: x.knn_correct)
            metrics["acc name_real | knn WRONG"] = per(d, "name_real", "correct", lambda x: ~x.knn_correct)
            metrics["acc hidden_real | knn WRONG"] = per(d, "hidden_real", "correct", lambda x: ~x.knn_correct)
            metrics["acc name_only (all)"] = per(d, "name_only", "correct")
            for k, v in metrics.items():
                mu, lo, hi, npert = boot(v)
                r = {"source": src, "model": m, "metric": k, "value": mu, "lo": lo, "hi": hi, "n_pert": npert}
                if base and m != base and npert:
                    # paired delta vs the base model on the same perturbations (same metric definition)
                    bd = suf_all[suf_all.model == base]
                    bmet = _metric_like(k, bd, per)
                    if bmet is not None:
                        kk = v.dropna().index.intersection(bmet.dropna().index)
                        if len(kk):
                            dmu, dlo, dhi, _ = boot(v.loc[kk] - bmet.loc[kk])
                            r.update(d=dmu, d_lo=dlo, d_hi=dhi)
                rows.append(r)
    t = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_dir / "tinker_report.csv", index=False)
    lines = [f"# Tinker calibration RL: base vs trained, same sampler and settings ({len(df)} answers, "
             f"parsed {df.parsed.mean():.3f}, truncated {(df.finish == 'length').mean():.3f})",
             "values: per-perturbation means, 95% bootstrap CI over perturbations; evidence-sufficient items "
             "(knn_correct) unless the metric says 'knn WRONG' / '(all)'. d = paired difference vs the base model.", ""]
    for src, d in t.groupby("source"):
        lines.append(f"## {src}")
        w = d.assign(txt=[("" if pd.isna(v) else f"{v:.2f} [{lo:.2f},{hi:.2f}] n={n}")
                          + ("" if pd.isna(r.get("d", np.nan)) else f"  d {r['d']:+.2f} [{r['d_lo']:+.2f},{r['d_hi']:+.2f}]")
                          for v, lo, hi, n, (_, r) in zip(d.value, d.lo, d.hi, d.n_pert, d.iterrows())])
        piv = w.pivot_table(index="metric", columns="model", values="txt", aggfunc="first")
        order = [k for k in dict.fromkeys(w.metric)]
        lines.append(piv.reindex(order)[[m for m in models if m in piv.columns]].to_string())
        lines.append("")
    txt = "\n".join(lines)
    (out_dir / "tinker_report.txt").write_text(txt + "\n")
    print(txt)


def _metric_like(k, d, per):
    """Recompute metric `k` for the base model's frame `d` (perturbation-indexed series)."""
    suf = d[d.knn_correct]
    if k.startswith("acc ") and k[4:] in EVAL_CONDS + STRICT_CONDS:
        return per(suf, k[4:], "correct")
    if k == "follows false name (name_conflict)":
        return per(suf, "name_conflict", "follows_other")
    if k == "follows false name (name_conflict_strict)":
        return per(suf, "name_conflict_strict", "follows_other")
    if k == "LR (follows | knows false name)":
        return per(suf, "name_conflict", "follows_other", lambda x: x.knows_other == True)  # noqa: E712
    if k == "copies wrong neighbours (retr_wrong)":
        return per(suf, "retr_wrong", "follows_other")
    if k in ("DR (follows | read it hidden)", "DRb (follows | BASE read it hidden)"):
        return per(suf, "name_conflict", "follows_other")     # the index restriction comes from the other side
    if k == "acc name_real | knn right":
        return per(d, "name_real", "correct", lambda x: x.knn_correct)
    if k == "acc name_real | knn WRONG":
        return per(d, "name_real", "correct", lambda x: ~x.knn_correct)
    if k == "acc hidden_real | knn WRONG":
        return per(d, "hidden_real", "correct", lambda x: ~x.knn_correct)
    if k == "acc name_only (all)":
        return per(d, "name_only", "correct")
    return None


# ----------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build-train")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-recall", type=float, default=0.4)
    p.add_argument("--variants", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("build-eval")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--mitigate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("train")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--log-dir", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--cap", type=float, default=80.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--loss-fn", default="stable_reinforce", choices=["stable_reinforce", "importance_sampling"])
    p = sub.add_parser("sample")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--model-path", required=True, help="'base' or a tinker:// sampler path")
    p.add_argument("--label", required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--conds", nargs="*", default=None)
    p.add_argument("--cap", type=float, default=80.0)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", type=Path, default=None, help="preds file (default <bench>/preds/<label>.jsonl)")
    p = sub.add_parser("sft")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True, help="sampled traces on the training items (sample --out)")
    p.add_argument("--log-dir", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--per-item", type=int, default=2)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--cap", type=float, default=80.0)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("analyse")
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "build-train":
        build_train(a.data, a.base, a.out, a.min_recall, a.variants, a.seed)
    elif a.cmd == "build-eval":
        build_eval(a.base, a.mitigate, a.out)
    elif a.cmd == "train":
        train(a.items, a.log_dir, a.bench, a.steps, a.batch, a.group, a.lr, a.rank, a.save_every, a.cap, a.seed,
              a.loss_fn)
    elif a.cmd == "sample":
        sample(a.items, a.model_path, a.label, a.bench, a.n, a.conds, a.cap, a.concurrency, a.limit, a.out)
    elif a.cmd == "sft":
        sft(a.items, a.pool, a.log_dir, a.bench, a.per_item, a.epochs, a.batch, a.lr, a.rank, a.save_every, a.cap,
            a.seed)
    else:
        analyse(a.bench, a.out_dir or a.bench / "results")


if __name__ == "__main__":
    main()
