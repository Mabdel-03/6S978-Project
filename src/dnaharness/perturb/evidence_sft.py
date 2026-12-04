"""Can training teach a model to weigh retrieved evidence instead of copying labels? (moa_pilot follow-up)

The pilot found that Qwen3 copies the classes of retrieved reference signatures whether or not they match
the query (retr_wrong, retr_wrong_truesim), and that a skeptic prompt only lowers trust in labels across
the board. Here we LoRA-SFT Qwen3-8B (answer only, thinking off) on retrieval prompts whose evidence is
sometimes misleading, with the gold always the class the measured signature supports:

  retr_hidden     true top-5 neighbours
  retr_wrong      another perturbation B's neighbours, with B's similarities (only the shared genes,
                  which are absent from the query, give them away)
  retr_truesim    B's neighbours with similarity / shared genes honestly recomputed against the query
  retr_mixed      true top-k (k = 1..3) + distractors from B with B's similarities, sorted by the shown
                  similarity -> must check shared genes against the query to tell them apart
  named_true      the query's own name + true neighbours
  named_false     B's name + true neighbours

Splits (no query appears in both training and evaluation):
  gene2drug   train on every gene-arm perturbation, evaluate on the drug arm
  drug2gene   train on every drug-arm perturbation, evaluate on the gene arm
  within      train on both arms' pool minus the evaluation queries, evaluate on both arms

Evaluation reuses moa_pilot's items (v2 + v3 conditions, incl. ones never trained on: hidden_real,
name_conflict without retrieval, retr_conflict_n1/n10, *_skeptic) and its scorer.

  python -m dnaharness.perturb.evidence_sft data  --split gene2drug --data <pilot>/data --items-dir <pilot> --out train.jsonl
  python -m dnaharness.perturb.evidence_sft train --data train.jsonl --out <adapter>
  python -m dnaharness.perturb.evidence_sft merge --adapter <adapter> --out <merged model dir>
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from dnaharness.perturb import moa_pilot as M

BASE = "Qwen/Qwen3-8B"
SPLITS = {"gene2drug": (["gene"], ["drug"]), "drug2gene": (["drug"], ["gene"]), "within": (["drug", "gene"], ["drug", "gene"])}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _eval_queries(items_dir: Path, task: str) -> set:
    return {json.loads(l)["pert"] for l in open(items_dir / f"items_{task}.jsonl")}


def examples(task: str, data: Path, exclude: set, rng: random.Random):
    T = M.TASKS[task]
    classes, pool = M.load_task(task, data)
    opts = "\n".join(f"{M.LETTERS[i]}. {c}" for i, c in enumerate(classes))
    tail = (f"\n\n{T['question']}\n{opts}\n\nEnd your answer with exactly these three lines:\nCLASS: <letter>\n"
            f"{T['ident']}\n{T['mech']}")
    names = sorted(pool)
    for q in names:
        if q in exclude:
            continue
        c, up, down = pool[q]
        g = f"Top up-regulated genes: {', '.join(up[:M.K])}\nTop down-regulated genes: {', '.join(down[:M.K])}"
        gold = M.LETTERS[classes.index(c)]

        def other():
            return rng.choice([p for p in names if pool[p][0] != c])
        true5 = M.neighbours(q, pool)
        b = other()
        k = rng.randint(1, 3)
        mixed = sorted(true5[:k] + M.neighbours(other(), pool)[:5 - k], reverse=True)
        ev = {
            "retr_hidden": T["hidden"] + "\n" + g + "\n\n" + M.retrieval_block(true5),
            "retr_wrong": T["hidden"] + "\n" + g + "\n\n" + M.retrieval_block(M.neighbours(b, pool)),
            "retr_truesim": T["hidden"] + "\n" + g + "\n\n" + M.retrieval_block(M.rescore(M.neighbours(other(), pool), q, pool)),
            "retr_mixed": T["hidden"] + "\n" + g + "\n\n" + M.retrieval_block(mixed),
            "named_true": T["named"].format(q) + "\n" + g + "\n\n" + M.retrieval_block(true5),
            "named_false": T["named"].format(other()) + "\n" + g + "\n\n" + M.retrieval_block(true5),
        }
        for cond, body in ev.items():
            yield {"task": task, "pert": q, "condition": cond,
                   "prompt": [{"role": "user", "content": T["head"] + body + tail}],
                   "completion": [{"role": "assistant", "content": f"CLASS: {gold}"}]}


def build(split: str, data: Path, items_dir: Path, out: Path, seed: int = 0) -> None:
    rng = random.Random(seed)
    train_tasks, eval_tasks = SPLITS[split]
    rows = []
    for t in train_tasks:
        excl = _eval_queries(items_dir, t) if t in eval_tasks else set()
        rows += list(examples(t, data, excl, rng))
    rng.shuffle(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[{split}] {len(rows)} examples from {len({(r['task'], r['pert']) for r in rows})} queries -> {out}")


def train(data: str, out: str, epochs: float, lr: float, seed: int) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa")
    ds = load_dataset("json", data_files=data, split="train").select_columns(["prompt", "completion"])
    # render to plain text exactly as moa_pilot.run prompts the model (thinking off); TRL appends the EOS
    # (<|im_end|>) to the completion and puts the loss on the completion only
    ds = ds.map(lambda r: {"prompt": tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True,
                                                             enable_thinking=False),
                           "completion": r["completion"][0]["content"]})
    peft_cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", target_modules=LORA_TARGETS,
                          task_type="CAUSAL_LM")
    args = SFTConfig(output_dir=out, num_train_epochs=epochs, per_device_train_batch_size=4, gradient_accumulation_steps=4,
                     learning_rate=lr, lr_scheduler_type="cosine", warmup_steps=5, bf16=True, gradient_checkpointing=True,
                     logging_steps=5, save_strategy="no", max_length=6144, completion_only_loss=True, report_to="none",
                     seed=seed)
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(out)
    Path(out, "train_args.json").write_text(json.dumps({"base": BASE, "data": data, "epochs": epochs, "lr": lr,
                                                        "seed": seed, "n": len(ds)}, indent=2))


def merge(adapter: str, out: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(BASE).save_pretrained(out)
    print("merged ->", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data"); d.add_argument("--split", choices=list(SPLITS), required=True)
    d.add_argument("--data", type=Path, required=True); d.add_argument("--items-dir", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=float, default=2); t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("merge"); m.add_argument("--adapter", required=True); m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "data":
        build(a.split, a.data, a.items_dir, a.out)
    elif a.cmd == "train":
        train(a.data, a.out, a.epochs, a.lr, a.seed)
    else:
        merge(a.adapter, a.out)


if __name__ == "__main__":
    main()
