"""GRPO (LoRA) of a Qwen3 checkpoint on one leave-gene-out fold of the direct_skills prompts.

Reward = 1 if the answer is correct, scored by the eval's own host-side scorer (`labels.score_answer`) on
the text after </think>, else 0 (a completion truncated inside its thinking gets 0). Training mixes
intact (wt) episodes with corrupted ones (scramble, swap_pair, revert_ref) and no_dna ones, all with the
row's true label as gold. So the policy is rewarded for using the readouts when they are real and
for discounting them when they are not. Decoding follows the eval's `sampled` policy (top_p 0.95,
top_k 20, thinking on), except rollouts use T=0.8 instead of 0.6: at 0.6 half the prompt groups had zero
reward variance in the smoke run.

Generation uses HF generate (use_vllm=False): TRL 1.19 needs vLLM >= 0.23, and the serve env pins 0.21.

    python -m dnaharness.posttrain.grpo --fold prnp --data <folds>/prnp.train.jsonl --out <ckpts>/adapters/qwen3-1.7b-grpo-prnp
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

from dnaharness import config

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def make_reward(log_path: Path):
    from dnaharness.data.kegg import label_vocabulary
    from dnaharness.data.labels import score_answer
    labels = label_vocabulary()
    step = collections.Counter()

    def correct_reward(completions, label, condition, **_):
        out, rows = [], []
        for comp, gold, cond in zip(completions, label, condition):
            text = comp[0]["content"] if isinstance(comp, list) else comp
            if "</think>" in text:
                answer = text.split("</think>", 1)[1]
            elif "<think>" in text:
                answer = None                       # truncated inside thinking
            else:
                answer = text
            s = score_answer(answer, gold, labels) if answer and answer.strip() else None
            r = float(bool(s and s.correct))
            out.append(r)
            rows.append({"condition": cond, "reward": r, "mapped": bool(s and s.mapped),
                         "pred": s.predicted_label if s else None, "gold": gold, "len": len(text)})
        step["n"] += 1
        with open(log_path, "a") as fh:
            fh.write(json.dumps({"call": step["n"], "t": time.time(), "rows": rows}) + "\n")
        return out

    return correct_reward


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="qwen3-1.7b", help="served name under <ckpts>/")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=0.8, help="rollout temperature (eval stays at 0.6)")
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=4, help="completions per forward/backward")
    ap.add_argument("--max-completion", type=int, default=2048)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--save-steps", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N prompts")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base_dir = config.path("ckpts") / a.base
    tok = AutoTokenizer.from_pretrained(str(base_dir))
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16, attn_implementation="sdpa")

    ds = load_dataset("json", data_files=a.data, split="train").select_columns(["prompt", "label", "condition"])
    ds = ds.shuffle(seed=a.seed)
    if a.limit:
        ds = ds.select(range(min(a.limit, len(ds))))

    completions_per_step = a.prompts_per_step * a.num_generations
    assert completions_per_step % a.micro_batch == 0
    args = GRPOConfig(
        output_dir=str(out), seed=a.seed, num_train_epochs=a.epochs, max_steps=a.max_steps,
        learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=5,
        per_device_train_batch_size=a.micro_batch,
        gradient_accumulation_steps=completions_per_step // a.micro_batch,
        num_generations=a.num_generations, max_completion_length=a.max_completion,
        temperature=a.temperature, top_p=0.95, top_k=20, chat_template_kwargs={"enable_thinking": True},
        beta=a.beta, loss_type="dapo", scale_rewards="group", mask_truncated_completions=True,
        use_vllm=False, bf16=True, gradient_checkpointing=True,
        logging_steps=1, save_strategy="steps", save_steps=a.save_steps, save_total_limit=2,
        report_to="none", log_completions=False,
    )
    peft_cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0, bias="none",
                          target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=model, reward_funcs=[make_reward(out / "rewards.jsonl")], args=args,
                          train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    last = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    trainer.train(resume_from_checkpoint=str(last[-1]) if last else None)
    trainer.save_model(str(out))
    Path(out, "dnah_train.json").write_text(json.dumps({**vars(a), "lora_targets": LORA_TARGETS,
                                                        "n_prompts": len(ds)}, indent=2))


if __name__ == "__main__":
    main()
