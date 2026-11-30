"""Exp 3: make BioReason's native DNA path matter, by training its answer to depend on the DNA embedding.

BioReason-1.7B already has the information: a linear probe on its projected Evo2 embedding scores 0.74
on the cohort, but the LM scores ~0.54 and does no better with intact than with scrambled DNA. Its SFT
target can't fix this. 97% of KEGG reasonings name the disease, so after the reasoning the answer
doesn't depend on the DNA. Here the target is the ANSWER ONLY, with thinking off
(`<think>\n\n</think>\n\nAnswer: <label><|im_end|>`), and the DNA path is trained directly.

Objectives (per training row r with gold y; s(c) = summed log p(answer tokens | prompt with condition c's DNA)):
  sft       CE(y | wt)                                                   (control: more of BioReason's SFT)
  contrast  CE(y | wt) + lam * [ relu(m - (s(wt) - s(scramble)))
                                 + relu(m - (s(wt) - s(text_conflict))) ]
text_conflict is the SAME question with a same-gene donor variant that has a DIFFERENT label. That hinge
can only be met by reading the variant itself, not by spotting shuffled DNA. Donors stay within the
training fold because folds are by gene.

Trainable: LoRA on the LM + the DNA projection (full). Evo2 is not run: rows come from <evo2_cache>,
exactly as the gateway builds prompt_embeds (serving/native.py). Thinking-off is also how we evaluate
(`--eval`): greedy answer per held-out row and condition, plus log p(gold).

    python -m dnaharness.posttrain.native_contrast --fold prnp --objective contrast --out <dir>
    python -m dnaharness.posttrain.native_contrast --fold prnp --eval --ckpt <dir or 'base'> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

from dnaharness import config

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EVAL_CONDITIONS = ("wt", "scramble", "no_dna", "text_conflict", "swap_pair", "revert_ref")


# ------------------------------------------------------------------ data
def episodes(dataset_root: Path) -> Dict[tuple, dict]:
    """(row_id, condition) -> native index record (question text from inputs.json, DNA shas)."""
    out = {}
    for line in (dataset_root / "_meta" / "index.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d["interface"] != "native":
            continue
        inputs = json.loads((dataset_root / d["dataset"] / d["task_name"] / "environment" / "inputs.json").read_text())
        out[(d["row_id"], d["condition"])] = {**d, "question": inputs["question"]}
    return out


class Native:
    """BioReason prompt -> inputs_embeds with a (possibly trainable) projection. Mirrors BioReasonRenderer."""

    def __init__(self, ckpt_dir: Path, evo2_dir: Path, device="cuda"):
        import torch
        from transformers import AutoTokenizer
        config.ensure_bioreason_on_path()
        from bioreason.models.dl.chat_template_dl import CHAT_TEMPLATE
        self.torch, self.device, self.evo2_dir = torch, device, evo2_dir
        self.tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
        self.tok.chat_template = CHAT_TEMPLATE
        self.tok.add_special_tokens({"additional_special_tokens": ["<|dna_start|>", "<|dna_pad|>", "<|dna_end|>"]})
        self.pad_id = self.tok.convert_tokens_to_ids("<|dna_pad|>")
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self._rows: Dict[str, object] = {}

    def evo2(self, sha: str):
        if sha not in self._rows:
            self._rows[sha] = self.torch.load(self.evo2_dir / f"{sha}.pt", map_location="cpu")
        return self._rows[sha]

    def prompt_ids(self, question: str, n_dna: int) -> List[int]:
        content = [{"type": "dna", "text": None} for _ in range(n_dna)] + [{"type": "text", "text": question.strip()}]
        msgs = [{"role": "user", "content": content if n_dna else question.strip()}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def embeds(self, model, proj, ep: dict, target: Optional[str] = None):
        """-> (inputs_embeds [1, T, d], n_target_tokens). Target tokens are appended at the end."""
        torch = self.torch
        shas = ep["dna_shas"] if ep["has_dna"] else []
        ids = self.prompt_ids(ep["question"], len(shas))
        tgt = self.tok(target, add_special_tokens=False)["input_ids"] + [self.im_end] if target else []
        emb_layer = model.get_input_embeddings()
        parts, k = [], 0
        seg: List[int] = []
        for i in ids + tgt:
            if i == self.pad_id:
                if seg:
                    parts.append(emb_layer(torch.tensor(seg, device=self.device)))
                    seg = []
                rows = self.evo2(shas[k]).to(self.device, dtype=proj.weight.dtype)
                parts.append(proj(rows).to(torch.bfloat16))
                k += 1
            else:
                seg.append(i)
        if seg:
            parts.append(emb_layer(torch.tensor(seg, device=self.device)))
        assert k == len(shas), (k, len(shas))
        return torch.cat(parts, 0)[None], tgt


def answer_logprob(model, emb, tgt: List[int]):
    """Summed log p(target tokens) given inputs_embeds whose last len(tgt) positions are the target."""
    import torch
    out = model(inputs_embeds=emb).logits[0, -len(tgt) - 1:-1].float()
    lp = torch.log_softmax(out, -1).gather(-1, torch.tensor(tgt, device=out.device)[:, None]).squeeze(-1)
    return lp.sum(), lp.mean()


# ------------------------------------------------------------------ model
def load(ckpt_dir: Path, lora_r: int = 0, train_proj: bool = False, adapter: Optional[Path] = None):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    state = torch.load(ckpt_dir / "dna_projection.pt", map_location="cpu")
    if adapter and (adapter / "dna_projection.pt").exists():
        state = torch.load(adapter / "dna_projection.pt", map_location="cpu")
    proj = torch.nn.Linear(state["weight"].shape[1], state["weight"].shape[0])
    proj.load_state_dict(state)
    proj = proj.cuda().to(torch.float32 if train_proj else torch.bfloat16)
    proj.requires_grad_(train_proj)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    elif lora_r:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0,
                                                 target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    return model, proj


# ------------------------------------------------------------------ train
def train(a) -> None:
    import torch
    from dnaharness.posttrain.data import cohort_manifest, held_out_rows
    root = config.path("ckpts") / "bioreason-1.7b"
    nat = Native(root, config.path("evo2_cache"))
    eps = episodes(config.path("datasets") / "kegg-dx")
    man = cohort_manifest()
    held = held_out_rows(a.fold, man)
    rows = sorted({r for (r, c) in eps if r not in held})
    model, proj = load(root, lora_r=a.lora_r, train_proj=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.requires_grad], "lr": a.lr},
                             {"params": proj.parameters(), "lr": a.proj_lr}], weight_decay=0.0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "a")
    rng = random.Random(a.seed)
    step, t0 = 0, time.time()
    model.train()
    for epoch in range(a.epochs):
        order = rows[:]
        rng.shuffle(order)
        for n, rid in enumerate(order):
            gold = man.loc[rid, "label"]
            target = f"Answer: {gold}"
            emb, tgt = nat.embeds(model, proj, eps[(rid, "wt")], target)
            s_wt, m_wt = answer_logprob(model, emb, tgt)
            loss = -m_wt
            rec = {"epoch": epoch, "row": rid, "s_wt": float(s_wt)}
            if a.objective == "contrast":
                for c in ("scramble", "text_conflict"):
                    if (rid, c) not in eps:
                        continue
                    e2, _ = nat.embeds(model, proj, eps[(rid, c)], target)
                    s_c, _ = answer_logprob(model, e2, tgt)
                    loss = loss + a.lam * torch.relu(a.margin - (s_wt - s_c))
                    rec[f"s_{c}"] = float(s_c)
            (loss / a.grad_accum).backward()
            rec["loss"] = float(loss)
            log.write(json.dumps(rec) + "\n")
            if (n + 1) % a.grad_accum == 0 or n == len(order) - 1:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad] + list(proj.parameters()), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    print(f"epoch {epoch} step {step} loss {rec['loss']:.3f} {time.time() - t0:.0f}s", flush=True)
    model.save_pretrained(str(out))
    torch.save({k: v.to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, out / "dna_projection.pt")
    (out / "dnah_train.json").write_text(json.dumps({**vars(a), "train_rows": len(rows)}, indent=2))


# ------------------------------------------------------------------ eval
def evaluate(a) -> None:
    import torch
    from dnaharness.data.kegg import label_vocabulary
    from dnaharness.data.labels import score_answer
    from dnaharness.posttrain.data import cohort_manifest, held_out_rows
    root = config.path("ckpts") / "bioreason-1.7b"
    nat = Native(root, config.path("evo2_cache"))
    eps = episodes(config.path("datasets") / "kegg-dx")
    man = cohort_manifest()
    rows = sorted(held_out_rows(a.fold, man)) if a.fold != "all" else sorted(man.index)
    adapter = None if a.ckpt == "base" else Path(a.ckpt)
    model, proj = load(root, adapter=adapter)
    model.eval()
    labels = label_vocabulary()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    with torch.no_grad():
        for rid in rows:
            gold = man.loc[rid, "label"]
            for c in EVAL_CONDITIONS:
                if (rid, c) not in eps:
                    continue
                ep = eps[(rid, c)]
                emb, tgt = nat.embeds(model, proj, ep, f"Answer: {gold}")
                s_gold, _ = answer_logprob(model, emb, tgt)
                p_emb, _ = nat.embeds(model, proj, ep, None)
                gen = model.generate(inputs_embeds=p_emb, attention_mask=torch.ones(p_emb.shape[:2], device=p_emb.device, dtype=torch.long),
                                     max_new_tokens=24, do_sample=False, eos_token_id=nat.im_end, pad_token_id=nat.im_end)
                text = nat.tok.decode(gen[0], skip_special_tokens=True)
                s = score_answer(text, gold, labels)
                recs.append({"row_id": rid, "condition": c, "gold": gold, "answer": text, "pred": s.predicted_label,
                             "correct": bool(s.correct), "mapped": bool(s.mapped), "logp_gold": float(s_gold),
                             "donor_label": ep.get("donor_label"),
                             "is_minority": bool(man.loc[rid, "is_minority_label"])})
    import pandas as pd
    df = pd.DataFrame(recs)
    df["follows_donor"] = (df.pred == df.donor_label) & df.donor_label.notna()
    df.to_parquet(out / f"eval_{a.fold}_{a.tag}.parquet")
    summ = df.groupby("condition").agg(acc=("correct", "mean"), minority_acc=("correct", lambda s: s[df.loc[s.index, "is_minority"]].mean()),
                                       logp_gold=("logp_gold", "mean"), follows_donor=("follows_donor", "mean"),
                                       mapped=("mapped", "mean"), n=("correct", "size")).round(3)
    print(summ.to_string())
    summ.to_csv(out / f"eval_{a.fold}_{a.tag}.csv")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", required=True, help="prnp | rest (held-out genes), or 'all' for --eval")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--ckpt", default="base", help="--eval: adapter dir from training, or 'base'")
    ap.add_argument("--tag", default="", help="--eval: output file suffix")
    ap.add_argument("--objective", choices=["sft", "contrast"], default="contrast")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--proj-lr", type=float, default=1e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=2.0, help="nats, on the summed answer log-prob")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if not a.tag:
        a.tag = "base" if a.ckpt == "base" else Path(a.ckpt).name
    evaluate(a) if a.eval else train(a)


if __name__ == "__main__":
    main()
