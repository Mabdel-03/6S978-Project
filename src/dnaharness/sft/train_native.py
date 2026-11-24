"""LoRA SFT of BioReason WITH native DNA inputs (VEP model cells; sft.train_lora is text-only).

Each example is rendered exactly as the gateway serves it (serving.native.BioReasonRenderer: BioReason's
CHAT_TEMPLATE, one <|dna_pad|> per DNA part expanded to one slot per Evo2 row, text tokens embedded with the
checkpoint's frozen embedding matrix, DNA slots = dna_projection(Evo2 rows) in bf16), then the target tokens
are appended; the loss covers the target only. LoRA targets attention + MLP (as sft.train_lora), so embeddings,
lm_head and the DNA special-token rows are untouched. The projection is frozen unless --train-projection
(then it is trained jointly, as upstream BioReason intends, and saved next to the adapter for sft.merge).
TRL's SFTTrainer cannot take inputs_embeds, hence this small loop.

    python -m dnaharness.sft.train_native --base bioreason-1.7b --data <sft_data>/vep/vep-dna.jsonl \
        --evo2-cache <root>/evo2_cache_vep_train --out <ckpts>/adapters/bioreason-vep-dna
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from dnaharness import config

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def example_tensors(r, rnd, model, proj, tok, device):
    """(inputs_embeds [1, T, H], labels [1, T]) for one record; DNA rows through `proj` (frozen or trained)."""
    import torch
    from dnaharness.serving.native import Resolved
    parts, shas = [], []
    if r.get("ref_sha"):
        parts = [("dna", r["ref_sha"]), ("dna", r["var_sha"])]
        shas = [r["ref_sha"], r["var_sha"]]
    parts.append(("text", r["question"]))
    res = Resolved(messages=[{"role": "user", "parts": parts}], dna_shas=shas)
    ids = rnd.template_ids(res, enable_thinking=True)
    raw = [rnd.raw_rows(s) for s in shas]
    ids = rnd.expand_pads(ids, [x.shape[0] for x in raw])
    ids_t = torch.tensor(ids, dtype=torch.long, device=device)
    emb_layer = model.get_input_embeddings()
    emb = emb_layer(ids_t)
    if raw:
        mask = ids_t == rnd.dna_pad_id
        rows = proj(torch.cat(raw).to(device, dtype=next(proj.parameters()).dtype)).to(emb.dtype)
        emb = emb.masked_scatter(mask.unsqueeze(-1), rows)
    text = r["target"] + "<|im_end|>"
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    tgt = enc["input_ids"]
    # answer-label tokens: those overlapping the final label word ("benign" / "pathogenic")
    label = r["target"].rsplit("Answer:", 1)[-1].strip()
    lo = r["target"].rfind(label)
    overlap = [a < lo + len(label) and b > lo for a, b in enc["offset_mapping"]]
    first = overlap.index(True)                      # the decision token (" benign" / " path"); the rest of
    is_label = [int(j == first) for j in range(len(overlap))]   # the word is determined by it
    tgt_t = torch.tensor(tgt, dtype=torch.long, device=device)
    x = torch.cat([emb, emb_layer(tgt_t)], dim=0).unsqueeze(0)
    labels = torch.cat([torch.full((len(ids),), -100, device=device), tgt_t]).unsqueeze(0)
    return x, labels, torch.tensor(is_label, dtype=torch.bool, device=device)


def weighted_loss(model, x, labels, is_label, label_weight, format_weight):
    """Recipe v2: CE on the target only, label tokens weighted `label_weight`, other target tokens
    `format_weight`; logits are computed for the target positions only (logits_to_keep).
    Returns (loss, mean CE on the label tokens)."""
    import torch
    import torch.nn.functional as F
    n_t = is_label.numel()
    logits = model(inputs_embeds=x, logits_to_keep=n_t + 1).logits[0, :-1].float()   # predicts the n_t targets
    tgt = labels[0, -n_t:]
    ce = F.cross_entropy(logits, tgt, reduction="none")
    w = torch.where(is_label, torch.tensor(label_weight, device=ce.device), torch.tensor(format_weight, device=ce.device))
    return (ce * w).sum() / w.sum(), ce[is_label].mean()


def parity_check(recs, rnd, model, proj, tok, device) -> dict:
    """Training inputs must equal what the gateway serves: compare the prompt part of example_tensors()
    with BioReasonRenderer.build() on the first DNA record (exact, frozen projection)."""
    import torch
    from dnaharness.serving.native import Resolved
    r = next((x for x in recs if x.get("ref_sha")), None)
    if r is None:
        return {"checked": False}
    res = Resolved(messages=[{"role": "user", "parts": [("dna", r["ref_sha"]), ("dna", r["var_sha"]),
                                                       ("text", r["question"])]}],
                   dna_shas=[r["ref_sha"], r["var_sha"]])
    served = rnd.build(res)["prompt_embeds"].to(device)
    with torch.no_grad():
        x, _, _ = example_tensors(r, rnd, model, proj, tok, device)
    train = x[0, :served.shape[0]]
    ok = served.shape[0] < x.shape[1] and torch.equal(train.to(served.dtype), served)
    if not ok:
        raise SystemExit(f"[train-native] training embeddings differ from the served prompt_embeds "
                         f"(max |diff| {float((train.float() - served.float()).abs().max()):.3g})")
    print(f"[train-native] parity ok: {served.shape[0]} prompt positions identical to the gateway's build()", flush=True)
    return {"checked": True, "n_prompt": int(served.shape[0])}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="served name under <ckpts>/")
    ap.add_argument("--data", required=True)
    ap.add_argument("--evo2-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-projection", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N records")
    ap.add_argument("--label-weight", type=float, default=None,
                    help="recipe v2: loss weight on the answer-label tokens (others get --format-weight); "
                         "default None = recipe v1 (mean CE over all target tokens)")
    ap.add_argument("--format-weight", type=float, default=0.1)
    a = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from dnaharness.serving.native import BioReasonRenderer
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = "cuda"
    base_dir = config.path("ckpts") / a.base
    rnd = BioReasonRenderer(str(base_dir), a.evo2_cache, device=device)
    tok = rnd.tok
    model = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, bias="none",
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    proj = rnd.proj.float() if a.train_projection else rnd.proj     # trained in fp32; frozen stays bf16 as served
    proj.requires_grad_(a.train_projection)
    params = [p for p in model.parameters() if p.requires_grad] + (list(proj.parameters()) if a.train_projection else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    recs = [json.loads(l) for l in Path(a.data).read_text().splitlines()]
    if a.limit:
        recs = recs[:a.limit]
    parity = parity_check(recs, rnd, model, proj, tok, device) if not a.train_projection else None
    n_steps = max(1, math.ceil(len(recs) * a.epochs / a.grad_accum))
    warm = max(1, int(0.03 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps))))
    order = [i for _ in range(math.ceil(a.epochs)) for i in random.sample(range(len(recs)), len(recs))]
    order = order[:n_steps * a.grad_accum]
    model.train()
    log, t0, run_loss = [], time.time(), 0.0
    run_label = 0.0
    for k, i in enumerate(order):
        x, y, is_label = example_tensors(recs[i], rnd, model, proj, tok, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # recipe v1 (default) = mean CE over all target tokens (exactly HF's causal-LM loss on these labels);
            # recipe v2 = label token weighted --label-weight, other target tokens --format-weight
            lw, fw = (1.0, 1.0) if a.label_weight is None else (a.label_weight, a.format_weight)
            loss, lab_ce = weighted_loss(model, x, y, is_label, lw, fw)
            loss = loss / a.grad_accum
        loss.backward()
        run_loss += loss.item()
        run_label += lab_ce.item() / a.grad_accum
        if (k + 1) % a.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step = (k + 1) // a.grad_accum
            if step % 10 == 0 or step == n_steps:
                div = 10 if step % 10 == 0 else 1
                log.append({"step": step, "loss": round(run_loss / div, 4), "label_ce": round(run_label / div, 4),
                            "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)})
                print(json.dumps(log[-1]), flush=True)
                run_loss = run_label = 0.0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    if a.train_projection:
        torch.save({k: v.float().cpu() for k, v in proj.state_dict().items()}, out / "dna_projection.pt")
    (out / "dnah_train.json").write_text(json.dumps({**vars(a), "lora_targets": LORA_TARGETS, "n_records": len(recs),
                                                     "n_steps": n_steps, "parity": parity, "log": log}, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
