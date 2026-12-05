"""Text-only LLM prior for bm-medea: log P(candidate | question) under a base LLM (no RNA input, no thinking).

For every manifest item and candidate j: the chat prompt (question only, thinking disabled) followed by the
assistant prefix "Answer: " and the candidate symbol; we record the summed and mean token log-probability of
the symbol. Output: R/bm/medea/llm_text_logp[_<tag>].parquet (item_id, j, gene, logp, logp_mean, n_tok), used as
a text feature by medea_probe and as a text-only predictor (argmax logp).

    python -m dnaharness.bm.models.llm_text_prior --model Qwen/Qwen3-1.7B
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))


def main(argv=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "hf_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args(argv)
    items = pd.read_parquet(ROOT / "bm" / "medea" / "manifest.parquet")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    recs, seqs = [], []
    for it in items.itertuples():
        msgs = [{"role": "user", "content": it.user_question}]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(p + "Answer: ", add_special_tokens=False)["input_ids"]
        for j, g in enumerate(it.candidates):
            g_ids = tok(g, add_special_tokens=False)["input_ids"]
            seqs.append((p_ids, g_ids))
            recs.append(dict(item_id=it.item_id, j=j, gene=g, n_tok=len(g_ids)))
    lp = np.zeros(len(seqs))
    tok.padding_side = "right"
    with torch.no_grad():
        for b in range(0, len(seqs), a.batch_size):
            chunk = seqs[b:b + a.batch_size]
            L = max(len(p) + len(g) for p, g in chunk)
            ids = torch.full((len(chunk), L), tok.pad_token_id or 0, dtype=torch.long)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for i, (p, g) in enumerate(chunk):
                s = p + g
                ids[i, :len(s)] = torch.tensor(s)
                att[i, :len(s)] = 1
            logits = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float()
            logp = torch.log_softmax(logits, -1)
            for i, (p, g) in enumerate(chunk):
                pos = torch.arange(len(p) - 1, len(p) + len(g) - 1)
                lp[b + i] = logp[i, pos, torch.tensor(g)].sum().item()
            print(f"{b + len(chunk)}/{len(seqs)}", flush=True)
    df = pd.DataFrame(recs)
    df["logp"] = lp
    df["logp_mean"] = df.logp / df.n_tok
    df["model"] = a.model
    out = ROOT / "bm" / "medea" / f"llm_text_logp{('_' + a.tag) if a.tag else ''}.parquet"
    df.to_parquet(out)
    acc = (df.loc[df.groupby("item_id").logp.idxmax()].merge(items[["item_id", "gold"]], on="item_id")
           .pipe(lambda x: (x.gene == x.gold).mean()))
    print("argmax-logp accuracy (all items):", acc, "->", out)


if __name__ == "__main__":
    main()
