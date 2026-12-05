"""Native ChatNT arm for bm-chatnt (runs in R/envs/bm-chatnt).

BioMirage's protocol (paper App. A.2; third_party/bio-mirage/input_use/models/chatnt_driver): the released
PyTorch ChatNT (HF custom code, bf16, released tokenizers, English / bio windows of 512 tokens), the released
pipeline context + the task's own question with its <DNA> placeholder + "ASSISTANT:", and

  binary tasks   log-softmax of the first answer token at the last prompt position; answer = argmax over
                 " Yes" / " No" (bio-mirage ChatNTTorch, reused here as the base class);
  3-class tasks  (extension, not in the paper) teacher-forced log-likelihood of the 4 most frequent TRAIN answers
                 of each class (R/bm/chatnt/answer_templates.json), class score = log-mean-exp over its
                 templates; answer = argmax class. First-token Yes/No is recorded as well.

The prompt is built only from the task's environment/inputs.json (`question`) and the payload behind its `dna`
handle (the sequence). One answers.jsonl per condition, via bm.runner:

    python -m dnaharness.bm.models.chatnt --dataset R/datasets/bm-chatnt/wt [...] \
        [--out-root R/bm_runs/chatnt/chatnt] [--batch_size 16]
    python -m dnaharness.bm.models.chatnt --generate --dataset ... --tasks NT_splice_sites_donors ...
        # greedy generation (released loop, 24 new tokens) -> <cond>/generations.jsonl (secondary score)

Deviation from bio-mirage's run_batch: sequences longer than 511 6-mers (plant_lncrna only) are truncated to the
512-token bio window exactly as the released pipeline does (bio-mirage asserts no truncation, which holds for
its three tasks).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from dnaharness.bm.families.chatnt import common as C
from dnaharness.bm.runner import AnswerWriter, iter_tasks

DNA_KEY = "dna"


def set_hf_env():
    hf = str(C.STORAGE_ROOT / "hf_cache")
    os.environ["HF_HOME"] = hf
    os.environ["HF_HUB_CACHE"] = os.path.join(hf, "hub")
    os.environ["HF_DATASETS_CACHE"] = os.path.join(hf, "datasets")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_model(device="cuda"):
    bm = C.bio_mirage_common()
    set_hf_env()

    class ChatNTBM(bm.ChatNTTorch):
        """bio-mirage's ChatNTTorch + truncation-tolerant first-token scoring, template scoring, generation."""

        def prepare(self, prompts, seqs, max_new_tokens):
            torch = self.torch
            eng = self.tokenize_english(prompts)
            bio = self.tokenize_bio(seqs)
            n_bio, trunc = [], []
            for i, (p, s) in enumerate(zip(prompts, seqs)):
                pl = self.prompt_len(p)
                assert pl + bm.RESAMPLED_LENGTH + max_new_tokens <= bm.ENGLISH_MAX_LENGTH, (pl, p[-60:])
                assert int((eng[i] != self.pad_id).sum()) == pl, "english tokens truncated"
                full = self.bio_len(s)
                nb = int((bio[i, 0] != self.bio_pad_id).sum())
                assert nb == min(full, bm.BIO_MAX_LENGTH), (nb, full)
                n_bio.append(nb)
                trunc.append(full > bm.BIO_MAX_LENGTH)
            return eng.to(self.device), bio.to(self.device), n_bio, trunc

        def first_token(self, prompts, seqs, max_new_tokens=bm.MAX_NEW_TOKENS):
            torch = self.torch
            eng, bio, n_bio, trunc = self.prepare(prompts, seqs, max_new_tokens)
            first_pad = self._first_pad(eng, self.pad_id)
            ar = torch.arange(len(prompts), device=self.device)
            with torch.no_grad():
                outs = self.model(multi_omics_tokens_ids=(eng, bio), projection_english_tokens_ids=eng,
                                  projected_bio_embeddings=None)
                step0 = outs["logits"][ar, first_pad - 1].float()
                logp0 = torch.log_softmax(step0, dim=-1)
            yid, nid = self.answer_token_ids["Yes"][0], self.answer_token_ids["No"][0]
            rows = [{"L_yes": float(logp0[i, yid]), "L_no": float(logp0[i, nid]),
                     "first_token_argmax": int(step0[i].argmax()), "n_english_tokens": int(first_pad[i]),
                     "n_bio_tokens": n_bio[i], "bio_truncated": bool(trunc[i])} for i in range(len(prompts))]
            return rows, (eng, bio, outs["projected_bio_embeddings"], first_pad, step0)

        def template_scores(self, prompt, eng1, bio1, proj1, fp, candidates):
            """Sum log p(candidate tokens | prompt, DNA), teacher-forced, projection from the prompt (as at the
            released pipeline's first step)."""
            torch = self.torch
            ids = [self.answer_ids(prompt, " " + c) for c in candidates]
            K = len(ids)
            full = eng1.unsqueeze(0).repeat(K, 1).clone()
            for k, t in enumerate(ids):
                assert fp + len(t) + bm.RESAMPLED_LENGTH <= bm.ENGLISH_MAX_LENGTH
                full[k, fp:fp + len(t)] = torch.tensor(t, device=self.device)
            with torch.no_grad():
                outs = self.model(multi_omics_tokens_ids=(full, bio1.unsqueeze(0).repeat(K, 1, 1)),
                                  projection_english_tokens_ids=eng1.unsqueeze(0).repeat(K, 1),
                                  projected_bio_embeddings=proj1.unsqueeze(0).repeat(K, 1, 1, 1))
                lp = torch.log_softmax(outs["logits"].float(), dim=-1)
            out = []
            for k, t in enumerate(ids):
                pos = torch.arange(fp - 1, fp - 1 + len(t), device=self.device)
                out.append(float(lp[k, pos, torch.tensor(t, device=self.device)].sum()))
            return out

        def generate(self, state, max_new_tokens=bm.MAX_NEW_TOKENS):
            """The greedy loop of bio-mirage run_batch (released pipeline loop, batched)."""
            torch = self.torch
            eng, bio, proj, first_pad, step0 = state
            B = eng.shape[0]
            ar = torch.arange(B, device=self.device)
            tokens, cur = eng.clone(), first_pad.clone()
            done = torch.zeros(B, dtype=torch.bool, device=self.device)
            gen = [[] for _ in range(B)]
            cur_logits = step0
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    nxt = cur_logits.argmax(dim=-1)
                    for i in range(B):
                        if done[i]:
                            continue
                        t = int(nxt[i])
                        if t == self.eos_id:
                            done[i] = True
                            continue
                        tokens[i, cur[i]] = t
                        gen[i].append(t)
                        cur[i] += 1
                        if int(cur[i]) >= bm.ENGLISH_MAX_LENGTH:
                            done[i] = True
                    if bool(done.all()):
                        break
                    outs = self.model(multi_omics_tokens_ids=(tokens, bio), projection_english_tokens_ids=eng,
                                      projected_bio_embeddings=proj)
                    cur_logits = outs["logits"][ar, cur - 1].float()
            return [self.english_tokenizer.decode(g) for g in gen]

    return bm, ChatNTBM(device=device)


def parse_gen(bm, text, task):
    """3-class: first word Yes/No (bio-mirage parse_generation_label), then the class keyword."""
    yn = bm.parse_generation_label(text)
    if not C.is_multiclass(task):
        return None if yn is None else yn.lower()
    opts = C.options_for(task)
    if yn == "No":
        return opts["no"]
    if yn == "Yes":
        t = (text or "").lower()
        hits = [lab for lab, kws in C.GEN_KEYWORDS[task].items() if any(k in t for k in kws)]
        return opts[hits[0]] if len(hits) == 1 else None
    return None


def run(datasets, out_root, batch_size, generate=False, tasks=None, limit=0, max_new_tokens=None):
    bm, m = load_model()
    max_new = max_new_tokens or bm.MAX_NEW_TOKENS
    templates = C.load_templates()
    print(f"ChatNT loaded on {m.torch.cuda.get_device_name(0)}; answer ids {m.answer_token_ids}", flush=True)
    for d in datasets:
        d = Path(d)
        out_dir = Path(out_root) / d.name
        w = AnswerWriter(out_dir / ("generations.jsonl" if generate else "answers.jsonl"))
        todo = [t for t in iter_tasks(d, skip=w.done)
                if tasks is None or t.inputs["task_kind"].split("/", 1)[1] in tasks]
        if limit:                                   # task names are HMACs: the first `limit` are a random subset
            n_have = sum(1 for _ in open(w.path)) if w.path.exists() else 0
            todo = todo[:max(0, limit - n_have)]
        print(f"{d.name}: {len(todo)} tasks to run ({len(w.done)} done)", flush=True)
        t0, n = time.time(), 0
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            prompts = [bm.build_prompt(t.inputs["question"]) for t in batch]
            seqs = [t.payload[t.inputs[DNA_KEY]]["sequence"] for t in batch]
            rows, state = m.first_token(prompts, seqs, max_new_tokens=max_new)
            gens = m.generate(state, max_new) if generate else [None] * len(batch)
            eng, bio, proj, first_pad, _ = state
            for j, (t, r, g) in enumerate(zip(batch, rows, gens)):
                task = t.inputs["task_kind"].split("/", 1)[1]
                margin = r["L_yes"] - r["L_no"]
                meta = {**r, "margin": margin, "task": task}
                if generate:
                    w.write(t.name, answer=parse_gen(bm, g, task), raw=g, meta=meta)
                    continue
                if C.is_multiclass(task):
                    opts = C.options_for(task)
                    scores = {}
                    for lab, cands in templates[task].items():
                        s = m.template_scores(prompts[j], eng[j], bio[j], proj[j], int(first_pad[j]), cands)
                        mx = max(s)
                        scores[lab] = mx + math.log(sum(math.exp(x - mx) for x in s) / len(s))
                    best = max(scores, key=scores.get)
                    meta["class_scores"] = scores
                    ans = opts[best]
                else:
                    ans = "yes" if margin > 0 else "no"
                w.write(t.name, answer=ans, raw=json.dumps({"L_yes": r["L_yes"], "L_no": r["L_no"]}), meta=meta)
            n += len(batch)
            if (i // batch_size) % 50 == 0:
                el = time.time() - t0
                print(f"  {d.name}: {n}/{len(todo)} in {el:.0f}s ({el / max(n, 1):.3f} s/task)", flush=True)
        w.close()
        print(f"{d.name}: done {n} in {time.time() - t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", required=True)
    ap.add_argument("--out-root", default=str(C.STORAGE_ROOT / "bm_runs" / C.FAMILY / C.MODEL))
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--tasks", nargs="*", default=None, help="restrict to these ChatNT task ids")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    a = ap.parse_args(argv)
    run(a.dataset, a.out_root, a.batch_size, a.generate, set(a.tasks) if a.tasks else None, a.limit,
        a.max_new_tokens)


if __name__ == "__main__":
    main()
