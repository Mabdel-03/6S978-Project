"""Native arm for the `cellwhisperer` family: the released CellWhisperer chat model (LLaVA on
Mistral-7B-Instruct-v0.2, mlp2x_8t_gelu projector: Z_CW -> 8 prompt tokens) scores every candidate answer of a
task by teacher forcing, exactly as BioMirage's driver does (third_party/bio-mirage/input_use/models/
cellwhisperer_driver/llava_scoring.py, imported here): `mistral_instruct` template, `preprocess_llama_2` ids and
masks, only the last assistant block ("This cell is a {candidate}") scored, the optional top-genes exchange
("Respond to my request regarding a sample of cells characterized by its top-expressed genes being ...", "Sure.
What's your request?") before the question, Z_CW as the single <image> that prepare_inputs_labels_for_multimodal
replaces by the 8 projector tokens, and the released tokenizer_model_max_length=2048 cap lifted so no prompt is
truncated. The model's choice is the candidate with the highest per-token mean log-likelihood (= lowest
perplexity).

Task format (written by dnaharness.bm.families.cellwhisperer):
  environment/inputs.json = {"transcriptome": "<CW:16hex>" | null, "gene_text": [symbols] | null,
                             "question": "Which cell type is this cell?", "candidates": [answer labels]}
  payload[handle] = {"kind": "zcw", "npz": <abs path>, "key": "zcw_intact" | "zcw_shuffle_s0" | ..., "row": int}

Efficiency (numerics as in BioMirage up to bf16 rounding, `--check` measures it):
  * prompts without gene text: BioMirage's own Scorer.score, batched across tasks x candidates.
  * prompts with gene text (~5k tokens for 1,000 genes): the shared prompt prefix (everything before the last
    prompt token, image included) is run once per task with a KV cache, and the candidate suffixes are scored in
    chunks on a batch-replicated copy of that cache (--long_mode kv, default). --long_mode packed instead puts all
    candidate suffixes after the prefix in ONE sequence under a 4-D block mask (one forward per task).
  * transcriptome null: the chat model without the <image> (text-only prompt through the same LLaVA weights).

    python -m dnaharness.bm.models.cellwhisperer --dataset <R/datasets/bm-cellwhisperer/<cond>> [...] \
        --out_root <R/bm_runs/cellwhisperer/cellwhisperer-default> [--shard i/n] [--limit N]
    python -m dnaharness.bm.models.cellwhisperer --merge --out_root <...>      # concatenate shard files
    python -m dnaharness.bm.models.cellwhisperer --check --dataset <dir>       # prefix-KV vs full forward

Writes <out_root>/<condition>/answers.jsonl (sharded runs: <condition>/shards/answers.<i>of<n>.jsonl, merged with
--merge). answer = chosen candidate; raw = None; meta = {logp_mean, logp_sum, n_tokens (per candidate),
prompt_tokens (spliced prompt length of the first candidate), within_released_cap}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from dnaharness.bm.runner import AnswerWriter, iter_tasks

R = os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978")
CW_REPO = Path(os.environ.get("CELLWHISPERER_REPO", f"{R}/bm/cellwhisperer/repo"))
CHAT_MODEL = CW_REPO / "results" / "chat_models" / "default"
BIOMIRAGE_DRIVER = Path(__file__).resolve().parents[4] / "third_party" / "bio-mirage" / "input_use" / "models" / \
    "cellwhisperer_driver"
RESPONSE_PREFIX = "This cell is a "


def _import_driver():
    sys.path.insert(0, str(BIOMIRAGE_DRIVER))
    import llava_scoring  # noqa: E402  (BioMirage's scorer; needs the LLaVA package of the CellWhisperer repo)
    return llava_scoring


class CWScorer:
    def __init__(self, model_dir: str = str(CHAT_MODEL), kv_token_budget: int = 48000, long_mode: str = "kv"):
        import torch
        self.torch = torch
        self.ls = _import_driver()
        self.s = self.ls.Scorer(model_dir, kind="chat", lift_cap=True)
        # text branch of preprocess_llama_2 truncates at tokenizer.model_max_length: lift it as well
        self.s.tokenizer.model_max_length = 10 ** 6
        self.s.tokenizer_model_max_length = 10 ** 6
        self.model = self.s.model
        self.kv_token_budget = kv_token_budget
        self.long_mode = long_mode
        self._npz: Dict[str, np.lib.npyio.NpzFile] = {}
        self._arr: Dict[tuple, np.ndarray] = {}

    # ---- inputs -----------------------------------------------------------------------------------------------
    def image(self, entry: dict) -> np.ndarray:
        k = (entry["npz"], entry["key"])
        if k not in self._arr:
            if entry["npz"] not in self._npz:
                self._npz[entry["npz"]] = np.load(entry["npz"], allow_pickle=False)
            self._arr[k] = self._npz[entry["npz"]][entry["key"]]
        return np.asarray(self._arr[k][int(entry["row"])], dtype=np.float32)

    def encode(self, genes: Optional[List[str]], answer: str, image: bool, question: str) -> dict:
        """BioMirage Scorer.encode, without its chat<=>image assertion (text-only prompts run the chat model)."""
        import copy
        from llava.train.train import preprocess_llama_2
        ls, torch = self.ls, self.torch
        sources = ls.make_sources(genes, question, answer, image)
        d = preprocess_llama_2(copy.deepcopy(sources), self.s.tokenizer, has_image=image)
        ids, labels = d["input_ids"][0], d["labels"][0]
        mask = ls.last_block_mask(labels)
        n_ans = int(mask.sum())
        assert n_ans > 0, "empty answer span (tokenization mismatch?)"
        labels = torch.where(mask, labels, torch.full_like(labels, ls.IGNORE_INDEX))
        n_img = int((ids == ls.IMAGE_TOKEN_INDEX).sum())
        assert n_img == (1 if image else 0)
        spliced = len(ids) + (self.s.num_projector_tokens - 1 if image else 0)
        return {"input_ids": ids, "labels": labels, "n_answer_tokens": n_ans,
                "prompt_token_count": int(len(ids) - n_ans), "spliced_len": int(spliced),
                "within_released_cap": bool(self.s.released_cap is None or spliced <= self.s.released_cap)}

    # ---- prefix-KV scoring of one task ------------------------------------------------------------------------
    def score_task_kv(self, items: List[dict], img: Optional[np.ndarray]) -> List[dict]:
        torch, ls = self.torch, self.ls
        from transformers import DynamicCache, LlamaForCausalLM, LlamaModel
        m = self.model
        dev = self.s.device
        starts = [int(torch.nonzero(it["labels"] != ls.IGNORE_INDEX)[0]) for it in items]
        a = min(starts)
        P = a - 1                                           # prefix = ids[:a-1]; suffix starts at the last prompt token
        ref = items[0]["input_ids"][:P]
        assert P > 0 and all(torch.equal(it["input_ids"][:P], ref) for it in items), "candidates do not share a prefix"
        with torch.inference_mode():
            pid = ref.unsqueeze(0).to(dev)
            if img is not None:
                im = torch.from_numpy(img[None].astype(np.float32)).to(dev, dtype=m.dtype)
                _, _, _, _, emb, _ = m.prepare_inputs_labels_for_multimodal(
                    pid, None, torch.ones_like(pid), None, torch.full_like(pid, ls.IGNORE_INDEX), im)
            else:
                emb = m.get_model().embed_tokens(pid)
            Pp = emb.shape[1]
            out = LlamaModel.forward(m.get_model(), inputs_embeds=emb, use_cache=True,
                                     past_key_values=DynamicCache(), return_dict=True)
            pkv = out.past_key_values
            layers = [(pkv.key_cache[l], pkv.value_cache[l]) for l in range(len(pkv.key_cache))]
            sufs = [it["input_ids"][P:] for it in items]
            S = max(len(s) for s in sufs)
            chunk = max(1, min(len(items), self.kv_token_budget // (Pp + S)))
            res: List[Optional[dict]] = [None] * len(items)
            for c0 in range(0, len(items), chunk):
                idx = list(range(c0, min(len(items), c0 + chunk)))
                B = len(idx)
                sid = torch.full((B, S), self.s.tokenizer.pad_token_id, dtype=torch.long)
                att = torch.zeros((B, Pp + S), dtype=torch.long)
                att[:, :Pp] = 1
                for r, j in enumerate(idx):
                    sid[r, :len(sufs[j])] = sufs[j]
                    att[r, Pp:Pp + len(sufs[j])] = 1
                sid, att = sid.to(dev), att.to(dev)
                pos = (Pp + torch.arange(S, device=dev)).unsqueeze(0).expand(B, S)
                cache = DynamicCache()
                for l, (k, v) in enumerate(layers):
                    cache.update(k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1), l)
                o = LlamaForCausalLM.forward(m, inputs_embeds=m.get_model().embed_tokens(sid), attention_mask=att,
                                             position_ids=pos, past_key_values=cache, use_cache=True, return_dict=True)
                logits = o.logits
                for r, j in enumerate(idx):
                    it = items[j]
                    lab = it["labels"]
                    tpos = torch.nonzero(lab != ls.IGNORE_INDEX).flatten()          # answer token positions in ids
                    q = (tpos - 1 - P).to(dev)                                       # logits that predict them
                    lg = logits[r, q, :].float()
                    lp = torch.log_softmax(lg, -1).gather(1, lab[tpos].to(dev).unsqueeze(1)).squeeze(1)
                    assert len(tpos) == it["n_answer_tokens"]
                    res[j] = {"logp_sum": float(lp.sum()), "logp_mean": float(lp.mean()), "n_tokens": int(len(tpos))}
                del o, logits, cache
        return res  # type: ignore

    # ---- packed scoring of one task: prefix once + every candidate suffix in ONE sequence ---------------------
    def score_task_packed(self, items: List[dict], img: Optional[np.ndarray]) -> List[dict]:
        """One forward per task: [shared prefix (image spliced) | suffix_1 | ... | suffix_K] with a 4-D additive
        mask (prefix causal; each suffix sees the whole prefix and itself causally, never another suffix) and
        position ids restarting after the prefix for every suffix, so each suffix is scored exactly as if it
        followed the prefix alone."""
        torch, ls = self.torch, self.ls
        from transformers import LlamaForCausalLM
        m = self.model
        dev = self.s.device
        starts = [int(torch.nonzero(it["labels"] != ls.IGNORE_INDEX)[0]) for it in items]
        P = min(starts) - 1
        ref = items[0]["input_ids"][:P]
        assert P > 0 and all(torch.equal(it["input_ids"][:P], ref) for it in items), "candidates do not share a prefix"
        with torch.inference_mode():
            pid = ref.unsqueeze(0).to(dev)
            if img is not None:
                im = torch.from_numpy(img[None].astype(np.float32)).to(dev, dtype=m.dtype)
                _, _, _, _, pemb, _ = m.prepare_inputs_labels_for_multimodal(
                    pid, None, torch.ones_like(pid), None, torch.full_like(pid, ls.IGNORE_INDEX), im)
            else:
                pemb = m.get_model().embed_tokens(pid)
            Pp = pemb.shape[1]
            sufs = [it["input_ids"][P:] for it in items]
            lens = [len(s) for s in sufs]
            Q = sum(lens)
            L = Pp + Q
            semb = m.get_model().embed_tokens(torch.cat(sufs).unsqueeze(0).to(dev))
            emb = torch.cat([pemb, semb], 1)
            pos = torch.cat([torch.arange(Pp)] + [Pp + torch.arange(n) for n in lens]).unsqueeze(0).to(dev)
            allow = torch.zeros((L, L), dtype=torch.bool, device=dev)
            allow[:Pp, :Pp] = torch.tril(torch.ones((Pp, Pp), dtype=torch.bool, device=dev))
            offs, o = [], Pp
            for n in lens:
                allow[o:o + n, :Pp] = True
                allow[o:o + n, o:o + n] = torch.tril(torch.ones((n, n), dtype=torch.bool, device=dev))
                offs.append(o)
                o += n
            mask = torch.zeros((1, 1, L, L), dtype=m.dtype, device=dev)
            mask.masked_fill_(~allow[None, None], torch.finfo(m.dtype).min)
            out = LlamaForCausalLM.forward(m, inputs_embeds=emb, attention_mask=mask, position_ids=pos,
                                           use_cache=False, return_dict=True, num_logits_to_keep=Q)
            logits = out.logits[0]                                   # [Q, V]: rows = the suffix positions
            res = []
            for it, off in zip(items, offs):
                lab = it["labels"]
                tpos = torch.nonzero(lab != ls.IGNORE_INDEX).flatten()
                q = (off - Pp + tpos - 1 - P).to(dev)
                lp = torch.log_softmax(logits[q].float(), -1).gather(1, lab[tpos].to(dev).unsqueeze(1)).squeeze(1)
                res.append({"logp_sum": float(lp.sum()), "logp_mean": float(lp.mean()), "n_tokens": int(len(tpos))})
            del out, logits, mask, allow
        return res

    def score_long(self, items, img):
        return self.score_task_packed(items, img) if self.long_mode == "packed" else self.score_task_kv(items, img)

    # ---- tasks ------------------------------------------------------------------------------------------------
    def task_items(self, t) -> tuple:
        inp = t.inputs
        h = inp.get("transcriptome")
        img = self.image(t.payload[h]) if h else None
        genes = inp.get("gene_text") or None
        q = inp.get("question") or self.ls.QUESTION
        items = [self.encode(genes, RESPONSE_PREFIX + c, image=img is not None, question=q) for c in inp["candidates"]]
        return items, img, genes

    @staticmethod
    def pack(cands, items, res) -> tuple:
        lm = {c: r["logp_mean"] for c, r in zip(cands, res)}
        best = max(cands, key=lambda c: lm[c])
        meta = {"logp_mean": lm, "logp_sum": {c: r["logp_sum"] for c, r in zip(cands, res)},
                "n_tokens": {c: r["n_tokens"] for c, r in zip(cands, res)},
                "prompt_tokens": int(items[0]["spliced_len"] - items[0]["n_answer_tokens"]),
                "within_released_cap": bool(items[0]["within_released_cap"])}
        return best, meta


def _writer(out_root: Path, cond: str, shard: str) -> AnswerWriter:
    d = out_root / cond
    if shard:
        i, n = shard.split("/")
        w = AnswerWriter(d / "shards" / f"answers.{i}of{n}.jsonl")
    else:
        w = AnswerWriter(d / "answers.jsonl")
    main = d / "answers.jsonl"
    if shard and main.exists():
        for line in open(main):
            try:
                w.done.add(json.loads(line)["task_name"])
            except Exception:
                pass
    return w


def run(a):
    sc = CWScorer(kv_token_budget=a.kv_token_budget, long_mode=a.long_mode)
    print(f"[cw] chat model {CHAT_MODEL} loaded: {sc.s.manifest()}", flush=True)
    out_root = Path(a.out_root)
    for ds in a.dataset:
        ds = Path(ds)
        w = _writer(out_root, ds.name, a.shard)
        t0, n, buf = time.time(), 0, []

        def flush_short():
            if not buf:
                return
            flat, imgs, owner = [], [], []
            for k, (t, items, img) in enumerate(buf):
                for it in items:
                    flat.append(it); imgs.append(img); owner.append(k)
            res = sc.s.score(flat, imgs, token_budget=a.token_budget, max_batch=a.max_batch)
            for k, (t, items, img) in enumerate(buf):
                rr = [r for r, o in zip(res, owner) if o == k]
                best, meta = sc.pack(t.inputs["candidates"], items, rr)
                w.write(t.name, answer=best, raw=None, meta=meta)
            buf.clear()

        for t in iter_tasks(ds, skip=w.done, limit=a.limit, shard=a.shard):
            items, img, genes = sc.task_items(t)
            if genes is None and img is not None:
                buf.append((t, items, img))
                if sum(len(b[1]) for b in buf) >= a.flat_chunk:
                    flush_short()
            else:
                res = sc.score_long(items, img)
                best, meta = sc.pack(t.inputs["candidates"], items, res)
                w.write(t.name, answer=best, raw=None, meta=meta)
            n += 1
            if n % 100 == 0:
                print(f"[cw] {ds.name}: {n} tasks  {time.time() - t0:.0f}s  ({n / (time.time() - t0):.2f} tasks/s)",
                      flush=True)
        flush_short()
        w.close()
        print(f"[cw] {ds.name}: done {n} tasks in {time.time() - t0:.0f}s", flush=True)


def merge(out_root: Path):
    for d in sorted(p for p in out_root.iterdir() if (p / "shards").is_dir()):
        seen, rows = set(), []
        for p in [d / "answers.jsonl"] + sorted((d / "shards").glob("answers.*.jsonl")):
            if not p.exists():
                continue
            for line in open(p):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r["task_name"] not in seen:
                    seen.add(r["task_name"]); rows.append(line if line.endswith("\n") else line + "\n")
        tmp = d / "answers.jsonl.tmp"
        with open(tmp, "w") as fh:
            fh.writelines(rows)
        os.replace(tmp, d / "answers.jsonl")
        print(f"[cw] merged {d.name}: {len(rows)} answers")


def check(a):
    """prefix-KV scorer vs BioMirage's full-forward Scorer.score on the first --limit tasks of each dataset."""
    sc = CWScorer(kv_token_budget=a.kv_token_budget, long_mode=a.long_mode)
    rep = {}
    for ds in a.dataset:
        diffs, agree, n, tk, tf, dpk, agree_pk, tp = [], 0, 0, 0.0, 0.0, [], 0, 0.0
        for t in iter_tasks(Path(ds), limit=a.limit or 5):
            items, img, genes = sc.task_items(t)
            t1 = time.time(); r_kv = sc.score_task_kv(items, img); tk += time.time() - t1
            t1 = time.time(); r_pk = sc.score_task_packed(items, img); tp += time.time() - t1
            t1 = time.time()
            if img is None:
                r_full = []
                for it in items:  # text-only: plain forward of the LLaVA model's language model
                    r_full += _full_text(sc, it)
            else:
                r_full = sc.s.score(items, [img] * len(items), token_budget=a.token_budget, max_batch=8)
            tf += time.time() - t1
            d = [abs(x["logp_mean"] - y["logp_mean"]) for x, y in zip(r_kv, r_full)]
            diffs += d
            dpk += [abs(x["logp_mean"] - y["logp_mean"]) for x, y in zip(r_pk, r_full)]
            c = t.inputs["candidates"]
            agree += int(sc.pack(c, items, r_kv)[0] == sc.pack(c, items, r_full)[0])
            agree_pk += int(sc.pack(c, items, r_pk)[0] == sc.pack(c, items, r_full)[0])
            n += 1
        rep[Path(ds).name] = {"n_tasks": n, "max_abs_diff_logp_mean": float(max(diffs)) if diffs else None,
                              "mean_abs_diff": float(np.mean(diffs)) if diffs else None, "argmax_agree": agree,
                              "sec_kv": tk, "sec_full": tf,
                              "packed_max_abs_diff": float(max(dpk)) if dpk else None,
                              "packed_mean_abs_diff": float(np.mean(dpk)) if dpk else None,
                              "packed_argmax_agree": agree_pk, "sec_packed": tp}
    print(json.dumps(rep, indent=1))


def _full_text(sc, it):
    torch, ls = sc.torch, sc.ls
    with torch.inference_mode():
        ids = it["input_ids"].unsqueeze(0).to(sc.s.device)
        lab = it["labels"].unsqueeze(0).to(sc.s.device)
        out = sc.model(input_ids=ids, use_cache=False, return_dict=True)
        tgt = lab[:, 1:]
        pos = torch.nonzero(tgt[0] != ls.IGNORE_INDEX).flatten()
        lp = torch.log_softmax(out.logits[0, pos].float(), -1).gather(1, tgt[0, pos].unsqueeze(1)).squeeze(1)
        return [{"logp_sum": float(lp.sum()), "logp_mean": float(lp.mean()), "n_tokens": int(len(pos))}]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="*", default=[])
    ap.add_argument("--out_root", default=f"{R}/bm_runs/cellwhisperer/cellwhisperer-default")
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--token_budget", type=int, default=24000, help="BioMirage Scorer.score batching")
    ap.add_argument("--max_batch", type=int, default=64)
    ap.add_argument("--flat_chunk", type=int, default=4096, help="candidate items per Scorer.score call")
    ap.add_argument("--kv_token_budget", type=int, default=48000, help="(prefix+suffix) tokens x batch per KV chunk")
    ap.add_argument("--long_mode", choices=["packed", "kv"], default="kv",
                    help="gene-text prompts: kv = prefix KV cache replicated over candidate chunks (default, validated "
                         "against the full forward); packed = one forward holding all candidate suffixes under a 4-D "
                         "mask (faster for many candidates; run --check before relying on it)")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.merge:
        merge(Path(a.out_root))
    elif a.check:
        check(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
