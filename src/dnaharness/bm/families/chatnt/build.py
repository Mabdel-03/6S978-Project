"""Build bm-chatnt: eval manifest, probe train pool, 3-class answer templates, and the Harbor tasks.

    python -m dnaharness.bm.families.chatnt.build manifest          # R/bm/chatnt/{manifest,conditions,probe_train}.parquet
    python -m dnaharness.bm.families.chatnt.build harbor [--tasks ...] [--overwrite]   # R/datasets/bm-chatnt/

Eval selection (test split of each task):
  * the three BioMirage tasks: bio-mirage's build_examples.select verbatim (rng = default_rng(0) shared across
    donors -> acceptors -> TATA, <= 1,000 queries per class), so the 4,578 paper queries are reproduced;
  * every other classification task: the same rule with a per-task seeded RNG, balanced classes,
    <= 2,000 // n_classes queries per class.
Probe train pool: the task's TRAIN split, balanced classes, <= 20,000 // n_classes per class (seeded).
Shuffles: bio-mirage shuffle_mono(seq, rng_for(seed, sample_id, 0)) and shuffle_dinuc(seq, rng_for(0, sample_id, 1)).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import zlib
from collections import Counter
from typing import Dict, List

import numpy as np
import pandas as pd

from dnaharness.bm.families.chatnt import common as C


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def n_bio_tokens(seq: str) -> int:
    """Token count of NT-v2's 6-mer tokenizer incl. <cls> (non-overlapping 6-mers, leftover bases as 1-mers)."""
    return 1 + len(seq) // 6 + len(seq) % 6


def load_split(task: str, split: str) -> pd.DataFrame:
    df = pd.read_parquet(C.raw_dir() / task / f"{split}.parquet")
    assert (df.task == task).all() and (df.task_modality == "DNA").all()
    assert (df.task_type == "classification").all(), task
    ex = [json.loads(s) for s in df.exchanges]
    assert all(len(e) == 2 and e[0]["role"] == "USER" and e[1]["role"] == "ASSISTANT" for e in ex)
    lab = [json.loads(v) for v in df.label]
    assert all(isinstance(v, list) and len(v) == 1 for v in lab)
    df = df.assign(question=[e[0]["message"] for e in ex], answer_text=[e[1]["message"] for e in ex],
                   label_raw=[v[0] for v in lab])
    df = df.sort_values("sample_id").reset_index(drop=True)
    assert df.sample_id.is_unique, task
    assert (df.question.str.count("<DNA>") == 1).all(), task
    assert set(df.label_raw) == set(C.options_for(task)), (task, set(df.label_raw))
    return df


def _select_balanced(df: pd.DataFrame, rng: np.random.Generator, per_class_cap: int, labels: List[str]):
    counts = df.label_raw.value_counts().to_dict()
    n = min(min(counts.values()), per_class_cap)
    keep = []
    for lab in labels:
        idx = df.index[df.label_raw == lab].to_numpy()
        if len(idx) > n:
            idx = np.sort(rng.choice(idx, size=n, replace=False))
        keep.append(idx)
    return df.loc[np.sort(np.concatenate(keep))].reset_index(drop=True), counts, n


def select_eval(task: str, df: pd.DataFrame, paper_rng: np.random.Generator):
    """bio-mirage build_examples.select for the paper tasks (labels visited Yes then No, shared RNG)."""
    if task in C.PAPER_TASKS:
        return _select_balanced(df, paper_rng, 1000, ["yes", "no"])
    labels = sorted(C.options_for(task))
    rng = np.random.default_rng([C.SELECT_SEED, zlib.crc32(task.encode())])
    return _select_balanced(df, rng, C.MAX_EVAL_ITEMS // len(labels), labels)


def condition_sequences(bm, seq: str, sample_id: int, task: str) -> Dict[str, tuple]:
    """condition -> (sequence, shuffle_seed, degenerate)."""
    out = {"wt": (seq, None, False)}
    for s, name in zip(C.SHUFFLE_SEEDS, ["shuf_dna", "shuf_dna_s1", "shuf_dna_s2"]):
        if name in C.conditions_for(task):
            x = bm.shuffle_mono(seq, bm.rng_for(s, sample_id, 0))
            out[name] = (x, s, x == seq)
    if "shuf_dinuc" in C.conditions_for(task):
        x = bm.shuffle_dinuc(seq, bm.rng_for(C.DINUC_SEED, sample_id, 1))
        out["shuf_dinuc"] = (x, C.DINUC_SEED, x == seq)
    return out


def build_manifest():
    bm = C.bio_mirage_common()
    out = C.bm_dir()
    out.mkdir(parents=True, exist_ok=True)
    paper_rng = np.random.default_rng(C.SELECT_SEED)
    man_rows, cond_rows, train_parts, qc, templates = [], [], [], {}, {}
    # paper tasks first, in bio-mirage's order, so the shared RNG draws exactly as in build_examples.py
    order = C.PAPER_TASKS + [t for t in C.CLASSIFICATION_TASKS if t not in C.PAPER_TASKS]
    for task in order:
        t0 = time.time()
        te = load_split(task, "test")
        tr = load_split(task, "train")
        opts = C.options_for(task)
        sel, counts, n = select_eval(task, te, paper_rng)
        train_seqs = set(tr.sequence)
        # probe train pool: balanced, seeded, <= MAX_TRAIN_ITEMS
        labels = sorted(opts)
        rng_tr = np.random.default_rng([C.TRAIN_SEED, zlib.crc32(task.encode())])
        trs, tr_counts, n_tr = _select_balanced(tr, rng_tr, C.MAX_TRAIN_ITEMS // len(labels), labels)
        train_parts.append(pd.DataFrame({
            "item_id": [f"{task}:train:{int(s)}" for s in trs.sample_id], "task": task, "split": "train",
            "sample_id": trs.sample_id.astype(int), "question": trs.question, "label_raw": trs.label_raw,
            "gold": trs.label_raw.map(opts), "sequence": trs.sequence}))
        # 3-class likelihood templates: the most frequent train answers of each class
        if C.is_multiclass(task):
            templates[task] = {}
            for lab in labels:
                vc = Counter(tr.answer_text[tr.label_raw == lab])
                top = sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[:C.N_TEMPLATES_PER_CLASS]
                templates[task][lab] = [a for a, _ in top]
        for _, r in sel.iterrows():
            sid = int(r.sample_id)
            iid = f"{task}:{sid}"
            seq = r.sequence
            man_rows.append({
                "item_id": iid, "task": task, "split": "test", "sample_id": sid, "question": r.question,
                "answer_text": r.answer_text, "label_raw": r.label_raw, "gold": opts[r.label_raw],
                "n_classes": len(opts), "sequence": seq, "seq_len": len(seq),
                "gc": sum(c in "GCgc" for c in seq) / len(seq), "fasta_header": r.fasta_header,
                "in_paper": task in C.PAPER_TASKS, "seq_in_train": seq in train_seqs,
                "n_bio_tokens": n_bio_tokens(seq), "bio_truncated": n_bio_tokens(seq) > C.BIO_MAX_TOKENS,
                "cluster": iid})
            for cond, (x, s, deg) in condition_sequences(bm, seq, sid, task).items():
                cond_rows.append({"item_id": iid, "task": task, "condition": cond, "shuffle_seed": s,
                                  "sequence": x, "sequence_hash": sha(x), "degenerate": bool(deg)})
        m = [r for r in man_rows if r["task"] == task]
        qc[task] = {"n_test": int(len(te)), "test_counts": {k: int(v) for k, v in counts.items()},
                    "n_per_class": int(n), "n_selected": len(m), "n_train": int(len(tr)),
                    "train_counts": {k: int(v) for k, v in tr_counts.items()}, "n_train_pool": int(len(trs)),
                    "n_unique_questions_test": int(te.question.nunique()),
                    "n_selected_seq_in_train": int(sum(r["seq_in_train"] for r in m)),
                    "n_bio_truncated": int(sum(r["bio_truncated"] for r in m)),
                    "seq_len": [int(te.sequence.str.len().min()), int(te.sequence.str.len().max())]}
        print(f"{task}: test {len(te)} {counts} -> {len(m)} ({n}/class); train pool {len(trs)}; "
              f"seq_in_train {qc[task]['n_selected_seq_in_train']}; truncated {qc[task]['n_bio_truncated']} "
              f"[{time.time() - t0:.1f}s]", flush=True)
    man = pd.DataFrame(man_rows)
    cond = pd.DataFrame(cond_rows)
    cond["shuffle_seed"] = cond["shuffle_seed"].astype("Int64")
    train = pd.concat(train_parts, ignore_index=True)
    assert man.item_id.is_unique and train.item_id.is_unique
    paper = man[man.in_paper]
    assert len(paper) == 4578, len(paper)                      # BioMirage: 2,000 + 2,000 + 578
    man.to_parquet(out / "manifest.parquet", index=False)
    cond.to_parquet(out / "conditions.parquet", index=False)
    train.to_parquet(out / "probe_train.parquet", index=False)
    (out / "answer_templates.json").write_text(json.dumps(templates, indent=1))
    qc_all = {"tasks": qc, "n_eval_items": int(len(man)), "n_condition_rows": int(len(cond)),
              "n_train_pool": int(len(train)), "select_seed": C.SELECT_SEED, "train_seed": C.TRAIN_SEED,
              "shuffle_seeds": list(C.SHUFFLE_SEEDS), "dinuc_seed": C.DINUC_SEED,
              "data": {"id": C.DATA_ID, "revision": C.DATA_REV},
              "degenerate_by_condition": cond.groupby("condition").degenerate.sum().astype(int).to_dict()}
    (out / "manifest_qc.json").write_text(json.dumps(qc_all, indent=1))
    print(f"manifest: {len(man)} eval items ({len(paper)} paper), {len(cond)} condition rows, "
          f"{len(train)} probe-train rows -> {out}")
    return qc_all


INSTRUCTION = """# {title}

The inputs for this question are in the JSON file `/task/inputs.json`. It contains:
- `question`: the question, in the wording of ChatNT's instruction data. `<DNA>` marks where the DNA
  sequence goes.
- `dna`: an opaque handle standing for that DNA sequence.
- `answer_options`: the allowed answers.

Answer the question about the DNA sequence.

When you are done, write ONLY one of the `answer_options`, exactly as written, to `/logs/agent/answer.txt`,
for example:

    echo "{example}" > /logs/agent/answer.txt

Then finish.
"""
TITLES = {"NT_enhancers_types": "Is there an enhancer in this DNA sequence, and how strong is it?",
          "NT_splice_sites_all": "Is there an acceptor or donor splice site in this DNA sequence?"}


def write_harbor(tasks: List[str] = None, overwrite: bool = False):
    from dnaharness.bm.harbor import TaskWriter
    man = pd.read_parquet(C.bm_dir() / "manifest.parquet")
    cond = pd.read_parquet(C.bm_dir() / "conditions.parquet")
    tasks = tasks or C.CLASSIFICATION_TASKS
    w = TaskWriter(C.FAMILY, access="eval", overwrite=overwrite, memory_mb=2048)
    by_item = {k: g for k, g in cond[cond.task.isin(tasks)].groupby("item_id")}
    t0 = time.time()
    n = 0
    for task in tasks:
        opts = C.options_for(task)
        olist = list(opts.values())
        title = TITLES.get(task, "Answer a yes/no question about a DNA sequence")
        instr = INSTRUCTION.format(title=title, example=olist[0])
        for _, r in man[man.task == task].iterrows():
            for _, c in by_item[r.item_id].iterrows():
                h = w.handle("DNA", r.item_id, "dna", c.sequence_hash)
                inputs = {"task_kind": f"chatnt/{task}", "question": r.question, "dna": h,
                          "answer_options": olist}
                if C.is_multiclass(task):
                    gold = {"scorer": "choice", "answer": r.gold, "options": olist}
                else:
                    gold = {"scorer": "binary", "answer": r.gold, "labels": ["yes", "no"]}
                w.add(condition=c.condition, item_id=r.item_id, inputs=inputs, gold=gold, instruction=instr,
                      solution=r.gold, payload={h: {"kind": "dna", "sequence": c.sequence,
                                                    "sequence_hash": c.sequence_hash}},
                      index={"task_id": task, "sample_id": int(r.sample_id), "label_raw": r.label_raw,
                             "n_classes": int(r.n_classes), "in_paper": bool(r.in_paper),
                             "shuffle_seed": None if pd.isna(c.shuffle_seed) else int(c.shuffle_seed),
                             "degenerate": bool(c.degenerate), "cluster": r.item_id})
                n += 1
        print(f"{task}: {n} tasks so far [{time.time() - t0:.0f}s]", flush=True)
    res = w.close()
    print(json.dumps(res))
    return res


def train_question(task: str) -> str:
    """The most frequent question of the task's TRAIN split (ties: alphabetical); label-independent."""
    tr = load_split(task, "train")
    vc = tr.question.value_counts()
    top = vc[vc == vc.max()].index
    return sorted(top)[0]


def write_harbor_trainq(tasks: List[str] = None, overwrite: bool = False):
    """Side condition `wt_trainq`: intact DNA, but the question replaced by one fixed in-distribution (train)
    paraphrase of the task. Every test question of ChatNT_training_data is a paraphrase never seen in training;
    this checks how much of ChatNT's score depends on that."""
    from dnaharness.bm.harbor import TaskWriter
    man = pd.read_parquet(C.bm_dir() / "manifest.parquet")
    cond = pd.read_parquet(C.bm_dir() / "conditions.parquet")
    wt = cond[cond.condition == "wt"].set_index("item_id")
    tasks = tasks or C.CLASSIFICATION_TASKS
    w = TaskWriter(C.FAMILY, access="eval", overwrite=overwrite, memory_mb=2048)
    tq = {}
    for task in tasks:
        q = tq[task] = train_question(task)
        opts = C.options_for(task)
        olist = list(opts.values())
        instr = INSTRUCTION.format(title=TITLES.get(task, "Answer a yes/no question about a DNA sequence"),
                                   example=olist[0])
        for _, r in man[man.task == task].iterrows():
            c = wt.loc[r.item_id]
            h = w.handle("DNA", r.item_id, "dna", c.sequence_hash)
            inputs = {"task_kind": f"chatnt/{task}", "question": q, "dna": h, "answer_options": olist}
            gold = ({"scorer": "choice", "answer": r.gold, "options": olist} if C.is_multiclass(task)
                    else {"scorer": "binary", "answer": r.gold, "labels": ["yes", "no"]})
            w.add(condition="wt_trainq", item_id=r.item_id, inputs=inputs, gold=gold, instruction=instr,
                  solution=r.gold, payload={h: {"kind": "dna", "sequence": c.sequence,
                                                "sequence_hash": c.sequence_hash}},
                  index={"task_id": task, "sample_id": int(r.sample_id), "label_raw": r.label_raw,
                         "n_classes": int(r.n_classes), "in_paper": bool(r.in_paper), "shuffle_seed": None,
                         "degenerate": False, "cluster": r.item_id, "question_used": q})
        print(f"{task}: trainq = {q!r}", flush=True)
    (C.bm_dir() / "train_questions.json").write_text(json.dumps(tq, indent=1))
    res = w.close()
    print(json.dumps(res))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["manifest", "harbor", "harbor_trainq"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.step == "manifest":
        build_manifest()
    elif a.step == "harbor_trainq":
        write_harbor_trainq(a.tasks, a.overwrite)
    else:
        write_harbor(a.tasks, a.overwrite)


if __name__ == "__main__":
    main()
