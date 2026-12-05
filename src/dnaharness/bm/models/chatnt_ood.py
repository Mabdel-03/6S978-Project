"""ChatNT (InstaDeepAI/ChatNT) on family R's single-element questions of the OOD suite's sample.

Runs in R/envs/bm-chatnt with bm.models.chatnt's loader (the released PyTorch ChatNT, bf16, released tokenizers,
the released pipeline context, BioMirage's first-token scoring). ChatNT answers in a 512-token English window
with one 64-token slot per DNA sequence, so the shared prompt (bm.models.ood_prompt) does not fit; it gets each
single-element criterion as ONE question in its own training phrasing,

    "Does this regulatory element <DNA> drive high expression in erythroleukemia K562 cells?"

answered by the first answer token: accept if log p(" Yes") > log p(" No"). Single-element splits only:
`regcomp-atoms` (wt, shuf_dna; no_dna has no sequence to give) and `regcomp-leafatoms`. Through the leaf atoms,
bm.ood_compare reports ChatNT's DECOMPOSED accuracy on the composite splits -- ChatNT as the child of a harness
that composes exactly -- although ChatNT cannot take a composite task itself.
"""
from __future__ import annotations

import argparse
import json
import re
import time

from dnaharness.bm.models import ood_prompt as O
from dnaharness.bm.runner import AnswerWriter

_CRIT = re.compile(r"^element [A-Z]{3}\d drives (high|low) expression in (.+)$")


def question(criterion: str) -> str:
    m = _CRIT.match(criterion.strip())
    if not m:
        raise ValueError(f"not a single-element criterion: {criterion!r}")
    return f"Does this regulatory element <DNA> drive {m.group(1)} expression in {m.group(2)}?"


def main(argv=None):
    from dnaharness.bm.models.chatnt import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["regcomp-atoms", "regcomp-leafatoms"])
    ap.add_argument("--conditions", nargs="*", default=["wt", "shuf_dna"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    bm, m = load_model()
    tag = "chatnt"
    for ds, cond in O.plan(a.datasets):
        if cond not in a.conditions:
            continue
        w = AnswerWriter(O.out_path(ds, tag, cond))
        tasks = list(O.iter_sample(ds, cond, skip=w.done))[: a.limit or None]
        print(f"[{tag}] {ds}/{cond}: {len(tasks)} tasks ({len(w.done)} done) -> {w.path}", flush=True)
        t0 = time.time()
        for i in range(0, len(tasks), a.batch_size):
            batch = tasks[i:i + a.batch_size]
            qs = [question(t.inputs["criterion"]) for t in batch]
            seqs = [t.payload[t.inputs["elements"][0]["dna"]]["sequence"] for t in batch]
            rows, _ = m.first_token([bm.build_prompt(q) for q in qs], seqs)
            for t, q, r in zip(batch, qs, rows):
                margin = r["L_yes"] - r["L_no"]
                w.write(t.name, answer="accept" if margin > 0 else "reject",
                        raw=json.dumps({"L_yes": r["L_yes"], "L_no": r["L_no"]}),
                        meta={"question": q, "margin": margin, "condition": cond,
                              "n_bio_tokens": r["n_bio_tokens"], "bio_truncated": r["bio_truncated"]})
        w.close()
        print(f"[{tag}] {ds}/{cond}: done ({time.time() - t0:.0f}s)", flush=True)
    print(f"[{tag}] all done", flush=True)


if __name__ == "__main__":
    main()
