"""Prompts for native (encoder-reading) models on the OOD compositional suite, and the fixed model-comparison
sample (results/bm/ood_suite/sample.json, built by `python -m dnaharness.bm.ood_sample`).

Stdlib only: every model runner imports this from its own environment (bm-brp, serve, bm-chatnt, ...).

A native model reads each biological input through its own encoder, so a prompt is a list of SEGMENTS:

    ("text", str) | ("protein", amino-acid sequence) | ("dna", nucleotide sequence)

The rule that keeps arms comparable: the TEXT a native model sees is the text-only arm's prompt
(`bm.models.text_llm.prompt_for`: instruction.md, inputs.json inlined, "answer directly"), unchanged, preceded by
one labelled slot per biological input. Each slot is introduced by a line naming its handle and its code
("<PROT:...> (candidate DEJ9):"), which binds the encoded sequence to the handle the criterion and inputs.json
use. So a native arm and the text-only arm differ ONLY in whether an encoder sees the sequences, and
`wt - shuf` / `wt - no_bio` are within-item, within-arm differences.

Single-pass native models get no `parts` handles for family M by default (the per-substitution parts exist for
harnesses that decompose; a one-call model would see up to 19 proteins). With parts dropped, the instruction's
`parts` sentence and the inputs.json `parts` lists are removed as well, so no text refers to an absent slot.
`as_text` renders the same segments with the raw sequences written out, for general LLMs that read sequences
as text (the "sequence-as-text" arm).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
REPO = Path(__file__).resolve().parents[4]
SAMPLE = REPO / "results" / "bm" / "ood_suite" / "sample.json"

Segment = Tuple[str, str]
_PARTS_SENTENCE = re.compile(r", and `parts`: [^\n]*")


def bio_entries(inputs: dict, parts: bool = False) -> List[Tuple[str, str, str]]:
    """(handle, kind, label) for every biological input of a task, in reading order. kind: protein | dna."""
    out = []
    if isinstance(inputs.get("protein"), str):
        out.append((inputs["protein"], "protein", "the protein"))
    for p in inputs.get("proteins") or []:
        if p.get("protein"):
            out.append((p["protein"], "protein", f"protein {p['code']}"))
    if inputs.get("wildtype"):
        out.append((inputs["wildtype"], "protein", "the wild-type protein"))
    for c in inputs.get("candidates") or []:
        if c.get("variant"):
            out.append((c["variant"], "protein", f"candidate {c['code']}"))
        if parts:
            for j, h in enumerate(c.get("parts") or []):
                out.append((h, "protein", f"candidate {c['code']}, single-substitution part {j + 1}"))
    for e in inputs.get("elements") or []:
        if e.get("dna"):
            out.append((e["dna"], "dna", f"element {e['code']}"))
    return out


def text_prompt(instruction: str, inputs: dict, parts: bool = False) -> str:
    """The text-only arm's prompt (bm.models.text_llm.prompt_for), with `parts` removed when not shown."""
    if not parts and any(c.get("parts") for c in inputs.get("candidates") or []):
        instruction = _PARTS_SENTENCE.sub(".", instruction)
        inputs = dict(inputs, candidates=[{k: v for k, v in c.items() if k != "parts"} for c in inputs["candidates"]])
    return (f"{instruction}\n\nThe contents of `/app/inputs.json` are:\n\n```json\n"
            f"{json.dumps(inputs, indent=1)}\n```\n\nYou cannot read files or run code; answer directly.")


def segments(task, parts: bool = False) -> List[Segment]:
    """Labelled biological slots, then the text-only prompt. `task` is a bm.runner.Task."""
    instr = (Path(task.dir) / "instruction.md").read_text()
    ents = bio_entries(task.inputs, parts)
    segs: List[Segment] = []
    if ents:
        kinds = sorted({k for _, k, _ in ents})
        what = " and ".join({"protein": "protein", "dna": "DNA"}[k] for k in kinds)
        segs.append(("text", f"The {what} sequences behind the task's handles, read by your {what} encoder:"))
        for h, kind, label in ents:
            segs.append(("text", f"{h} ({label}):"))
            segs.append((kind, task.payload[h]["sequence"]))
    segs.append(("text", text_prompt(instr, task.inputs, parts)))
    return segs


def n_bio(segs: List[Segment]) -> int:
    return sum(1 for k, _ in segs if k != "text")


_HEADER_ENC = re.compile(r", read by your [A-Za-z ]+ encoder:$")


def as_text(segs: List[Segment]) -> str:
    """Segments with the sequences written out as text (for models that read raw sequences)."""
    return "\n".join(_HEADER_ENC.sub(":", s) if i == 0 and k == "text" else s for i, (k, s) in enumerate(segs))


# -- the fixed comparison sample ---------------------------------------------------------------------------------

def sample_names(dataset: str, condition: str, path: Path = SAMPLE) -> List[str]:
    """Task names of the sample for dataset (e.g. 'rulecomp-flat-ood') and condition."""
    return json.load(open(path))[dataset][condition]


def sample_conditions(dataset: str, path: Path = SAMPLE) -> List[str]:
    return list(json.load(open(path))[dataset])


def iter_sample(dataset: str, condition: str, skip: Iterable[str] = (), path: Path = SAMPLE) -> Iterator:
    """bm.runner.Task objects for the sampled tasks of one dataset/condition, reading only those dirs."""
    from dnaharness.bm.runner import Task, _handles, load_payload
    fam_dir = ROOT / "datasets" / f"bm-{dataset}"
    payload = load_payload(fam_dir)
    skip = set(skip)
    for name in sample_names(dataset, condition, path):
        if name in skip:
            continue
        tdir = fam_dir / condition / name
        inputs = json.loads((tdir / "environment" / "inputs.json").read_text())
        pl = {h: payload[h] for h in _handles(inputs) if h in payload}
        yield Task(name=name, dataset=condition, inputs=inputs, payload=pl, dir=tdir)


def out_path(dataset: str, tag: str, condition: str, shard: str = "") -> Path:
    """R/bm_runs/<dataset>/<tag>/<condition>/answers[.s<i>of<n>].jsonl -- the layout bm.collect scores."""
    fn = "answers.jsonl" if not shard else f"answers.s{shard.replace('/', 'of')}.jsonl"
    return ROOT / "bm_runs" / dataset / tag / condition / fn


PROTEIN_DATASETS = ["rulecomp-atoms", "rulecomp-flat-id", "rulecomp-flat-ood", "rulecomp-nested",
                    "rulecomp-relational", "rulecomp-leafatoms", "mutcomp-singles", "mutcomp-k2", "mutcomp-deep"]
DNA_DATASETS = ["regcomp-atoms", "regcomp-pairs-id", "regcomp-pairs-ood", "regcomp-triads", "regcomp-leafatoms"]
SINGLE_PROTEIN = ["rulecomp-atoms", "rulecomp-flat-id", "rulecomp-flat-ood", "rulecomp-nested", "rulecomp-leafatoms"]


def plan(datasets: List[str], path: Path = SAMPLE) -> List[Tuple[str, str]]:
    """(dataset, condition) pairs, reference condition first within each dataset."""
    s = json.load(open(path))
    return [(d, c) for d in datasets for c in s[d]]
