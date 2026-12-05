"""Shared task shape for the pairwise OOD-reasoning families (docs/OOD_REASONING_TASKS.md A1, A2, C).

A pairwise item presents k candidates that differ ONLY in their biological content, plus text that is
byte-identical across them, and asks which candidate wins on a measured quantity. Everything
family-specific -- where candidates come from, what is measured, how the prose reads -- stays in the
family's `tasks.py`. This module owns only the parts whose correctness is a property of the task
shape rather than of the data, which are exactly the parts that fail silently:

  assign_codes()             the opaque option vocabulary (see "Why codes" below)
  balanced_gold_positions()  positional balance by construction, block-local so a prefix is balanced too
  Condition                  the condition ladder: which channels each condition shows
  PairwiseWriter.emit()      handle assignment, inputs.json, gold/gold_b, index rows, TaskWriter.add

### Why codes, not "A"/"B" or "first"/"second"

Both obvious encodings are unsafe with the repo's scorers and both fail *silently* (the reasoning is
in `bm_scoring`'s docstring): `choice` with options ["A", "B"] scores "A protein B is better" as
**"A"** via the prefix rule, and `binary` with labels ("first", "second") returns **unmapped** for
"the first is less fit than the second". So candidates are named by short opaque codes and scored by
`pick`, whose failure mode is `mapped = False` -- visible in `collect`'s mapped rate -- never a
confident wrong answer.

A code is three letters plus a digit (`KIM4`, `ZOR7`). The digit is the point: no English word
contains one, so a code can never collide with the model's own prose. `assign_codes` additionally
refuses any code that occurs as a token in the item's own visible text, which covers collisions with
mutation strings, accessions and assay names that no blocklist would have anticipated.

Codes are keyed on `item_id` ALONE, never on the condition, so one item has the same option
vocabulary in every condition and `collect.summarize`'s `flip_rate` and `delta_vs_ref` stay
meaningful across the ladder.

### What the host keeps

`inputs.json` carries the codes, the handles and the shared text -- nothing that distinguishes the
answer. Candidate identities (variant names, donor provenance, measured values) go to
`_meta/index.jsonl` only. `emit` asserts that an index key never shadows a `TaskWriter` built-in,
because goprot corrupted its own `family` column that way.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from dnaharness.bm.bm_scoring import pick_tokens
from dnaharness.bm.harbor import TaskWriter

# Code alphabet. No 0/1 (confusable with O/I) and no Q (reads as part of "QU" digraphs).
_CONS = "BDFGHJKLMNPRSTVZ"
_VOW = "AEIOU"
_DIG = "23456789"
CODE_POOL: Tuple[str, ...] = tuple(f"{c1}{v}{c2}{d}" for c1 in _CONS for v in _VOW for c2 in _CONS
                                  for d in _DIG)                                        # 16*5*16*8 = 10240

# Set by TaskWriter.add itself; an `index` key that collides would overwrite it (goprot's `family` bug).
RESERVED_INDEX_KEYS = frozenset({"task_name", "task", "family", "item_id", "condition", "dataset",
                                 "split", "gold"})

ANSWER_BLOCK = """
Write your answer to `/logs/agent/answer.txt`: exactly one of the candidate codes ({codes}), and
nothing else on that line. Reasoning may come first, before a `</think>` tag or an `Answer:` line.
"""


def assign_codes(item_id: str, k: int, *, key: str = "", forbidden_text: Sequence[str] = ()) -> List[str]:
    """`k` distinct option codes for `item_id`: deterministic, condition-independent, and absent from
    the item's own visible text.

    `key` namespaces the draw (pass the family name) so two families' items with the same id do not
    get the same vocabulary. `forbidden_text` is every string the agent will see; any code occurring
    there as a token is skipped, so a code can never be confused with something in the prompt."""
    if k < 2:
        raise ValueError(f"a pairwise item needs k >= 2 candidates, got {k}")
    bad = {t for s in forbidden_text for t in pick_tokens(s)}
    seed = int(hashlib.sha256(f"{key}|{item_id}".encode()).hexdigest()[:16], 16)
    draw = random.Random(seed).sample(CODE_POOL, min(len(CODE_POOL), 32 + 8 * k))
    out = [c for c in draw if c.casefold() not in bad][:k]
    if len(out) < k:
        raise RuntimeError(f"could not draw {k} collision-free codes for {item_id!r}")
    return out


def balanced_gold_positions(item_ids: Sequence[str], k: int, *, seed: int = 0) -> Dict[str, int]:
    """Which presented slot holds the gold candidate, for each item -- balanced *by construction*
    rather than in expectation, so `gold_at_pos0` passes the gate exactly.

    Positions are permuted within consecutive blocks of k, not globally. Global shuffling would make
    a seeded screening prefix (configs/bm_gate.yaml `screen`) differently balanced from the full
    corpus it is a prefix of; block-local shuffling keeps every prefix balanced to within k-1 items
    and the full set exactly, which is what lets the screen stand in for the build."""
    rng = random.Random(seed)
    out: Dict[str, int] = {}
    ids = list(item_ids)
    for s in range(0, len(ids), k):
        blk = list(range(k))
        rng.shuffle(blk)
        for iid, p in zip(ids[s:s + k], blk):
            out[iid] = p
    return out


@dataclass(frozen=True)
class Candidate:
    """One side of a comparison. `bio` is what the encoder reads; `shuf` is its content-destroyed
    counterpart (the family scrambles it, since protein and DNA scramble differently)."""
    cid: str                       # host-only identity: variant name, domain id, sequence hash
    bio: str
    shuf: str = ""
    value: Optional[float] = None  # the measured quantity, host-only
    meta: dict = field(default_factory=dict)
    # Optional decomposition: biological content of the pieces this candidate is composed of (e.g. the
    # single mutants of a multi-mutant). Each part becomes its own handle under the candidate's
    # `parts`, which is what lets a recursive harness issue one sub-call per piece.
    parts: Tuple[str, ...] = ()
    parts_shuf: Tuple[str, ...] = ()


@dataclass
class PairItem:
    item_id: str
    candidates: Tuple[Candidate, ...]   # in PRESENTED order; slot i is what the agent sees i-th
    answer_slot: int                    # the winning slot
    text: Dict[str, str] = field(default_factory=dict)        # shown by default, identical across candidates
    extra_text: Dict[str, str] = field(default_factory=dict)  # available to conditions that add it
    cluster: str = ""                   # grouping key for probes and bootstraps (assay, domain, family)
    index: Dict[str, object] = field(default_factory=dict)    # host-only extras
    shared_bio: Dict[str, str] = field(default_factory=dict)  # bio inputs common to all candidates (wild type)
    shared_bio_shuf: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not 0 <= self.answer_slot < len(self.candidates):
            raise ValueError(f"{self.item_id}: answer_slot {self.answer_slot} outside 0..{len(self.candidates) - 1}")

    @property
    def k(self) -> int:
        return len(self.candidates)


@dataclass(frozen=True)
class Condition:
    """One rung of the ladder. `bio` says where each candidate's biological content comes from:

      wt    intact
      shuf  the candidate's own `shuf` content (sequence content destroyed, length and composition kept)
      x     removed entirely -- the construction check, which MUST score at chance
      swap  one slot's content replaced from a donor; carries `gold_b`
    """
    name: str
    bio: str = "wt"
    drop_text: Tuple[str, ...] = ()     # text fields hidden in this condition
    add_text: Tuple[str, ...] = ()      # fields promoted from `extra_text` (A1's named substitutions)

    def __post_init__(self):
        if self.bio not in ("wt", "shuf", "x", "swap"):
            raise ValueError(f"{self.name}: bio must be wt/shuf/x/swap, got {self.bio!r}")

    @property
    def needs_gold_b(self) -> bool:
        return self.bio == "swap"


@dataclass(frozen=True)
class Swap:
    """A conflict: one slot's biological content comes from elsewhere, so the biological input and
    the item's own record now imply different winners.

    `answer_slot` is what the SUBSTITUTED biology implies (scored as `gold`, i.e. collect's
    `follow_bio_A`); `stale_slot` is what the unmodified item implied (`gold_b`, `follow_text_B`).
    Keeping that orientation is what makes `collect.summarize`'s conflict columns mean what their
    names say -- goprot set `gold` to the ESM3 source for the same reason."""
    slot: int
    bio: str
    donor_id: str
    answer_slot: int
    stale_slot: int
    parts: Tuple[str, ...] = ()            # the donor's decomposition, when candidates carry parts


# Stock ladder. A family may extend it (A1 adds a text-cue rung, A3 replaces it) but these four names
# are the ones configs/bm_gate.yaml and docs/OOD_REASONING_TASKS.md refer to.
LADDER: Tuple[Condition, ...] = (
    Condition("wt", bio="wt"),
    Condition("shuf_bio", bio="shuf"),
    Condition("no_bio", bio="x"),
    Condition("conf_swap", bio="swap"),
)


class PairwiseWriter:
    """TaskWriter wrapper that emits one pairwise item in one condition.

        pw = PairwiseWriter("dms", kind="PROT", bio_key="protein", text_keys=("assay", "mutations"),
                            instruction=my_instruction_fn)
        pos = balanced_gold_positions([it.item_id for it in items], k=2, seed=G.SEED)
        for it in items:
            for cond in LADDER:
                pw.emit(it, cond, swap=swaps.get(it.item_id) if cond.needs_gold_b else None)
        pw.close()

    `instruction(item, codes, shown_text, condition)` returns the markdown the agent reads; prose
    stays in the family. `scorer` is `pick` for k-way choice or `rank` for an ordering.
    """

    def __init__(self, family: str, *, kind: str, bio_key: str, text_keys: Sequence[str],
                 instruction: Callable[[PairItem, List[str], Dict[str, str], Condition], str],
                 scorer: str = "pick", access: str = "eval", overwrite: bool = False,
                 out_dir=None, code_key: Optional[str] = None, **writer_kw):
        if kind != kind.upper():
            raise ValueError(f"handle kind must be uppercase, got {kind!r}")
        if scorer not in ("pick", "rank"):
            raise ValueError(f"pairwise families score with pick or rank, not {scorer!r}")
        self.family, self.kind, self.bio_key, self.scorer = family, kind, bio_key, scorer
        self.text_keys = tuple(text_keys)
        self.shared_keys = tuple(writer_kw.pop("shared_keys", ()))
        self.instruction = instruction
        self.code_key = code_key or family
        self.w = TaskWriter(family, access=access, overwrite=overwrite, out_dir=out_dir, **writer_kw)
        self.codes: Dict[str, List[str]] = {}
        self.n_emitted = 0

    def allowed_input_keys(self) -> frozenset:
        return frozenset({"candidates", *self.text_keys, *self.shared_keys})

    def item_codes(self, item: PairItem) -> List[str]:
        """Cached per item, so every condition of one item shares a vocabulary."""
        c = self.codes.get(item.item_id)
        if c is None:
            visible = [str(v) for v in item.text.values()] + [str(v) for v in item.extra_text.values()]
            c = self.codes[item.item_id] = assign_codes(item.item_id, item.k, key=self.code_key,
                                                        forbidden_text=visible)
        return c

    def shown_text(self, item: PairItem, cond: Condition) -> Dict[str, str]:
        out = {k: v for k, v in item.text.items() if k not in cond.drop_text}
        for k in cond.add_text:
            out[k] = item.extra_text[k]
        unknown = set(out) - self.allowed_input_keys()
        if unknown:
            raise ValueError(f"{item.item_id}/{cond.name}: text fields {sorted(unknown)} not in text_keys")
        return out

    def _bio_for(self, item: PairItem, cond: Condition, swap: Optional[Swap]) -> List[Optional[str]]:
        if cond.bio == "x":
            return [None] * item.k
        if cond.bio == "shuf":
            for i, c in enumerate(item.candidates):
                if not c.shuf:
                    raise ValueError(f"{item.item_id}: candidate {i} has no `shuf` content for {cond.name}")
            return [c.shuf for c in item.candidates]
        seqs: List[Optional[str]] = [c.bio for c in item.candidates]
        if cond.bio == "swap":
            if swap is None:
                raise ValueError(f"{item.item_id}/{cond.name}: a swap condition needs a Swap")
            seqs[swap.slot] = swap.bio
        return seqs

    def _parts_for(self, item: PairItem, cond: Condition, swap: Optional[Swap]) -> List[Tuple[str, ...]]:
        if cond.bio == "x":
            return [()] * item.k
        if cond.bio == "shuf":
            return [c.parts_shuf or () for c in item.candidates]
        out = [c.parts for c in item.candidates]
        if cond.bio == "swap" and swap is not None:
            out[swap.slot] = swap.parts
        return out

    def emit(self, item: PairItem, cond: Condition, *, swap: Optional[Swap] = None,
             split: str = "eval") -> str:
        codes = self.item_codes(item)
        shown = self.shown_text(item, cond)
        seqs = self._bio_for(item, cond, swap)

        cands, payload = [], {}
        parts_all = self._parts_for(item, cond, swap)
        for i, (code, seq) in enumerate(zip(codes, seqs)):
            entry = {"code": code}
            if seq is not None:
                h = self.w.handle(self.kind, item.item_id, code, hashlib.sha1(seq.encode()).hexdigest())
                entry[self.bio_key] = h
                payload[h] = {"kind": self.bio_key, "sequence": seq, "code": code, "slot": i,
                              "bio_source": cond.bio}
                if parts_all[i]:
                    ph = []
                    for j, pseq in enumerate(parts_all[i]):
                        hh = self.w.handle(self.kind, item.item_id, f"{code}.part{j}",
                                           hashlib.sha1(pseq.encode()).hexdigest())
                        payload[hh] = {"kind": "part", "sequence": pseq, "code": code, "slot": i, "part": j,
                                       "bio_source": cond.bio}
                        ph.append(hh)
                    entry["parts"] = ph
            cands.append(entry)
        shared_inputs = {}
        if cond.bio != "x":
            for key, seq in item.shared_bio.items():
                sq = item.shared_bio_shuf.get(key, seq) if cond.bio == "shuf" else seq
                hh = self.w.handle(self.kind, item.item_id, f"shared.{key}", hashlib.sha1(sq.encode()).hexdigest())
                payload[hh] = {"kind": key, "sequence": sq, "bio_source": cond.bio}
                shared_inputs[key] = hh
        inputs = {**shared_inputs, "candidates": cands, **shown}

        ans_slot = swap.answer_slot if (cond.bio == "swap" and swap) else item.answer_slot
        gold = self._gold(codes, ans_slot)
        idx: Dict[str, object] = {
            "cand_codes": codes, "cand_ids": [c.cid for c in item.candidates],
            "cand_values": [c.value for c in item.candidates], "k": item.k,
            "answer_code": gold["answer"] if self.scorer == "pick" else gold["order"][0],
            "answer_slot": ans_slot, "item_answer_slot": item.answer_slot,
            "bio_source": cond.bio, "cluster": item.cluster or item.item_id,
            "swap_slot": swap.slot if swap else None, "swap_donor": swap.donor_id if swap else None,
            **item.index}
        bad = set(idx) & RESERVED_INDEX_KEYS
        if bad:
            raise ValueError(f"{item.item_id}: index keys {sorted(bad)} would overwrite TaskWriter built-ins")
        if cond.needs_gold_b:
            idx["gold_b"] = self._gold(codes, swap.stale_slot)       # swap is non-None: _bio_for checked

        self.w.add(condition=cond.name, item_id=item.item_id, inputs=inputs, gold=gold,
                   instruction=self.instruction(item, codes, shown, cond),
                   solution=gold["answer"] if self.scorer == "pick" else " ".join(gold["order"]),
                   payload=payload, index=idx, split=split)
        self.n_emitted += 1
        return cond.name

    def _gold(self, codes: Sequence[str], answer_slot: int) -> dict:
        if self.scorer == "pick":
            return {"scorer": "pick", "answer": codes[answer_slot], "options": list(codes)}
        order = [codes[answer_slot]] + [c for i, c in enumerate(codes) if i != answer_slot]
        return {"scorer": "rank", "order": order, "options": list(codes)}

    def close(self) -> dict:
        res = self.w.close()
        return {**res, "emitted": self.n_emitted, "scorer": self.scorer}


def manifest_rows(items: Sequence[PairItem], codes: Optional[Dict[str, List[str]]] = None) -> List[dict]:
    """One row per item for `manifest.parquet` (contract point 1). Lists are JSON-encoded, because a
    ragged object column round-trips through parquet unreliably."""
    rows = []
    for it in items:
        rows.append({"item_id": it.item_id, "k": it.k, "answer_slot": it.answer_slot,
                     "cluster": it.cluster or it.item_id,
                     "cand_ids": json.dumps([c.cid for c in it.candidates]),
                     "cand_values": json.dumps([c.value for c in it.candidates]),
                     "codes": json.dumps((codes or {}).get(it.item_id, [])),
                     "text": json.dumps(it.text), "extra_text": json.dumps(it.extra_text),
                     "index": json.dumps(it.index, default=str)})
    return rows
