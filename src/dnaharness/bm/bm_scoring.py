"""Self-contained scorers for the BioMirage-survey task families (stdlib only).

Copied into every task's tests/ dir as `bm_scoring.py` and imported by tests/score.py (the in-sandbox
convenience verifier). The host imports the same file (dnaharness.bm.bm_scoring) for authoritative per-task
scores; corpus-level metrics that need extra packages (CAFA F_max, BERTScore) are computed on the host by
dnaharness.bm.collect from the per-task predictions returned here.

gold.json carries `scorer` plus the scorer's fields:
  choice   {"answer": str, "options": [str, ...]}         closed-set answer (cell type, gene, disease, ...)
  binary   {"answer": str, "labels": [str, str]}          exactly one of two words (yes/no, ...)
  go_set   {"terms": [GO ids]}                            predicted GO ids parsed from the answer
  text     {"reference": str}                             free text (description); validity only here
  pick     {"answer": str, "options": [str, ...]}         one of k short OPAQUE tokens (2026-11-27)
  rank     {"order": [str, ...], "options": [str, ...]}   an ordering of k opaque tokens (2026-11-27)

`pick`/`rank` exist for the OOD-reasoning families (docs/OOD_REASONING_TASKS.md), whose items are
comparisons between k candidates. They are deliberately NOT `choice`: `map_choice`'s cascade is tuned
for long natural-language class names, and with short options it mis-maps. With options ["A", "B"] the
answer "A protein B is better" normalises to "a protein b is better", both options are contained, the
longest-contained tie-break fails (both length 1), and the prefix rule returns "A" -- a confidently
wrong score for an answer that said B. Positional words fail too: with labels ("first", "second"),
`binary` leaves "the first is less fit than the second" unmapped, because both labels appear.

So `pick` uses whole-token matching over opaque codes with NO substring or prefix fallback: its
failure mode is `mapped=False` (visible in collect's `mapped` rate), never a confident wrong answer.

The four original scorers are unchanged and pinned by tests/test_bm_scoring_contract.py. Task dirs
written before 2026-11-27 carry a copy of this file without `pick`/`rank`; that is harmless, since
each task's gold names only its own scorer.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

_GO = re.compile(r"GO:\d{7}")


def norm(s: Optional[str]) -> str:
    if s is None:
        return ""
    s = s.strip().lower().replace("\n", " ")
    s = re.sub(r"[^\w\s\-+'/]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def final_segment(answer: Optional[str]) -> str:
    """The part of a generation that holds the final answer: after a closing think tag and after the last
    'Answer:' cue, whichever applies; stripped of chat end tokens."""
    seg = answer or ""
    if "</think>" in seg:
        seg = seg.rsplit("</think>", 1)[-1]
    for cue in ("Answer:", "answer:", "ANSWER:"):
        if cue in seg:
            seg = seg.rsplit(cue, 1)[-1]
    for end in ("<|im_end|>", "<end_of_turn>", "</s>", "<|eot_id|>"):
        seg = seg.split(end, 1)[0]
    return seg.strip()


def map_choice(answer: Optional[str], options: Sequence[str]) -> Optional[str]:
    """C2S-Scale's mapping in BioMirage (Appendix A.2): exact match, then case/punctuation-normalised match,
    then the unique option contained in the answer, then the uniquely longest contained option, then a
    unique option that the answer is a prefix of."""
    seg = final_segment(answer)
    if not seg:
        return None
    first = seg.splitlines()[0].strip().strip("`*\"'. ")
    for cand in (seg, first):
        for o in options:
            if cand == o:
                return o
    nseg, nfirst = norm(seg), norm(first)
    nopts = [(norm(o), o) for o in options]
    for cand in (nseg, nfirst):
        hit = [o for n, o in nopts if n and n == cand]
        if len(hit) == 1:
            return hit[0]
    contained = [(n, o) for n, o in nopts if n and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", nfirst or nseg)]
    if len(contained) == 1:
        return contained[0][1]
    if contained:
        contained.sort(key=lambda x: len(x[0]), reverse=True)
        if len(contained[0][0]) > len(contained[1][0]):
            return contained[0][1]
    pre = [o for n, o in nopts if nfirst and n.startswith(nfirst) and len(nfirst) >= 3]
    if len(pre) == 1:
        return pre[0]
    return None


def score_choice(answer: Optional[str], gold: Dict) -> Dict:
    pred = map_choice(answer, gold["options"])
    return {"predicted": pred, "mapped": pred is not None,
            "correct": pred is not None and norm(pred) == norm(gold["answer"])}


def score_binary(answer: Optional[str], gold: Dict) -> Dict:
    labels = [norm(l) for l in gold.get("labels", ("yes", "no"))]
    seg = norm(final_segment(answer))
    words = seg.split()
    pred = None
    if seg in labels:
        pred = seg
    elif words and words[0] in labels and not any(w in labels for w in words[1:]):
        pred = words[0]
    else:
        hits = {l for l in labels if re.search(r"(?<!\w)" + re.escape(l) + r"(?!\w)", seg)}
        if len(hits) == 1:
            pred = hits.pop()
    return {"predicted": pred, "mapped": pred is not None,
            "correct": pred is not None and pred == norm(gold["answer"])}


def parse_go(answer: Optional[str]) -> List[str]:
    seen, out = set(), []
    for t in _GO.findall(answer or ""):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def score_go_set(answer: Optional[str], gold: Dict) -> Dict:
    pred = parse_go(answer)
    g = set(gold.get("terms") or [])
    tp = len(g & set(pred))
    p = tp / len(pred) if pred else 0.0
    r = tp / len(g) if g else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"predicted": " ".join(pred), "mapped": bool(pred), "correct": f1, "n_pred": len(pred),
            "precision_raw": p, "recall_raw": r}


def score_text(answer: Optional[str], gold: Dict) -> Dict:
    seg = (answer or "")
    if "</think>" in seg:
        seg = seg.rsplit("</think>", 1)[-1]
    seg = seg.strip()
    return {"predicted": seg, "mapped": bool(seg), "correct": None}


_PICK_TOKEN = re.compile(r"<[A-Z]+:[0-9a-f]{16}>|[A-Za-z0-9][A-Za-z0-9_\-]*")


def pick_tokens(s: str) -> List[str]:
    """Casefolded whole tokens of `s`. A handle (`<PROT:0123...>`) is one token, so an option that is
    itself a handle matches exactly and never bleeds into neighbouring words.

    `-` and `_` are token characters, because an option code may contain them. That alone would make
    hyphenated prose unmatchable: "KIM4-is-less-fit" is ONE token, so the option "KIM4" would not be
    found and a perfectly clear answer would come back unmapped. So each match also yields its
    `-`/`_`-separated parts. Yielding both the whole match and its parts keeps a hyphenated option
    exactly matchable while making a hyphenated sentence parse; an answer that names two options
    either way still has two hits, which is unmapped, never a guess."""
    out: List[str] = []
    for t in _PICK_TOKEN.findall(s or ""):
        out.append(t.casefold())
        if "-" in t or "_" in t:
            out.extend(p.casefold() for p in re.split(r"[-_]+", t) if p)
    return out


def _hits(text: str, options: Sequence[str]) -> List[str]:
    toks = set(pick_tokens(text))
    return [o for o in options if o.casefold() in toks]


def score_pick(answer: Optional[str], gold: Dict) -> Dict:
    """One of k short opaque tokens, by whole-token match only.

    1. seg = final_segment(answer); 2. options appearing as a whole token in seg; 3. exactly one -> it;
    4. more than one -> the last non-blank line naming exactly one option decides; 5. else unmapped.
    No substring, prefix or longest-match fallback: an ambiguous answer is unmapped, not guessed."""
    options = list(gold["options"])
    seg = final_segment(answer)
    hits = _hits(seg, options)
    pred: Optional[str] = hits[0] if len(hits) == 1 else None
    if pred is None and len(hits) > 1:
        for line in reversed([l for l in seg.splitlines() if l.strip()]):
            line_hits = _hits(line, options)
            if len(line_hits) == 1:
                pred = line_hits[0]
                break
    return {"predicted": pred, "mapped": pred is not None,
            "correct": pred is not None and pred == gold["answer"], "n_hits": len(hits)}


def score_rank(answer: Optional[str], gold: Dict) -> Dict:
    """An ordering of k opaque tokens, parsed by first whole-token occurrence.

    Options never named are appended in presented order, so a partial answer still scores. `correct`
    is Spearman rho rescaled to [0, 1] -- (1 + rho) / 2 -- because the harness reward must be
    non-negative; `rho` is reported raw alongside it. The parse is a permutation, so there are no ties."""
    order = list(gold["order"])
    options = list(gold.get("options") or order)
    seg = final_segment(answer)
    by_token = {o.casefold(): o for o in options}
    parsed: List[str] = []
    seen = set()
    for t in pick_tokens(seg):
        o = by_token.get(t)
        if o is not None and o not in seen:
            seen.add(o)
            parsed.append(o)
    full = parsed + [o for o in options if o not in seen]
    k = len(order)
    pos = {o: i for i, o in enumerate(full)}
    d2 = sum((pos[o] - i) ** 2 for i, o in enumerate(order))
    rho = 1.0 - 6.0 * d2 / (k * (k * k - 1)) if k > 1 else 1.0
    return {"predicted": " ".join(parsed), "mapped": len(parsed) == len(options),
            "correct": (1.0 + rho) / 2.0, "rho": rho, "exact": full == order, "n_parsed": len(parsed)}


SCORERS = {"choice": score_choice, "binary": score_binary, "go_set": score_go_set, "text": score_text,
           "pick": score_pick, "rank": score_rank}


def score(answer: Optional[str], gold: Dict) -> Dict:
    return SCORERS[gold["scorer"]](answer, gold)
