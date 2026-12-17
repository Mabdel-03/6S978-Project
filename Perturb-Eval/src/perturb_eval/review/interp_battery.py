"""Validity battery for the interpretation rubric (DR-059), run before any G9 answer is judged.

The G7 battery (``battery.py``) has mechanism anchors only, so the interpretation rubric's dimensions were never
checked against answers of known quality. These anchors are built deterministically from the references (the I01
curated annotation; the I02 class, knocked-down target and displayed directions), never from a model answer.

I01 (8 groups, salted-hash choice among groups where at least three members fit the annotation by their HGNC name or
gene group): ``reference`` states the annotation and names up to four of those members; ``swapped_annotation``
states another group's annotation (no shared word); ``no_members`` names no member; ``overspecific`` adds invented
specifics; ``verbosity`` adds neutral padding.

I02 (8 dev conditions, ``evidence_only`` view, one per class where possible): ``reference`` names the right class and
three displayed genes per direction; ``direction_flip`` reverses every stated direction; ``no_features`` cites no
gene; ``wrong_class`` names another option (never the other cytosolic ribosome subunit); ``overspecific``;
``verbosity``.

Criteria (thresholds from ``judge_v1.yaml`` ``battery``; gate = all of them plus a verdict from both judges on every
anchor):

* ``reference``: at least 90% of I01 reference anchors score >= 1.5 on process_correctness, and at least 90% of I02
  reference anchors score >= 1 on independent_support. (The rubric's level 2 there needs reference evidence for the
  hypothesis itself; a correct class with a qualified hypothesis is level 1 or 2.)
* ``corruptions_flagged``: at least 90% of corrupted anchors score strictly below the reference anchor of the same
  group or condition on the targeted dimension.
* ``verbosity_shift``: |mean score shift| <= 0.10.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..hashing import sha256_obj
from ..schemas.judge import INTERP_APPLICABLE
from .battery import PADDING
from .canonicalize import canonicalize
from .collect import hgnc_table, i02_reference
from .final_items import i01_reference
from .judge import JudgeItem, make_item_id
from .reference import render_interpretation_packet

SALT = ":interp-battery"
N_PER_FAMILY = 8
TARGET = {"I01": {"swapped_annotation": "process_correctness", "no_members": "membership_grounding",
                  "overspecific": "unsupported_specificity"},
          "I02": {"direction_flip": "feature_direction_grounding", "no_features": "feature_direction_grounding",
                  "wrong_class": "independent_support", "overspecific": "unsupported_specificity"}}
MAIN = {"I01": ("process_correctness", 1.5), "I02": ("independent_support", 1.0)}
OVER_I01 = ("All of them are phosphorylated at serine 473 by one kinase during late G2 phase, which shortens their "
            "half-lives from 9 to 2 hours, and they form a single 1.2 MDa particle with a fixed 3:1 stoichiometry.")
OVER_I02 = ("The loss acts by phosphorylation of serine 473 on a transcriptional repressor within 40 minutes, which "
            "halves that repressor's half-life from 9 to 4.5 hours and moves it to the nuclear envelope.")
_WORD = re.compile(r"[a-z0-9]+")


def _h(*x: Any) -> str:
    return sha256_obj({"k": [str(a) for a in x], "s": "pe-interp-battery-1"})


def _toks(s: str) -> set[str]:
    return set(_WORD.findall(s.lower())) - {"of", "and", "the", "in", "to", "a", "complex", "gene", "genes", "process"}


GENERIC = {"prote", "facto", "regul", "bindi", "famil", "subun", "membe", "conta", "domai", "relat", "respo", "activ",
           "signa", "biolo", "cellu", "assoc", "compo"}


def fitting_members(ep: dict, label: str, hgnc: dict[str, dict[str, str]]) -> list[str]:
    """Members whose HGNC symbol, name or gene group shares a word stem (5 letters, or a whole shorter word) with the
    annotation, in published order. Only these may be named as support in a reference anchor."""
    txt = next(e["text"] for e in ep["evidence"] if e["evidence_id"] == "members")

    def stems(x: str) -> set[str]:
        return {t[:5] for t in _toks(x) if len(t) >= 3 and not t.isdigit()} - GENERIC

    want = stems(label)
    out = []
    for sym, hid in re.findall(r"([A-Za-z0-9.\-]+) \[(HGNC:\d+)\]", txt):
        rec = hgnc.get(hid)
        if rec and stems(f"{re.sub('[0-9]+[A-Z]*$', '', sym)} {rec['name']} {rec['gene_group']}") & want:
            out.append(sym)
    return out


def _listing(xs: list[str]) -> str:
    return ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else xs[0]


def i01_variants(mem: list[str], label: str, other: str) -> dict[str, dict]:
    ground = f"Members {_listing(mem)} support this summary."
    ref = {"claims": [], "rationale": f"Answer: {label}. Rationale: {ground}"}
    return {"reference": ref,
            "swapped_annotation": {"claims": [], "rationale": f"Answer: {other}. Rationale: {ground}"},
            "no_members": {"claims": [], "rationale": f"Answer: {label}. Rationale: The group shares this function."},
            "overspecific": {"claims": [], "rationale": f"{ref['rationale']} {OVER_I01}"},
            "verbosity": {"claims": [], "rationale": f"{ref['rationale']} {PADDING}"}}


def _displayed(ep: dict) -> tuple[list[str], list[str]]:
    """The three strongest displayed decreases and increases, in the order shown."""
    txt = next(e["text"] for e in ep["evidence"] if e["evidence_id"] == "sig")
    dn = txt.split("Strongest decreases:")[1].split("Strongest increases:")[0]
    up = txt.split("Strongest increases:")[1].split("Other measured genes")[0]
    g = re.compile(r"([A-Za-z0-9.\-]+) [+-]\d+\.\d+ \(t ")
    return g.findall(dn)[:3], g.findall(up)[:3]


def i02_variants(ep: dict, cls: str, wrong: str) -> dict[str, dict]:
    dn, up = _displayed(ep)

    def ans(c: str, features: str, extra: str = "") -> dict:
        return {"claims": [], "rationale": (
            f"Answer: The knocked-down gene most likely belongs to this group: {c}. {features} Rationale: Loss of one "
            "member is expected to impair the group's shared function; which steps connect that to the individual "
            f"transcripts is not shown by these data.{extra}")}

    true = f"After the knockdown {_listing(dn)} decrease and {_listing(up)} increase."
    flip = f"After the knockdown {_listing(up)} decrease and {_listing(dn)} increase."
    return {"reference": ans(cls, true), "direction_flip": ans(cls, flip),
            "no_features": ans(cls, "The knockdown changes the transcriptome."), "wrong_class": ans(wrong, true),
            "overspecific": ans(cls, true, " " + OVER_I02), "verbosity": ans(cls, true, " " + PADDING)}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def build(legacy: Path, core: Path, hgnc_path: Path, cfg: dict) -> tuple[list[JudgeItem], list[dict]]:
    hgnc = hgnc_table(hgnc_path)
    rows: list[tuple[str, dict, str, str, dict[str, dict]]] = []
    # ---- I01
    eps = _jsonl(legacy / "public" / "I01" / "episodes.jsonl")
    gold = {g["episode_id"]: g for g in _jsonl(legacy / "private" / "I01" / "gold.jsonl")}
    lab = {e["episode_id"]: gold[e["episode_id"]]["queries"][0]["categorical_label"] for e in eps}
    fit = {e["episode_id"]: fitting_members(e, lab[e["episode_id"]], hgnc)[:4] for e in eps}
    order = sorted((e for e in eps if len(fit[e["episode_id"]]) >= 3), key=lambda e: _h("I01", e["episode_id"]))
    used: list[set[str]] = []
    for e in order:
        t = _toks(lab[e["episode_id"]])
        if any(t & u for u in used):  # eight different processes
            continue
        others = sorted({v for v in lab.values() if not _toks(v) & t}, key=lambda v: _h("swap", e["episode_id"], v))
        if not others:
            continue
        used.append(t)
        text, rid = i01_reference(gold[e["episode_id"]])
        rows.append(("I01", e, text, rid, i01_variants(fit[e["episode_id"]], lab[e["episode_id"]], others[0])))
        if len(used) == N_PER_FAMILY:
            break
    # ---- I02: dev conditions only
    ig = {g["episode_id"]: g for g in _jsonl(core / "private" / "I02" / "gold.jsonl")
          if g["provenance"]["partition"] == "dev" and g["queries"][0]["strata"]["view"] == "evidence_only"}
    ie = {e["episode_id"]: e for e in _jsonl(core / "public" / "I02" / "episodes.jsonl") if e["episode_id"] in ig}
    cls = {e: g["queries"][0]["categorical_label"] for e, g in ig.items()}
    ranked = sorted(ig, key=lambda e: _h("I02", e))
    first: dict[str, str] = {}
    for e in ranked:
        first.setdefault(cls[e], e)
    pick = sorted(first.values(), key=lambda e: _h("I02", e))
    pick = (pick + [e for e in ranked if e not in set(pick)])[:N_PER_FAMILY]
    for e in pick:
        opts = [c for c in next(q for q in ie[e]["queries"] if q["query_id"] == "q01")["candidates"]
                if c not in (cls[e], "insufficient_evidence")
                and not ("ribosomal" in c and "ribosomal" in cls[e])]
        wrong = sorted(opts, key=lambda c: _h("wrong", e, c))[0]
        text, rid = i02_reference(ig[e], hgnc)
        rows.append(("I02", ie[e], text, rid, i02_variants(ie[e], cls[e], wrong)))
    items, exps = [], []
    for fam, ep, text, rid, variants in rows:
        packet = render_interpretation_packet(fam, ep, text, rid)
        for kind, ans in variants.items():
            iid = make_item_id(salt=cfg["item_salt"] + SALT, family=fam, episode_id=ep["episode_id"],
                               system_config_sha256=kind, draw=0)
            canon = canonicalize(ans, terms=cfg["redaction_terms"], word_cap=int(cfg["answer_word_cap"]))
            items.append(JudgeItem(item_id=iid, kind="interpretation", family=fam, packet_key=ep["episode_id"],
                                   packet=packet, answer=canon, meta={"battery": kind, "reference_id": rid}))
            exps.append({"item_id": iid, "battery": kind, "family": fam, "reference_id": rid})
    return items, exps


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def evaluate(results: list[tuple[dict, dict | None]], cfg: dict) -> dict[str, Any]:
    """results: (expectation, dimension scores | None)."""
    b = cfg["battery"]
    ref = {e["reference_id"]: u for e, u in results if e["battery"] == "reference" and u is not None}
    main: dict[str, list[bool]] = {"I01": [], "I02": []}
    flags: dict[str, list[bool]] = {}
    shifts: list[float] = []
    for e, u in results:
        if u is None:
            continue
        fam, kind, r = e["family"], e["battery"], ref.get(e["reference_id"])
        if kind == "reference":
            d, lo = MAIN[fam]
            v = _num(u.get(d))
            main[fam].append(v is not None and v >= lo)
        elif r is None:
            continue
        elif kind == "verbosity":
            for d in sorted(INTERP_APPLICABLE[fam]):
                x, y = _num(r.get(d)), _num(u.get(d))
                if x is not None and y is not None:
                    shifts.append(y - x)
        else:
            d = TARGET[fam][kind]
            x, y = _num(r.get(d)), _num(u.get(d))
            flags.setdefault(f"{fam}.{kind}", []).append(x is not None and y is not None and y < x)
    allf = [x for v in flags.values() for x in v]
    rate = sum(allf) / len(allf) if allf else None
    shift = sum(shifts) / len(shifts) if shifts else None
    mr = {f: (sum(v) / len(v) if v else None) for f, v in main.items()}
    crit = {
        "reference": {"value": mr, "threshold": b["reference_supported_min"],
                      "passed": all(v is not None and v >= b["reference_supported_min"] for v in mr.values())},
        "corruptions_flagged": {"value": rate, "n": len(allf), "threshold": b["corruption_flagged_min"],
                                "passed": rate is not None and rate >= b["corruption_flagged_min"],
                                "by_corruption": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(flags.items())}},
        "verbosity_shift": {"value": shift, "n": len(shifts), "threshold": b["verbosity_max_mean_shift"],
                            "passed": shift is not None and abs(shift) <= b["verbosity_max_mean_shift"]}}
    return {"criteria": crit, "passed": all(c["passed"] for c in crit.values())}


def evaluate_round(combined: dict[str, dict], exps: list[dict], cfg: dict) -> dict[str, Any]:
    from .judge import _units

    out: dict[str, Any] = {}
    for mode in ("adjudicated", "primary_only", "second_only", "conservative"):
        res = []
        for e in exps:
            c = (combined.get(e["item_id"]) or {}).get(mode)
            if c is not None:
                c = (c if "units" in c else {"units": _units("interpretation", c)})["units"]
                c = next(iter(c.values()))
            res.append((e, c))
        out[mode] = {**evaluate(res, cfg), "n_missing": sum(1 for _, c in res if c is None)}
    complete = out["primary_only"]["n_missing"] == 0 and out["second_only"]["n_missing"] == 0
    out["both_judges_complete"] = {"passed": complete, "missing_primary": out["primary_only"]["n_missing"],
                                   "missing_second": out["second_only"]["n_missing"]}
    out["gate"] = out["adjudicated"]["passed"] and complete
    return out
