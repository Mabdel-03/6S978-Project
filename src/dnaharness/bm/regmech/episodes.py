"""Episode builders (spec 9-12, 17, 18): track x condition -> Episode(public inputs, private gold, private meta,
shown sequences). Pure functions of frozen inputs -- curated families, the family_day measurements, the split,
the TRAIN-only scale card and c, the JASPAR scan, and a release seed.

Sourcing (decision D-A-SOURCE): B tracks draw their families from the release split (dev for the pilot, eval for
the locked release). A, atomic and protocol items draw from TRAIN families, so no file of a dev/eval release
displays a held-out family's withheld y11 outside the episodes that are designed to show it.

Construct ids are neutral (c1..c4 in state order 00,10,01,11; format_permuted renames, reorders and swaps A/B).
episode_id and native dna_handle values are filled by the release writer (they need the release secret).
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .contracts import SCALE_ID, ContractError
from .render import primary_target_for, target_ids_for
from .scoring import ANSWER_SCHEMA, MIN_SCHEMA, SCORER_ID, SCORER_VERSION
from .targets import diff_positions

SYSTEM = "primary human keratinocytes"
STATE_ORDER = ("00", "10", "01", "11")
ROLE = {"00": "reference", "10": "single_scramble", "01": "single_scramble", "11": "double_scramble"}
TARGET_DEF = {
    "protocol_sanity": "regmech.sanity.echo.v1", "atomic": "regmech.atomic.read.v1",
    "A_observed": "regmech.a_observed.contrasts.v1", "A_premise": "regmech.a_premise.contrasts.v1",
    "B_missing": "regmech.b_missing.y11.v1", "B_panel": "regmech.b_panel.epsilon.v1",
    "B_transport": "regmech.b_transport.y11.v1", "C_grounded": "regmech.c_grounded.output.v1",
}
EXACT_TOL = 0.005
SPACING_BINS = (0, 20, 40, 70, 10_000)
FACTS_MARGIN = 10          # oracle facts: scanner matches overlapping a design window +- this many bp
RELEVANT_MARGIN = 5        # claim relevance: design windows +- this many bp


# ----------------------------------------------------------------------------------------- utilities

def rng_for(*parts) -> random.Random:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def disp(x: float) -> float:
    """Displayed value: 2 decimals, no negative zero."""
    v = round(float(x), 2)
    return 0.0 if v == 0 else v


def r2(x: float) -> float:
    return disp(x)


def load_conditions(path: Optional[Path] = None) -> Dict[str, dict]:
    import yaml
    p = path or Path(__file__).resolve().parents[4] / "configs" / "regmech" / "conditions.yaml"
    d = yaml.safe_load(Path(p).read_text())
    out = {}
    for cid, c in d["conditions"].items():
        out[cid] = {"condition_id": cid, **c}
    return out


@dataclass
class Episode:
    condition: str
    item_id: str                       # private, condition-free identity of the query/variant
    query_id: str                      # private pairing key across conditions (e.g. family|day)
    track: str
    inputs: dict
    gold: dict
    meta: dict
    sequences: Dict[str, str] = field(default_factory=dict)   # construct_id -> DNA shown (raw or native)
    native: bool = False


@dataclass
class BuildData:
    """Frozen inputs for one build."""
    families: pd.DataFrame             # indexed by family_id
    fd: pd.DataFrame                   # family_day rows
    scale_card: Dict[str, dict]        # "day0" -> card (train only)
    c: float
    hits: Optional[pd.DataFrame] = None            # JASPAR p<1e-4 hits keyed by construct id (seq_id)
    gc_tertiles: Tuple[float, float] = (0.0, 1.0)  # train insert_00 GC tertile cut points

    @classmethod
    def load(cls, build_id: str = "kim2021_v1_9708bbe971", with_hits: bool = True) -> "BuildData":
        from .provenance import curated_dir, regmech_root
        fam = pd.read_parquet(curated_dir(build_id) / "families.parquet").set_index("family_id", drop=False)
        mdir = regmech_root() / "measure" / build_id
        fd = pd.read_parquet(mdir / "family_day.parquet")
        rep = json.loads((mdir / "measure_report.json").read_text())
        hits = None
        hp = regmech_root() / "motifs" / "jaspar_hits_p1e-4.parquet"
        if with_hits and hp.exists():
            hits = pd.read_parquet(hp)
        tr = fd[(fd["split"] == "train")]["family_id"].unique()
        gc = fam.loc[fam.index.isin(tr), "gc_fraction"].astype(float)
        cuts = (float(np.quantile(gc, 1 / 3)), float(np.quantile(gc, 2 / 3)))
        return cls(families=fam, fd=fd, scale_card=rep["scale_card"], c=float(rep["bounded_loss"]["c"]),
                   hits=hits, gc_tertiles=cuts)

    def row(self, family_id: str, day: int) -> pd.Series:
        r = self.fd[(self.fd["family_id"] == family_id) & (self.fd["day"] == day)]
        if len(r) != 1:
            raise ContractError(f"family_day row missing/ambiguous for {family_id} d{day}")
        return r.iloc[0]

    def eligible(self, split: str) -> pd.DataFrame:
        return self.fd[(self.fd["split"] == split) & self.fd["eligible_main"].astype(bool)]


# ----------------------------------------------------------------------------------------- shared parts

def context(day: int) -> dict:
    return {"context_id": f"ctx_d{day}", "evidence_id": f"x_d{day}", "system": SYSTEM, "differentiation_day": int(day),
            "description": f"keratinocyte differentiation time course, day {int(day)}"}


def public_scale_card(data: BuildData, day: int) -> dict:
    card = data.scale_card[f"day{int(day)}"]
    return {"unit": SCALE_ID, "differentiation_day": int(day), "basis": "training-split constructs only",
            "activity_quantiles": card["activity_quantiles"],
            "four_construct_contrast_quantiles": card["four_construct_contrast_quantiles"],
            "median_se_activity": card["median_se_activity"]}


def _sites(fam: pd.Series, swap: bool) -> Dict[str, dict]:
    a = {"motif_label": str(fam["motif_a"]), "window": [int(fam["win_a_start"]), int(fam["win_a_end"])]}
    b = {"motif_label": str(fam["motif_b"]), "window": [int(fam["win_b_start"]), int(fam["win_b_end"])]}
    return {"A": b, "B": a} if swap else {"A": a, "B": b}


def shown_state(true_state: str, swap: bool) -> str:
    return true_state[::-1] if swap else true_state


@dataclass
class Layout:
    """How the four constructs of a family are presented in one episode."""
    ids: Dict[str, str]                 # true state -> construct_id
    order: List[str]                    # true states in listing order
    swap: bool = False                  # A/B exchanged consistently

    @classmethod
    def canonical(cls) -> "Layout":
        return cls(ids={s: f"c{i + 1}" for i, s in enumerate(STATE_ORDER)}, order=list(STATE_ORDER))

    @classmethod
    def permuted(cls, *seed_parts) -> "Layout":
        rg = rng_for("format_permuted", *seed_parts)
        letters = rg.sample("bdfghjkmnpqrstvwxz", 4)
        digits = rg.sample("23456789", 4)
        ids = {s: f"{l}{d}" for s, l, d in zip(STATE_ORDER, letters, digits)}
        order = list(STATE_ORDER)
        rg.shuffle(order)
        return cls(ids=ids, order=order, swap=True)


def construct_records(fam: pd.Series, layout: Layout, representation: str, annotate: bool,
                      states: Sequence[str] = STATE_ORDER, dna_family: Optional[pd.Series] = None
                      ) -> Tuple[List[dict], Dict[str, str]]:
    """Public construct list + {construct_id: DNA shown}. `dna_family` supplies the inserts (and their design
    windows) when they differ from the outcome family (matched_wrong_dna)."""
    src = fam if dna_family is None else dna_family
    sites = _sites(src, layout.swap)
    out, seqs = [], {}
    for s in [x for x in layout.order if x in states]:
        cid = layout.ids[s]
        ss = shown_state(s, layout.swap)
        rec = {"construct_id": cid, "design_state": ss, "role": ROLE[s], "length_bp": len(src[f"insert_{s}"])}
        if annotate:
            rec["intended_disruption"] = [
                {"site": k, "motif_label": sites[k]["motif_label"], "window": sites[k]["window"],
                 "scrambled": ss[0 if k == "A" else 1] == "1"} for k in ("A", "B")]
        seq = str(src[f"insert_{s}"])
        if representation == "raw":
            rec["dna"] = seq
        elif representation == "native":
            rec["dna_handle"] = None          # filled by the writer
        if representation in ("raw", "native"):
            seqs[cid] = seq
        out.append(rec)
    return out, seqs


def observation(eid: str, cid: str, day: int, value: float) -> dict:
    return {"evidence_id": eid, "construct_id": cid, "context_id": f"ctx_d{day}", "value": disp(value),
            "unit": SCALE_ID, "kind": "measured_activity", "status": "observed"}


def base_inputs(cond: dict) -> dict:
    tr = cond["track"]
    return {"schema_version": "regmech.input.v1", "task_kind": "regmech", "episode_id": None, "track": tr,
            "input_profile": cond["profile"], "target_definition_id": TARGET_DEF[tr],
            "representation": cond["representation"], "answer_protocol": cond["answer_protocol"]}


def base_gold(cond: dict) -> dict:
    return {"scorer": SCORER_ID, "scorer_version": SCORER_VERSION, "answer_protocol": cond["answer_protocol"],
            "episode_id": None, "track": cond["track"], "condition": cond["condition_id"],
            "primary_target_id": primary_target_for(cond), "targets": []}


def evidence_policy(cond: dict) -> dict:
    dna = cond["representation"] in ("raw", "native", "facts")
    return {"claims": "optional", "request_sequence_claim": bool(dna), "request_context_claim": False,
            "request_computation_claim": True}


def relevant_regions(fam: pd.Series, ids: Dict[str, str], swap: bool = False, margin: int = RELEVANT_MARGIN
                     ) -> Dict[str, List[List[int]]]:
    regs = [[max(0, int(fam["win_a_start"]) - margin), int(fam["win_a_end"]) + margin],
            [max(0, int(fam["win_b_start"]) - margin), int(fam["win_b_end"]) + margin]]
    return {cid: regs for cid in ids.values()}


def edit_table(seqs: Dict[str, str]) -> Dict[str, List[int]]:
    ids = sorted(seqs)
    out = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if len(seqs[a]) == len(seqs[b]):
                out[f"{a}|{b}"] = diff_positions(seqs[a], seqs[b])
    return out


def motif_hits_for(data: BuildData, fam_src: pd.Series, layout: Layout, states: Sequence[str]) -> List[dict]:
    if data.hits is None:
        return []
    out = []
    want = {str(fam_src[f"construct_{s}"]): layout.ids[s] for s in states}
    sub = data.hits[data.hits["seq_id"].isin(list(want))]
    for r in sub.itertuples(index=False):
        out.append({"construct_id": want[r.seq_id], "pwm_id": r.motif_id, "start": int(r.start),
                    "strand": r.strand, "score": round(float(r.score), 3), "length": int(r.end - r.start)})
    out.sort(key=lambda h: (h["construct_id"], h["start"], h["pwm_id"], h["strand"]))
    return out


def gold_evidence(*, visible: Dict[str, float], hidden: Sequence[str], seqs: Dict[str, str],
                  regions: Dict[str, list], contexts: List[dict], hits: List[dict]) -> dict:
    """Claim-verification reference. `seqs` are the sequences claims are checked against: the shown ones when DNA
    is shown (including a matched wrong-DNA donor's), otherwise the family's actual inserts (truth reference)."""
    return {"visible_evidence": {k: disp(v) for k, v in visible.items()}, "hidden_ids": sorted(hidden),
            "sequences": seqs, "relevant_regions": regions if seqs else {},
            "contexts": {c["context_id"]: {"differentiation_day": c["differentiation_day"], "system": c["system"]}
                         for c in contexts},
            "context_evidence_ids": [c["evidence_id"] for c in contexts],
            "motif_hits": hits if seqs else [], "node_values": {}, "edits": edit_table(seqs) if seqs else {}}


def truth_sequences(fam: pd.Series, layout: Layout, states: Sequence[str] = STATE_ORDER) -> Dict[str, str]:
    return {layout.ids[s]: str(fam[f"insert_{s}"]) for s in states}


def episode_meta(cond: dict, fam: Optional[pd.Series], data: BuildData, **extra) -> dict:
    m = {"representation": cond["representation"], "profile": cond["profile"], "answer_protocol": cond["answer_protocol"],
         "intervention_category": cond.get("intervention_category", "none"), "priority": cond.get("priority")}
    if fam is not None:
        fid = fam["family_id"]
        r = data.fd[data.fd["family_id"] == fid].iloc[0]
        m.update({"family_id": fid, "component_id": r["component_id"], "family_split": r["split"],
                  "label_ordered": fam["label_ordered"], "pair_key": fam["pair_key"], "motif_a": fam["motif_a"],
                  "motif_b": fam["motif_b"], "spacing": int(fam["spacing"]), "gc_fraction": float(fam["gc_fraction"]),
                  "homology80_cross_split": bool(r["homology80_cross_split"])})
    m.update(extra)
    return m


# ----------------------------------------------------------------------------------------- answers

def oracle_answer(gold: dict) -> str:
    """An answer that the scorer must grade with reward 1.0 (writer self-check, REQ-HARBOR-008)."""
    tmap = {t["target_id"]: t for t in gold["targets"]}
    pid = gold["primary_target_id"]
    if gold["answer_protocol"] == MIN_SCHEMA:
        return f"Answer: {_num(tmap[pid]['value'])}\n"
    tr = gold["track"]
    if tr in ("B_missing", "B_transport"):
        ids = [pid] + ([gold["secondary_target_id"]] if gold.get("secondary_target_id") else [])
    elif tr == "B_panel":
        ids = list(gold["panel_targets"].values()) + [pid]
    else:
        ids = list(gold.get("required_target_ids") or [pid])
    preds = [{"target_id": t, "point": tmap[t]["value"]} for t in ids]
    return json.dumps({"schema_version": ANSWER_SCHEMA, "episode_id": gold["episode_id"], "predictions": preds,
                       "claims": [], "limitations": []}, allow_nan=False) + "\n"


def _num(v) -> str:
    """A JSON-number token for the minimal protocol's `Answer:` line (round-trips exactly)."""
    if isinstance(v, bool):
        raise ContractError("boolean target value")
    if isinstance(v, int):
        return str(v)
    f = float(v)
    if f.is_integer() and abs(f) < 1e15:
        return str(int(f))
    return repr(f)


# ----------------------------------------------------------------------------------------- matched wrong DNA

def spacing_bin(sp: int) -> int:
    for i in range(len(SPACING_BINS) - 1):
        if SPACING_BINS[i] <= sp < SPACING_BINS[i + 1]:
            return i
    return len(SPACING_BINS) - 2


def gc_tertile(gc: float, cuts: Tuple[float, float]) -> int:
    return 0 if gc < cuts[0] else (1 if gc < cuts[1] else 2)


def match_wrong_dna(fid: str, data: BuildData, split: str, seed) -> Tuple[Optional[str], dict]:
    """Donor family: same split, identical ordered label, different component, not Q8-excluded, distinct inserts;
    nearest on (spacing bin, GC tertile); ties by a seeded hash (decision D-WRONG-DNA)."""
    fam = data.families.loc[fid]
    fdd = data.fd[(data.fd["split"] == split) & (data.fd["day"] == 0)].set_index("family_id")
    comp = fdd.loc[fid, "component_id"]
    pool = fdd[(fdd["label_ordered"] == fam["label_ordered"]) & (fdd["component_id"] != comp) &
               (~fdd["q8_excluded"].astype(bool))]
    pool = [d for d in pool.index if d != fid and data.families.loc[d, "insert_00"] != fam["insert_00"]]
    if not pool:
        return None, {"status": "no_donor"}
    sb, gt = spacing_bin(int(fam["spacing"])), gc_tertile(float(fam["gc_fraction"]), data.gc_tertiles)

    def score(d):
        f = data.families.loc[d]
        return (abs(spacing_bin(int(f["spacing"])) - sb) + abs(gc_tertile(float(f["gc_fraction"]), data.gc_tertiles) - gt),
                hashlib.sha256(f"{seed}|{fid}|{d}".encode()).hexdigest())
    best = min(pool, key=score)
    f = data.families.loc[best]
    return best, {"status": "matched", "n_candidates": len(pool),
                  "spacing_bin_diff": abs(spacing_bin(int(f["spacing"])) - sb),
                  "gc_tertile_diff": abs(gc_tertile(float(f["gc_fraction"]), data.gc_tertiles) - gt)}


# ----------------------------------------------------------------------------------------- oracle facts

FACTS_CAP = 12             # oracle facts: at most this many scanner matches per list (best score first)


def _dedup_best(hits: List[dict], names: Dict[str, str], cap: int = FACTS_CAP) -> List[dict]:
    best: Dict[str, dict] = {}
    for h in hits:
        nm = names.get(h["pwm_id"], h["pwm_id"])
        if nm not in best or h["score"] > best[nm]["score"]:
            best[nm] = {"motif_name": nm, "pwm_id": h["pwm_id"], "start": h["start"], "end": h["start"] + h["length"],
                        "strand": h["strand"], "score": h["score"]}
    out = sorted(best.values(), key=lambda x: (-x["score"], x["motif_name"]))[:cap]
    return sorted(out, key=lambda x: (x["start"], x["motif_name"]))


def oracle_facts(data: BuildData, fam_src: pd.Series, layout: Layout, states: Sequence[str]) -> dict:
    """Exact sequence-derived facts (profile oracle_sequence_facts): edits vs state 00, GC, and JASPAR scanner
    matches near the design windows -- for state 00 the matches present, for the others the matches lost and
    gained relative to state 00 (deduplicated by motif name, best score, capped)."""
    ref = str(fam_src["insert_00"])
    wins = [(int(fam_src["win_a_start"]) - FACTS_MARGIN, int(fam_src["win_a_end"]) + FACTS_MARGIN),
            (int(fam_src["win_b_start"]) - FACTS_MARGIN, int(fam_src["win_b_end"]) + FACTS_MARGIN)]
    names = dict(zip(data.hits["motif_id"], data.hits["name"])) if data.hits is not None else {}
    near = [h for h in motif_hits_for(data, fam_src, layout, states)
            if any(h["start"] < we and ws < h["start"] + h["length"] for ws, we in wins)]
    by_c: Dict[str, Dict[tuple, dict]] = {}
    for h in near:
        by_c.setdefault(h["construct_id"], {})[(h["pwm_id"], h["start"], h["strand"])] = h
    ref_hits = by_c.get(layout.ids["00"], {})
    cons = []
    for s in [x for x in layout.order if x in states]:
        cid = layout.ids[s]
        seq = str(fam_src[f"insert_{s}"])
        rec = {"construct_id": cid, "design_state": shown_state(s, layout.swap),
               "edits_vs_state_00": [[p, ref[p], seq[p]] for p in diff_positions(ref, seq)],
               "gc_fraction": round(sum(1 for ch in seq if ch in "GC") / len(seq), 4)}
        mine = by_c.get(cid, {})
        if s == "00":
            rec["motif_matches"] = _dedup_best(list(mine.values()), names)
        else:
            rec["matches_lost_vs_00"] = _dedup_best([h for k, h in ref_hits.items() if k not in mine], names)
            rec["matches_gained_vs_00"] = _dedup_best([h for k, h in mine.items() if k not in ref_hits], names)
        cons.append(rec)
    return {"constructs": cons, "scanner": {"database": "JASPAR 2024 CORE vertebrates non-redundant",
                                            "threshold": "p < 1e-4, both strands, uniform background",
                                            "status": "computed", "window_margin_bp": FACTS_MARGIN,
                                            "dedup": "best match per motif name", "max_listed": FACTS_CAP}}


# ----------------------------------------------------------------------------------------- B tracks

def build_b_missing(cond: dict, data: BuildData, fid: str, day: int, seed, split: str) -> Optional[Episode]:
    fam = data.families.loc[fid]
    r = data.row(fid, day)
    rep = cond["representation"]
    cat = cond.get("intervention_category", "none")
    layout = Layout.permuted(seed, fid, day) if cat == "format_permuted" else Layout.canonical()
    annotate = cond["profile"] in ("dna_design_context", "design_annotations_only", "oracle_sequence_facts")
    donor_fam, donor_info = None, {}
    if cat == "matched_wrong_dna":
        did, donor_info = match_wrong_dna(fid, data, split, seed)
        if did is None:
            return None
        donor_fam = data.families.loc[did]
        donor_info["donor_family_id"] = did
    src = fam if donor_fam is None else donor_fam
    show_rep = rep if rep in ("raw", "native") else "none"
    cons, seqs = construct_records(fam, layout, show_rep, annotate, dna_family=donor_fam)
    ctx = context(day)
    ids = layout.ids
    y = {s: float(r[f"y{s}"]) for s in STATE_ORDER}
    obs, vis_ev = [], {}
    for k, s in enumerate([x for x in layout.order if x != "11"]):
        eid = f"e{k + 1}"
        obs.append(observation(eid, ids[s], day, y[s]))
        vis_ev[eid] = y[s]
    inp = base_inputs(cond)
    inp.update({"contexts": [ctx], "constructs": cons, "observations": obs,
                "targets": [
                    {"target_id": "target_y11", "kind": "activity", "construct_id": ids["11"],
                     "context_id": ctx["context_id"], "unit": SCALE_ID, "answer_type": "continuous"},
                    {"target_id": "target_epsilon", "kind": "four_construct_contrast", "context_id": ctx["context_id"],
                     "formula": "y11 - y10 - y01 + y00", "unit": SCALE_ID, "answer_type": "continuous"}],
                "scale_card": public_scale_card(data, day), "evidence_policy": evidence_policy(cond),
                "question": f"Predict target_y11, the activity of construct {ids['11']} (design state "
                            f"{shown_state('11', layout.swap)}) at day {day}, and report target_epsilon."})
    if rep == "facts":
        inp["facts"] = oracle_facts(data, src, layout, STATE_ORDER)
    d = {s: disp(y[s]) for s in ("00", "10", "01")}
    eps_ds = y["11"] - d["10"] - d["01"] + d["00"]
    g = base_gold(cond)
    g.update({"targets": [{"target_id": "target_y11", "value": y["11"], "answer_type": "continuous"},
                          {"target_id": "target_epsilon", "value": eps_ds, "answer_type": "continuous"}],
              "secondary_target_id": "target_epsilon", "required_target_ids": ["target_y11"],
              "bounded_loss_c": data.c, "visible": {"y00": d["00"], "y10": d["10"], "y01": d["01"]},
              "epsilon_measured_displayed_singles": eps_ds, "epsilon_measured": float(r["epsilon"]),
              "y11_measured": y["11"], "se_epsilon": float(r["se_eps_mod"]),
              "epsilon_interval_95": [float(r["eps_lo95_mod"]), float(r["eps_hi95_mod"])],
              "evidence_policy": evidence_policy(cond),
              "evidence": gold_evidence(visible=vis_ev, hidden=["target_y11", "target_epsilon"],
                                        seqs=seqs or truth_sequences(src, layout),
                                        regions=relevant_regions(src, {s: ids[s] for s in STATE_ORDER}),
                                        contexts=[ctx], hits=motif_hits_for(data, src, layout, STATE_ORDER))})
    qid = f"{fid}|d{day}"
    meta = episode_meta(cond, fam, data, day=int(day), high_precision=bool(r["high_precision"]),
                        additive_y11=float(r["additive_y11"]), layout={"ids": ids, "order": layout.order,
                                                                      "swap": layout.swap},
                        visibility={"visible": [[fid, s, int(day)] for s in ("00", "10", "01")],
                                    "hidden": [[fid, "11", int(day)]]}, **donor_info)
    return Episode(condition=cond["condition_id"], item_id=qid, query_id=qid, track="B_missing", inputs=inp,
                   gold=g, meta=meta, sequences=seqs, native=(rep == "native"))


def build_b_panel(cond: dict, data: BuildData, fid: str, day: int, seed, split: str) -> Episode:
    fam = data.families.loc[fid]
    r = data.row(fid, day)
    rep = cond["representation"]
    layout = Layout.canonical()
    cons, seqs = construct_records(fam, layout, rep, True)
    ctx = context(day)
    ids = layout.ids
    y = {s: float(r[f"y{s}"]) for s in STATE_ORDER}
    inp = base_inputs(cond)
    tg = [{"target_id": f"target_y{s}", "kind": "activity", "construct_id": ids[s], "context_id": ctx["context_id"],
           "unit": SCALE_ID, "answer_type": "continuous"} for s in STATE_ORDER]
    tg.append({"target_id": "target_epsilon", "kind": "four_construct_contrast", "context_id": ctx["context_id"],
               "formula": "y11 - y10 - y01 + y00", "unit": SCALE_ID, "answer_type": "continuous"})
    inp.update({"contexts": [ctx], "constructs": cons, "observations": [], "targets": tg,
                "scale_card": public_scale_card(data, day), "evidence_policy": evidence_policy(cond),
                "question": f"Predict the activities of constructs {', '.join(ids[s] for s in STATE_ORDER)} at day "
                            f"{day} and the implied target_epsilon."})
    g = base_gold(cond)
    g.update({"targets": [{"target_id": f"target_y{s}", "value": y[s], "answer_type": "continuous"} for s in STATE_ORDER]
              + [{"target_id": "target_epsilon", "value": float(r["epsilon"]), "answer_type": "continuous"}],
              "panel_targets": {s: f"target_y{s}" for s in STATE_ORDER}, "bounded_loss_c": data.c,
              "epsilon_measured": float(r["epsilon"]), "se_epsilon": float(r["se_eps_mod"]),
              "evidence_policy": evidence_policy(cond),
              "evidence": gold_evidence(visible={}, hidden=[t["target_id"] for t in tg], seqs=seqs,
                                        regions=relevant_regions(fam, ids), contexts=[ctx],
                                        hits=motif_hits_for(data, fam, layout, STATE_ORDER))})
    qid = f"{fid}|d{day}"
    meta = episode_meta(cond, fam, data, day=int(day), high_precision=bool(r["high_precision"]),
                        visibility={"visible": [], "hidden": [[fid, s, int(day)] for s in STATE_ORDER]})
    return Episode(condition=cond["condition_id"], item_id=qid, query_id=qid, track="B_panel", inputs=inp, gold=g,
                   meta=meta, sequences=seqs, native=(rep == "native"))


def build_b_transport(cond: dict, data: BuildData, fid: str, days: Tuple[int, int], seed, split: str) -> Episode:
    s_day, t_day = days
    fam = data.families.loc[fid]
    rs, rt = data.row(fid, s_day), data.row(fid, t_day)
    rep = cond["representation"]
    layout = Layout.canonical()
    cons, seqs = construct_records(fam, layout, rep, True)
    cs, ct = context(s_day), context(t_day)
    ids = layout.ids
    ys = {s: float(rs[f"y{s}"]) for s in STATE_ORDER}
    yt = {s: float(rt[f"y{s}"]) for s in STATE_ORDER}
    obs, vis = [], {}
    k = 0
    for s in STATE_ORDER:
        k += 1
        obs.append(observation(f"e{k}", ids[s], s_day, ys[s]))
        vis[f"e{k}"] = ys[s]
    for s in ("00", "10", "01"):
        k += 1
        obs.append(observation(f"e{k}", ids[s], t_day, yt[s]))
        vis[f"e{k}"] = yt[s]
    inp = base_inputs(cond)
    inp.update({"contexts": [cs, ct], "constructs": cons, "observations": obs,
                "targets": [
                    {"target_id": "target_y11", "kind": "activity", "construct_id": ids["11"],
                     "context_id": ct["context_id"], "unit": SCALE_ID, "answer_type": "continuous"},
                    {"target_id": "target_delta_epsilon", "kind": "contrast_change",
                     "contexts": [cs["context_id"], ct["context_id"]],
                     "formula": "epsilon(target day) - epsilon(source day)", "unit": SCALE_ID,
                     "answer_type": "continuous"}],
                "scale_card": public_scale_card(data, t_day), "evidence_policy": evidence_policy(cond),
                "question": f"Source day {s_day}, target day {t_day}. Predict target_y11 (construct {ids['11']} at day "
                            f"{t_day}) and report target_delta_epsilon."})
    dt = {s: disp(yt[s]) for s in ("00", "10", "01")}
    dsrc = {s: disp(ys[s]) for s in STATE_ORDER}
    src_eps = dsrc["11"] - dsrc["10"] - dsrc["01"] + dsrc["00"]
    eps_ds = yt["11"] - dt["10"] - dt["01"] + dt["00"]
    g = base_gold(cond)
    g.update({"targets": [{"target_id": "target_y11", "value": yt["11"], "answer_type": "continuous"},
                          {"target_id": "target_delta_epsilon", "value": eps_ds - src_eps, "answer_type": "continuous"}],
              "secondary_target_id": "target_delta_epsilon", "required_target_ids": ["target_y11"],
              "bounded_loss_c": data.c, "visible": {"y00": dt["00"], "y10": dt["10"], "y01": dt["01"]},
              "epsilon_measured_displayed_singles": eps_ds, "source_epsilon_displayed": src_eps,
              "epsilon_measured": float(rt["epsilon"]), "y11_measured": yt["11"],
              "evidence_policy": evidence_policy(cond),
              "evidence": gold_evidence(visible=vis, hidden=["target_y11", "target_delta_epsilon"], seqs=seqs,
                                        regions=relevant_regions(fam, ids), contexts=[cs, ct],
                                        hits=motif_hits_for(data, fam, layout, STATE_ORDER))})
    qid = f"{fid}|d{s_day}->d{t_day}"
    meta = episode_meta(cond, fam, data, day=int(t_day), source_day=int(s_day),
                        high_precision=bool(rt["high_precision"]),
                        visibility={"visible": [[fid, s, int(s_day)] for s in STATE_ORDER] +
                                               [[fid, s, int(t_day)] for s in ("00", "10", "01")],
                                    "hidden": [[fid, "11", int(t_day)]]})
    return Episode(condition=cond["condition_id"], item_id=qid, query_id=qid, track="B_transport", inputs=inp,
                   gold=g, meta=meta, sequences=seqs, native=(rep == "native"))


# ----------------------------------------------------------------------------------------- A tracks

def _a_targets(day_ctx: str, prefix: str = "") -> List[dict]:
    return [{"target_id": f"target_contrast_10_vs_00{prefix}", "kind": "contrast", "context_id": day_ctx,
             "formula": "y10 - y00", "unit": SCALE_ID, "answer_type": "continuous"},
            {"target_id": f"target_contrast_11_vs_01{prefix}", "kind": "contrast", "context_id": day_ctx,
             "formula": "y11 - y01", "unit": SCALE_ID, "answer_type": "continuous"},
            {"target_id": f"target_epsilon{prefix}", "kind": "four_construct_contrast", "context_id": day_ctx,
             "formula": "y11 - y10 - y01 + y00", "unit": SCALE_ID, "answer_type": "continuous"}]


def _contrasts(d: Dict[str, float]) -> Dict[str, float]:
    return {"target_contrast_10_vs_00": r2(d["10"] - d["00"]), "target_contrast_11_vs_01": r2(d["11"] - d["01"]),
            "target_epsilon": r2(d["11"] - d["10"] - d["01"] + d["00"])}


def _exact_gold(cond: dict, values: Dict[str, float], required: List[str]) -> dict:
    g = base_gold(cond)
    g.update({"targets": [{"target_id": k, "value": v, "answer_type": "continuous", "tolerance": EXACT_TOL}
                          for k, v in values.items()], "required_target_ids": required})
    return g


def build_a_observed(cond: dict, data: BuildData, fid: str, days: Sequence[int], seed) -> Episode:
    fam = data.families.loc[fid]
    rep = cond["representation"]
    layout = Layout.canonical()
    cons, seqs = construct_records(fam, layout, rep, rep in ("raw", "native"))
    ids = layout.ids
    ctxs = [context(d) for d in days]
    obs, vis, disp_by_day = [], {}, {}
    k = 0
    for d in days:
        r = data.row(fid, d)
        disp_by_day[d] = {s: disp(r[f"y{s}"]) for s in STATE_ORDER}
        for s in STATE_ORDER:
            k += 1
            obs.append(observation(f"e{k}", ids[s], d, disp_by_day[d][s]))
            vis[f"e{k}"] = disp_by_day[d][s]
    inp = base_inputs(cond)
    if len(days) == 1:
        d = days[0]
        targets = _a_targets(f"ctx_d{d}")
        values = _contrasts(disp_by_day[d])
        q = f"Compute the three targets at day {d} from the shown activities."
    else:
        t, u = days
        targets = [{"target_id": "target_epsilon_t", "kind": "four_construct_contrast", "context_id": f"ctx_d{t}",
                    "formula": "y11 - y10 - y01 + y00", "unit": SCALE_ID, "answer_type": "continuous"},
                   {"target_id": "target_epsilon_u", "kind": "four_construct_contrast", "context_id": f"ctx_d{u}",
                    "formula": "y11 - y10 - y01 + y00", "unit": SCALE_ID, "answer_type": "continuous"},
                   {"target_id": "target_delta_epsilon", "kind": "contrast_change", "contexts": [f"ctx_d{t}", f"ctx_d{u}"],
                    "formula": "epsilon_u - epsilon_t", "unit": SCALE_ID, "answer_type": "continuous"}]
        et, eu = _contrasts(disp_by_day[t])["target_epsilon"], _contrasts(disp_by_day[u])["target_epsilon"]
        values = {"target_epsilon_t": et, "target_epsilon_u": eu, "target_delta_epsilon": r2(eu - et)}
        q = f"Day t = {t}, day u = {u}. Compute epsilon at each day and delta_epsilon = epsilon_u - epsilon_t."
    inp.update({"contexts": ctxs, "constructs": cons, "observations": obs, "targets": targets,
                "evidence_policy": evidence_policy(cond), "question": q})
    g = _exact_gold(cond, values, [t["target_id"] for t in targets])
    g["evidence_policy"] = evidence_policy(cond)
    g["evidence"] = gold_evidence(visible=vis, hidden=[], seqs=seqs, regions=relevant_regions(fam, ids) if seqs else {},
                                  contexts=ctxs, hits=[])
    qid = f"{fid}|d{'-'.join(str(d) for d in days)}"
    meta = episode_meta(cond, fam, data, days=list(map(int, days)),
                        visibility={"visible": [[fid, s, int(d)] for d in days for s in STATE_ORDER], "hidden": []})
    return Episode(condition=cond["condition_id"], item_id=qid, query_id=qid, track="A_observed", inputs=inp,
                   gold=g, meta=meta, sequences=seqs, native=(rep == "native"))


def build_a_premise(cond: dict, data: BuildData, fid: str, days: Tuple[int, int], variant: str, seed) -> Episode:
    """Targets at day t from 8 shown values (days t, u). update: a day-t value changes by delta; invariance: a
    day-u value changes (targets unchanged); relabel: A and B exchanged (contrasts swap, epsilon unchanged)."""
    t, u = days
    fam = data.families.loc[fid]
    layout = Layout.canonical()
    cons, _ = construct_records(fam, layout, "none", False)
    ids = layout.ids
    ctxs = [context(t), context(u)]
    obs, vis, dd, eid_of = [], {}, {}, {}
    k = 0
    for d in (t, u):
        r = data.row(fid, d)
        dd[d] = {s: disp(r[f"y{s}"]) for s in STATE_ORDER}
        for s in STATE_ORDER:
            k += 1
            obs.append(observation(f"e{k}", ids[s], d, dd[d][s]))
            vis[f"e{k}"] = dd[d][s]
            eid_of[(d, s)] = f"e{k}"
    rg = rng_for("premise", seed, fid, variant)
    vals_t = dict(dd[t])
    if variant in ("update", "invariance"):
        s = rg.choice(STATE_ORDER)
        delta = rg.choice((-0.6, -0.3, 0.3, 0.6))
        d_ch = t if variant == "update" else u
        old = dd[d_ch][s]
        new = r2(old + delta)
        text = (f"Hypothetical premise: suppose the activity of construct {ids[s]} at day {d_ch} (evidence "
                f"{eid_of[(d_ch, s)]}) were {new:.2f} instead of the shown {old:.2f}; all other values are unchanged.")
        prem = {"premise_id": "p1", "kind": "value_change", "construct_id": ids[s], "context_id": f"ctx_d{d_ch}",
                "evidence_id": eid_of[(d_ch, s)], "new_value": new, "text": text}
        if variant == "update":
            vals_t[s] = new
        extra = {"premise_state": s, "premise_day": d_ch, "premise_delta": delta}
        values = _contrasts(vals_t)
    elif variant == "relabel":
        text = ("Hypothetical premise: suppose the motif labels A and B were exchanged, so the construct shown as "
                f"design state 10 ({ids['10']}) is called state 01 and the one shown as 01 ({ids['01']}) is called "
                "state 10. Compute the targets under the new labels.")
        prem = {"premise_id": "p1", "kind": "relabel", "text": text}
        swapped = {"00": vals_t["00"], "10": vals_t["01"], "01": vals_t["10"], "11": vals_t["11"]}
        values = _contrasts(swapped)
        extra = {}
    else:
        raise ContractError(f"unknown premise variant {variant}")
    inp = base_inputs(cond)
    targets = _a_targets(f"ctx_d{t}")
    inp.update({"contexts": ctxs, "constructs": cons, "observations": obs, "targets": targets, "premises": [prem],
                "evidence_policy": evidence_policy(cond),
                "question": f"Apply premise p1, then compute the three targets at day {t}."})
    g = _exact_gold(cond, values, [x["target_id"] for x in targets])
    g["evidence_policy"] = evidence_policy(cond)
    g["evidence"] = gold_evidence(visible=vis, hidden=[], seqs={}, regions={}, contexts=ctxs, hits=[])
    g["unpremised_values"] = _contrasts(dd[t])
    qid = f"{fid}|d{t}-{u}|{variant}"
    meta = episode_meta(cond, fam, data, days=[int(t), int(u)], variant=variant,
                        visibility={"visible": [[fid, s, int(d)] for d in (t, u) for s in STATE_ORDER], "hidden": []},
                        **extra)
    return Episode(condition=cond["condition_id"], item_id=qid, query_id=qid, track="A_premise", inputs=inp, gold=g,
                   meta=meta, sequences={}, native=False)


# ----------------------------------------------------------------------------------------- atomic + sanity

ATOMIC_RAW_SUBTASKS = ("edit_count", "first_diff", "substring_match", "gc_count", "identical")


def build_atomic(cond: dict, data: BuildData, fid: str, subtask: str, seed) -> Episode:
    fam = data.families.loc[fid]
    rep = cond["representation"]
    rg = rng_for("atomic", seed, fid, subtask, cond["condition_id"])
    alt = rg.choice(("10", "01", "11"))
    s0, s1 = str(fam["insert_00"]), str(fam[f"insert_{alt}"])
    diffs = diff_positions(s0, s1)
    qual = {}
    if subtask == "identical":
        same = rg.random() < 0.5
        seqs = {"c1": s0, "c2": s0 if same else s1}
        ans, atype = (1 if same else 0), "binary"
        q = "Are constructs c1 and c2 identical sequences? Answer 1 for yes, 0 for no."
        qual = {"same": same}
    elif subtask == "edit_count":
        seqs = {"c1": s0, "c2": s1}
        ans, atype = len(diffs), "integer"
        q = "At how many positions do constructs c1 and c2 differ?"
    elif subtask == "first_diff":
        seqs = {"c1": s0, "c2": s1}
        ans, atype = (diffs[0] if diffs else -1), "integer"
        q = "What is the smallest 0-based position at which constructs c1 and c2 differ?"
    elif subtask == "substring_match":
        seqs = {"c1": s0}
        st = rg.randrange(0, len(s0) - 8)
        sub = s0[st:st + 8]
        truth = rg.random() < 0.5
        if not truth:
            j = rg.randrange(8)
            sub = sub[:j] + rg.choice([b for b in "ACGT" if b != sub[j]]) + sub[j + 1:]
        ans, atype = (1 if truth else 0), "binary"
        q = f"Is the substring of construct c1 over [{st}, {st + 8}) exactly {sub}? Answer 1 for yes, 0 for no."
        qual = {"truth": truth}
    elif subtask == "gc_count":
        seqs = {"c1": s0}
        st = rg.randrange(0, len(s0) - 20)
        ans, atype = sum(1 for ch in s0[st:st + 20] if ch in "GC"), "integer"
        q = f"How many bases of construct c1 within [{st}, {st + 20}) are G or C?"
    else:
        raise ContractError(f"unknown atomic subtask {subtask}")
    if rep == "native" and subtask != "identical":
        raise ContractError("native atomic items are 'identical' only (no DNA in the question)")
    cons = []
    for cid, sq in seqs.items():
        rec = {"construct_id": cid, "length_bp": len(sq), "role": "query"}
        if rep == "raw":
            rec["dna"] = sq
        else:
            rec["dna_handle"] = None
        cons.append(rec)
    inp = base_inputs(cond)
    inp.update({"constructs": cons, "subtask": subtask, "question": q,
                "targets": [{"target_id": "target_answer", "kind": subtask, "answer_type": atype}],
                "evidence_policy": {"claims": "optional", "request_sequence_claim": False,
                                    "request_context_claim": False, "request_computation_claim": False}})
    g = base_gold(cond)
    g.update({"targets": [{"target_id": "target_answer", "value": ans, "answer_type": atype, "tolerance": 0.0}],
              "required_target_ids": ["target_answer"], "evidence_policy": inp["evidence_policy"],
              "evidence": gold_evidence(visible={}, hidden=[], seqs=seqs, regions={}, contexts=[], hits=[])})
    qid = f"{fid}|{subtask}|{alt}"
    meta = episode_meta(cond, None, data, family_id=fid, subtask=subtask, answer=ans, **qual)
    return Episode(condition=cond["condition_id"], item_id=qid, query_id=qid, track="atomic", inputs=inp, gold=g,
                   meta=meta, sequences=seqs, native=(rep == "native"))


def build_sanity(cond: dict, k: int, seed) -> Episode:
    rg = rng_for("sanity", seed, k)
    v = r2(rg.uniform(-3, 3))
    inp = base_inputs(cond)
    inp.update({"targets": [{"target_id": "target_answer", "kind": "echo", "answer_type": "continuous"}],
                "question": f"Report the value {v:.2f} for target_answer.",
                "evidence_policy": {"claims": "optional", "request_sequence_claim": False,
                                    "request_context_claim": False, "request_computation_claim": False}})
    g = base_gold(cond)
    g.update({"targets": [{"target_id": "target_answer", "value": v, "answer_type": "continuous", "tolerance": 0.0}],
              "required_target_ids": ["target_answer"], "evidence_policy": inp["evidence_policy"], "evidence": {}})
    qid = f"sanity|{k}"
    return Episode(condition=cond["condition_id"], item_id=qid, query_id=qid, track="protocol_sanity", inputs=inp,
                   gold=g, meta=episode_meta(cond, None, data=None, value=v), sequences={}, native=False)


# ----------------------------------------------------------------------------------------- panels

def stratified_panel(data: BuildData, split: str, n_families: Optional[int], seed, all_days: bool = True) -> List[str]:
    """Families of `split` eligible on every day (or any day), ordered by a seeded round-robin over (label, y00
    tertile at day 3) strata so any prefix is balanced; returns the first n (all if None)."""
    el = data.eligible(split)
    cnt = el.groupby("family_id")["day"].nunique()
    fams = sorted(cnt[cnt == 3].index if all_days else cnt.index)
    d3 = data.fd[(data.fd["day"] == 3) & data.fd["family_id"].isin(fams)].set_index("family_id")
    cuts = np.quantile(d3["y00"], [1 / 3, 2 / 3])
    strata: Dict[tuple, List[str]] = {}
    for f in fams:
        t = int(np.searchsorted(cuts, d3.loc[f, "y00"]))
        strata.setdefault((d3.loc[f, "label_ordered"], t), []).append(f)
    rg = rng_for("panel", seed, split)
    keys = sorted(strata)
    rg.shuffle(keys)
    for k in keys:
        strata[k].sort(key=lambda f: hashlib.sha256(f"{seed}|{f}".encode()).hexdigest())
    order, i = [], 0
    while any(strata[k] for k in keys):
        for k in keys:
            if strata[k]:
                order.append(strata[k].pop(0))
        i += 1
    return order[:n_families] if n_families else order


def train_families(data: BuildData, seed, n: int) -> List[str]:
    el = data.eligible("train")
    cnt = el.groupby("family_id")["day"].nunique()
    fams = sorted(cnt[cnt == 3].index)
    rg = rng_for("train_items", seed)
    rg.shuffle(fams)
    return fams[:n] if n <= len(fams) else [fams[i % len(fams)] for i in range(n)]
