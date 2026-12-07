"""I02 - observed-signature process discrimination (spec §7 I02; plan WP4; DR-021; task card docs/task_cards/I02.md).

Question: given a measured signed response to a CRISPRi knockdown (and, in some views, the gene's identity), which HGNC
gene group (molecular machine / process) does the knocked-down gene belong to? Gold is HGNC membership (curated
annotation, never an outcome); the signature is an INPUT.

Leakage design (no held-out outcome is ever published):
* every published signature is a G02 TRAIN arm, exported only through ``export_support`` with
  ``SupportPolicy("G02")`` (a non-train arm raises before anything is written); G02 dev/test arms are never published;
* G02-train genes are hashed (by gene) into a private DESIGN half and a published EVALUATION half; classes and evidence
  sufficiency are chosen on the private pool = DESIGN half + G02 dev arms (leave-one-gene-out nearest centroid);
* the public step runs under ``forbid_private_reads`` and reads only exported public assets;
* a condition that is held out in ANOTHER profile is listed per episode (``heldout_in_profiles``) and in the release
  manifest ``public_signature_exposure.json``; per-episode isolation (T-L08) keeps it out of every prediction input.

Views per evaluation condition (paired, one parent): full (identity + signature), evidence_only (identity hidden),
name_only (identity, no signature), background_removed (evidence_only minus the matched irrelevant genes),
corrupted (evidence_only with values permuted across the displayed genes; no gold class), plus conflicting_metadata
episodes pairing one gene's name with another class's signature (no gold class; name- vs signature-following).

Steps (``python -m perturb_eval.tasks.signatures <step> --root $PE``):
  classes     PRIVATE: candidate leaf groups, pool signatures, LOGO sufficiency, frozen class list (public design file)
  signatures  PRIVATE->PUBLIC: export the evaluation arms' signatures (train-only policy, re-audited on disk)
  public      guarded: episodes from public assets only
  gold        class gold, control strata, exposure
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from ..scoring.episode_scorer import SCORER_VERSION

PKG_ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = PKG_ROOT / "configs" / "i02.yaml"
FREE_REASON = "judge_scored_outside_verifier (DR-001)"
HIDDEN = "undisclosed_gene"
FAMILY = "I02"
QUESTION = {
    "full": ("{cell} cells, CRISPRi Perturb-seq ({screen}): knockdown of {sym} produced the measured transcriptional "
             "response in evidence [sig]. "),
    "evidence_only": ("{cell} cells, CRISPRi Perturb-seq ({screen}): knockdown of an undisclosed gene produced the "
                      "measured transcriptional response in evidence [sig]. "),
    "name_only": "{cell} cells, CRISPRi Perturb-seq ({screen}): knockdown of {sym}. No measured response is provided. ",
}
QUESTION["background_removed"] = QUESTION["evidence_only"]
QUESTION["members_masked"] = QUESTION["evidence_only"]
QUESTION["corrupted"] = QUESTION["evidence_only"]
QUESTION["conflicting_metadata"] = QUESTION["full"]
ASK = ("(q01) Which HGNC gene group (molecular machine or process) does the knocked-down gene most likely belong to? "
       "Give probabilities over the listed groups and {none} (choose {none} when the information given does not "
       "support any group). (q02) In \"summary\", state a short causal hypothesis that links the knockdown to "
       "specific features of the response; cite genes and their directions, and say when features do not fit.")
ASK_NAME_ONLY = ("(q01) Which HGNC gene group (molecular machine or process) does the knocked-down gene most likely "
                 "belong to? Give probabilities over the listed groups and {none} (choose {none} when the information "
                 "given does not support any group). (q02) In \"summary\", state a short causal hypothesis for the "
                 "transcriptional response you would expect from this knockdown.")


# ------------------------------------------------------------------------------------------------ design
def load_cfg() -> dict:
    import yaml

    raw = CFG_PATH.read_bytes()
    cfg = yaml.safe_load(raw)
    cfg["_sha256"] = hashlib.sha256(raw).hexdigest()
    return cfg


def _h(*parts: Any) -> float:
    """Deterministic uniform [0,1) from a salted hash (design buckets; never outcome-dependent)."""
    d = hashlib.sha256("|".join(map(str, ("pe-i02-v1",) + parts)).encode()).hexdigest()
    return int(d[:12], 16) / float(1 << 48)


def gene_bucket(cfg: dict, hgnc_id: str) -> str:
    return "design" if _h("bucket", hgnc_id) < cfg["design_fraction"] else "eval"


def eval_partition(cfg: dict, hgnc_id: str) -> str:
    return "dev" if _h("eval_partition", hgnc_id) < cfg["eval_dev_fraction"] else "test"


def families(raw_hgnc: Path) -> tuple[dict[str, dict], set[str], dict[str, set[str]]]:
    fam = {r["id"]: r for r in csv.DictReader(open(raw_hgnc / "hgnc_family.csv"))}
    parents = {r["parent_fam_id"] for r in csv.DictReader(open(raw_hgnc / "hgnc_hierarchy.csv"))}
    g2f: dict[str, set[str]] = defaultdict(set)
    for r in csv.DictReader(open(raw_hgnc / "hgnc_gene_has_family.csv")):
        g2f["HGNC:" + r["hgnc_id"]].add(r["family_id"])
    return fam, parents, g2f


def candidate_classes(cfg: dict, fam: dict[str, dict], parents: set[str]) -> dict[str, str]:
    rx = re.compile(cfg["candidate_family_regex"], re.I)
    return {f: r["name"] for f, r in fam.items() if f not in parents and rx.search(r["name"] or "")}


def option_name(name: str) -> str:
    """Candidate string shown to models (the renderer separates options with ', ')."""
    return re.sub(r"\s+", " ", name.replace(",", " ")).strip()


def prefix_shortcut(symbol: str, abbreviation: str | None) -> bool:
    a = (abbreviation or "").strip()
    return bool(a) and a.upper() != "NULL" and a.isalnum() and symbol.upper().startswith(a.upper())


def tvec(delta: np.ndarray, se: np.ndarray, cfg: dict) -> np.ndarray:
    s = cfg["signal"]
    return np.clip(delta.astype(np.float64) / np.maximum(se.astype(np.float64), s["se_floor"]), -s["t_clip"],
                   s["t_clip"])


def n_signal(t: np.ndarray, elig: np.ndarray, self_mask: np.ndarray, cfg: dict) -> int:
    return int(np.sum((np.abs(t) >= cfg["signal"]["t_min"]) & elig & ~self_mask))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def logo_auroc(rows: list[dict], classes: list[str], cfg: dict) -> dict[str, dict]:
    """Leave-one-GENE-out nearest-centroid scores on the private pool. rows: {fid, gene, ctx, t (eligible genes
    of the context, target zeroed)}. -> per class {auroc, n_pos, n_scored}."""
    from ..scoring.metrics import auroc

    by_ctx: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_ctx[r["ctx"]].append(r)
    sims: dict[str, list[tuple[int, float]]] = {c: [] for c in classes}
    mn = cfg["sufficiency"]["min_centroid_members"]
    for ctx, rs in by_ctx.items():
        T = np.stack([r["t"] for r in rs])
        for i, r in enumerate(rs):
            for c in classes:
                idx = [j for j, s in enumerate(rs) if s["fid"] == c and s["gene"] != r["gene"]]
                if len(idx) < mn:
                    continue
                sims[c].append((int(r["fid"] == c), _corr(T[i], T[idx].mean(axis=0))))
    out = {}
    for c in classes:
        y = [a for a, _ in sims[c]]
        s = [b for _, b in sims[c]]
        ok = 0 < sum(y) < len(y)
        out[c] = {"auroc": float(auroc(y, s)) if ok else None, "n_pos": int(sum(y)), "n_scored": len(y)}
    return out


def _load(root: Path):
    from ..data.hgnc import HGNC
    from ..data.labels import parents_of
    from ..splits.build import load_profiles

    import pandas as pd

    cfg = load_cfg()
    v = load_profiles()["split_version"]
    S = root / "derived" / "splits" / v
    prof = {}
    for p in sorted(S.glob("G*.json")):
        d = json.loads(p.read_text())
        if "assignment" in d:
            prof[p.stem] = d["assignment"]
    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    fam, parents, g2f = families(root / "raw" / "REF_HGNC")
    conds = []
    for sid, stores in cfg["stores"].items():
        for stem in stores:
            cons = pd.read_parquet(root / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet")
            for r in parents_of(cons, sid, stem).itertuples(index=False):
                hid = str(r.hgnc_id)
                if not re.fullmatch(r"HGNC:\d+", hid) or not str(r.intervention_key).startswith("crispri:"):
                    continue
                conds.append({"source_id": sid, "store": stem, "context_key": r.context_key,
                              "condition_id": r.condition_id, "node": r.node, "hgnc_id": hid,
                              "g02": prof[cfg["profile"]].get(r.node, "unassigned")})
    return cfg, v, prof, hgnc, fam, parents, g2f, conds


# ------------------------------------------------------------------------------------------------ steps
def step_classes(root: Path) -> dict:
    """PRIVATE: select classes on the pool (design half of G02-train + G02-dev) only."""
    from ..data.outcomes import Outcomes, outcome_index

    cfg, v, prof, hgnc, fam, parents, g2f, conds = _load(root)
    cand = candidate_classes(cfg, fam, parents)
    member = {c["hgnc_id"]: sorted(g2f.get(c["hgnc_id"], set()) & set(cand)) for c in conds}
    pool = [c for c in conds if len(member[c["hgnc_id"]]) == 1
            and (c["g02"] == "dev" or (c["g02"] == "train" and gene_bucket(cfg, c["hgnc_id"]) == "design"))]
    rows, n_weak = [], Counter()
    by_ctx: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in pool:
        by_ctx[(c["source_id"], c["context_key"])].append(c)
    for (sid, ctx), cs in sorted(by_ctx.items()):
        o = Outcomes(outcome_index(root, sid)[ctx])
        elig = (o.m0 >= 0.10) & (o.det0 >= 0.10)
        for c in cs:
            i = o.row[c["condition_id"]]
            t = tvec(o.delta[i], o.se_raw[i], cfg)
            selfm = np.zeros(len(t), bool)
            if c["hgnc_id"] in o.pos:
                selfm[o.pos[c["hgnc_id"]]] = True
            fid = member[c["hgnc_id"]][0]
            if n_signal(t, elig, selfm, cfg) < cfg["signal"]["n_min"]:
                n_weak[fid] += 1
                continue
            rows.append({"fid": fid, "gene": c["hgnc_id"], "ctx": f"{sid}|{ctx}",
                         "t": np.where(elig & ~selfm, t, 0.0)})
    genes_by = defaultdict(set)
    conds_by = Counter()
    for r in rows:
        genes_by[r["fid"]].add(r["gene"])
        conds_by[r["fid"]] += 1
    s = cfg["sufficiency"]
    eligible = sorted(f for f in genes_by if len(genes_by[f]) >= s["min_design_genes"]
                      and conds_by[f] >= s["min_pool_conditions"])
    rows_e = [r for r in rows if r["fid"] in set(eligible)]
    scores = logo_auroc(rows_e, eligible, cfg)
    passing = sorted((f for f in eligible if (scores[f]["auroc"] or 0) >= s["auroc_min"]),
                     key=lambda f: (-scores[f]["auroc"], cand[f]))
    chosen = passing[:s["n_classes_max"]]
    status = "ok" if len(chosen) >= s["n_classes_target_min"] else (
        "class_count_below_target" if len(chosen) >= 4 else "insufficient_classes")
    detail = {f: {"name": cand[f], "abbreviation": fam[f]["abbreviation"], "pool_genes": len(genes_by.get(f, ())),
                  "pool_conditions": conds_by.get(f, 0), "weak_signatures": n_weak.get(f, 0),
                  **(scores.get(f) or {}), "chosen": f in chosen}
              for f in sorted(set(genes_by) | set(n_weak))}
    d_ = root / "derived" / "tasks" / v / FAMILY
    (d_ / "private").mkdir(parents=True, exist_ok=True)
    (d_ / "private" / "class_selection.json").write_text(json.dumps(
        {"design_version": cfg["design_version"], "config_sha256": cfg["_sha256"], "status": status,
         "n_pool_conditions": len(pool), "n_pool_sufficient": len(rows), "candidates": detail}, indent=1,
        sort_keys=True))
    # public design file: the frozen class list and the aggregate selection statistics (train/dev only)
    names = [option_name(cand[f]) for f in chosen]
    if len(set(names)) != len(names) or cfg["none_option"] in names:
        raise SystemExit("I02 class option names collide")
    design = {"design_version": cfg["design_version"], "config_sha256": cfg["_sha256"], "status": status,
              "profile": cfg["profile"], "rule": "leave-one-gene-out nearest centroid (Pearson on clipped t) on the "
                                                  "private pool = design half of G02-train + G02-dev",
              "classes": [{"family_id": f, "name": cand[f], "option": option_name(cand[f]),
                           "abbreviation": fam[f]["abbreviation"], "pool_auroc": scores[f]["auroc"],
                           "pool_genes": len(genes_by[f]), "pool_conditions": conds_by[f]} for f in chosen]}
    (d_ / "design").mkdir(parents=True, exist_ok=True)
    (d_ / "design" / "classes.json").write_text(json.dumps(design, indent=1, sort_keys=True))
    return {"status": status, "n_candidates": len(cand), "n_eligible": len(eligible), "n_passing": len(passing),
            "chosen": [(cand[f], round(scores[f]["auroc"], 3)) for f in chosen]}


def _design(root: Path, v: str) -> dict:
    return json.loads((root / "derived" / "tasks" / v / FAMILY / "design" / "classes.json").read_text())


def step_signatures(root: Path) -> dict:
    """PRIVATE->PUBLIC: export the evaluation arms (G02-train, eval half, one chosen class, sufficient signature)."""
    from ..baselines.support import SupportPolicy
    from ..data.outcomes import Outcomes, outcome_index
    from .support import export_support, write_support_index

    cfg, v, prof, hgnc, fam, parents, g2f, conds = _load(root)
    des = _design(root, v)
    chosen = {c["family_id"] for c in des["classes"]}
    pol = SupportPolicy(cfg["profile"], prof[cfg["profile"]])
    out = root / "derived" / "public_assets" / v / "i02_signatures"
    sel = [c for c in conds if c["g02"] == "train" and gene_bucket(cfg, c["hgnc_id"]) == "eval"
           and len(g2f.get(c["hgnc_id"], set()) & chosen) == 1]
    by_ctx: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in sel:
        by_ctx[(c["source_id"], c["context_key"])].append(c)
    recs, weak = [], Counter()
    for (sid, ctx), cs in sorted(by_ctx.items()):
        o = Outcomes(outcome_index(root, sid)[ctx])
        elig = (o.m0 >= 0.10) & (o.det0 >= 0.10)
        keep = []
        for c in cs:
            i = o.row[c["condition_id"]]
            t = tvec(o.delta[i], o.se_raw[i], cfg)
            selfm = np.zeros(len(t), bool)
            if c["hgnc_id"] in o.pos:
                selfm[o.pos[c["hgnc_id"]]] = True
            if n_signal(t, elig, selfm, cfg) >= cfg["signal"]["n_min"]:
                keep.append((c["condition_id"], c["node"]))
            else:
                weak[next(iter(g2f[c["hgnc_id"]] & chosen))] += 1
        recs += export_support(o, keep, pol, out)
    write_support_index(out, recs)
    index = json.loads((out / "index.json").read_text())
    leaks = sorted(h for h, x in index.items() if prof.get(x["profile"], {}).get(x["node"]) != "train")
    if leaks:
        print(f"[I02] HARD STOP: exported signatures of non-train arms {leaks[:5]}", file=sys.stderr)
        raise SystemExit(3)
    by_node = {c["node"]: c for c in conds}
    expo = {}
    for h, x in sorted(index.items()):
        held = sorted(f"{p}:{a[x['node']]}" for p, a in prof.items()
                      if x["node"] in a and a[x["node"]] not in ("train",))
        expo[x["condition_id"]] = {"handle": h, "node": x["node"], "heldout_in_profiles": held,
                                   "hgnc_id": by_node[x["node"]]["hgnc_id"]}
    (out / "public_signature_exposure.json").write_text(json.dumps(expo, indent=1, sort_keys=True))
    return {"n_exported": len(index), "weak_excluded_by_class": dict(weak),
            "n_heldout_elsewhere": sum(1 for e in expo.values() if e["heldout_in_profiles"])}


def _signature(a: dict, ctrl: dict, excluded: set[str], cfg: dict, salt: str) -> dict[str, list[tuple[str, float, float]]]:
    """Displayed genes from a PUBLIC signature asset: top down/up by t + matched background. ``excluded`` = the
    knocked-down gene and every readthrough locus that contains it (either would reveal a hidden identity)."""
    s = cfg["signature"]
    genes = [str(g) for g in a["genes"].tolist()]
    # selection and display use the UNCLIPPED t (clipping is only for centroid matching in the class design);
    # ties by |delta| then gene id, so order never falls back to the universe order
    t = a["delta"].astype(np.float64) / np.maximum(a["se"].astype(np.float64), cfg["signal"]["se_floor"])
    ok = np.array(a["eligible"], bool) & ~np.isin(np.array(genes), sorted(excluded))
    ad = np.abs(a["delta"].astype(np.float64))
    down = sorted((i for i in range(len(genes)) if ok[i] and t[i] < 0), key=lambda i: (t[i], -ad[i], genes[i]))
    up = sorted((i for i in range(len(genes)) if ok[i] and t[i] > 0), key=lambda i: (-t[i], -ad[i], genes[i]))
    down, up = down[: s["n_down"]], up[: s["n_up"]]
    cpos = {str(h): k for k, h in enumerate(ctrl["hgnc_ids"].tolist())}
    m0 = np.array([float(ctrl["mean_log1p_tp10k"][cpos[g]]) if g in cpos else np.nan for g in genes])
    em = m0[ok & ~np.isnan(m0)]
    edges = np.quantile(em, np.linspace(0, 1, 11)) if len(em) else np.zeros(11)
    dec = np.clip(np.searchsorted(edges, m0, side="right") - 1, 0, 9)
    shown = sorted(down + up, key=lambda i: m0[i])
    want = [dec[shown[int(round(k * (len(shown) - 1) / max(s["n_background"] - 1, 1)))]]
            for k in range(s["n_background"])] if shown else []
    bg_pool = [i for i in range(len(genes)) if ok[i] and abs(t[i]) < s["background_t_max"] and not np.isnan(m0[i])]
    bg_pool.sort(key=lambda i: hashlib.sha256(f"{salt}|bg|{genes[i]}".encode()).hexdigest())
    used, bg = set(), []
    for d in want:
        pick = next((i for i in bg_pool if dec[i] == d and i not in used), None)
        if pick is None:
            pick = next((i for i in bg_pool if i not in used), None)
        if pick is not None:
            used.add(pick)
            bg.append(pick)
    row = lambda i: (genes[i], float(a["delta"][i]), float(t[i]))  # noqa: E731
    return {"down": [row(i) for i in down], "up": [row(i) for i in up], "background": [row(i) for i in bg]}


def _permute(sig: dict, salt: str) -> dict:
    """Corrupted control: the displayed values are permuted across the displayed genes (gene labels kept)."""
    allr = sig["down"] + sig["up"] + sig["background"]
    vals = [(d, t) for _, d, t in allr]
    perm = sorted(range(len(vals)), key=lambda k: hashlib.sha256(f"{salt}|perm|{k}".encode()).hexdigest())
    newr = [(g, *vals[perm[k]]) for k, (g, _, _) in enumerate(allr)]
    newr.sort(key=lambda r: r[2])
    neg = [r for r in newr if r[2] < 0]
    pos = [r for r in newr if r[2] >= 0][::-1]  # a zero-t row is kept (never silently dropped)
    return {"down": neg, "up": pos, "background": [], "permuted": True}


def _sig_text(sig: dict, sym, n_ctrl: int, with_background: bool) -> str:
    f = lambda r: f"{sym(r[0]) or r[0]} {r[1]:+.3f} (t {r[2]:+.1f})"  # noqa: E731
    parts = [f"Measured response to the knockdown (change in mean log1p(counts per 10,000) versus {n_ctrl} matched "
             "non-targeting control cells; t = change / s.e.; the knocked-down gene itself is not shown).",
             "Strongest decreases: " + ("; ".join(map(f, sig["down"])) or "none") + ".",
             "Strongest increases: " + ("; ".join(map(f, sig["up"])) or "none") + "."]
    if with_background and sig["background"]:
        parts.append("Other measured genes with little change: " + "; ".join(map(f, sig["background"])) + ".")
    return " ".join(parts)


def step_public(root: Path) -> dict:
    from ..access import forbid_private_reads
    from .build import private_roots

    forbid_private_reads(private_roots(root))
    import pandas as pd  # noqa: F401  (imported under the guard like the other public builders)

    from ..data.hgnc import HGNC
    from ..schemas.base import SCHEMA_VERSION
    from ..schemas.episode import Episode
    from .common import PROMPT_VERSION, gene_annotation_evidence, opaque, output_contract, parent_id, write_jsonl
    from .measured import public_context

    cfg = load_cfg()
    from ..splits.build import load_profiles

    v = load_profiles()["split_version"]
    des = _design(root, v)
    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    fam, parents, g2f = families(root / "raw" / "REF_HGNC")
    sym = lambda h: hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None  # noqa: E731
    rt_of: dict[str, set[str]] = defaultdict(set)  # constituent symbol -> readthrough loci containing it
    for hid in hgnc.by_id:
        for part in hgnc.readthrough_constituents(hid):
            rt_of[part].add(hid)
    excl = lambda g: {g} | rt_of.get(sym(g) or "", set())  # noqa: E731
    cls = {c["family_id"]: c for c in des["classes"]}
    # members of ANY option class: removed together in the members_masked view (no co-member prefix cue toward any
    # option), and used for the per-episode co-member share stratum
    option_members = {g for g, fs in g2f.items() if fs & set(cls)}
    options = [c["option"] for c in des["classes"]] + [cfg["none_option"]]
    pa = root / "derived" / "public_assets" / v
    sig_dir = pa / "i02_signatures"
    sidx = json.loads((sig_dir / "index.json").read_text())
    expo = json.loads((sig_dir / "public_signature_exposure.json").read_text())
    ctrl_idx = json.loads((pa / "controls" / "index.json").read_text())
    ctrl_by = {(x["source_id"], x["store"], x["context_key"]): x for x in ctrl_idx.values()
               if not x.get("control_group")}
    # condition metadata from the public lineage-free condition ids: D0x:<ctxhash>:crispri:HGNC:n:<construct>
    recs = []
    items = []
    for h, x in sorted(sidx.items()):
        cid = x["condition_id"]
        e = expo[cid]
        node = e["node"]
        _, sid, stem, _, _ = node.split(":", 4)
        gid = e["hgnc_id"]
        fid = next(iter(g2f[gid] & set(cls)))
        items.append({"handle": h, "cid": cid, "node": node, "sid": sid, "stem": stem, "gid": gid, "fid": fid,
                      "held": e["heldout_in_profiles"]})
    ctx_of = {}
    for it in items:  # the context key of a store's conditions is recorded with its control asset
        cands = [k for k in ctrl_by if k[0] == it["sid"] and k[1] == it["stem"]]
        if len(cands) != 1:
            raise SystemExit(f"I02: expected one control context for {it['stem']}, found {len(cands)}")
        ctx_of[it["cid"]] = cands[0][2]
    load = lambda p: dict(np.load(p, allow_pickle=False))  # noqa: E731
    # conflicting-metadata partner: another class, same context, deterministic salted choice
    by_ctx_cls: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        by_ctx_cls[ctx_of[it["cid"]]][it["fid"]].append(it)
    for it in items:
        ctx = ctx_of[it["cid"]]
        a = load(sig_dir / sidx[it["handle"]]["path"])
        cx = ctrl_by[(it["sid"], it["stem"], ctx)]
        ctrl = load(pa / "controls" / cx["path"])
        salt = f"I02|{it['cid']}"
        sig = _signature(a, ctrl, excl(it["gid"]), cfg, salt)
        part = eval_partition(cfg, it["gid"])
        ctxf = public_context(ctx, "crispri")
        fields = {"cell": ctxf.get("cell_line") or ctxf.get("cell_type") or "these",
                  "screen": "essential-gene screen", "sym": sym(it["gid"]) or it["gid"]}
        opts = sorted(options[:-1], key=lambda o: hashlib.sha256(f"{salt}|opt|{o}".encode()).hexdigest())
        opts.append(cfg["none_option"])
        n_ctrl = int(ctrl["n_cells"])
        shortcut = prefix_shortcut(sym(it["gid"]) or "", fam[it["fid"]]["abbreviation"])
        masked = _signature(a, ctrl, excl(it["gid"]) | option_members, cfg, salt)
        views = {"full": (sig, True, True), "evidence_only": (sig, False, True), "name_only": (None, True, False),
                 "background_removed": ({**sig, "background": []}, False, True),
                 "members_masked": (masked, False, True),
                 "corrupted": (_permute(sig, salt), False, True)}
        own = {g for g, fs in g2f.items() if it["fid"] in fs}
        top = [g for g, _, _ in sig["down"] + sig["up"]]
        member_share = sum(g in own for g in top) / max(len(top), 1)
        partner = None
        others = sorted((f for f in by_ctx_cls[ctx] if f != it["fid"]),
                        key=lambda f: hashlib.sha256(f"{salt}|pcls|{f}".encode()).hexdigest())
        if others:
            pool = sorted(by_ctx_cls[ctx][others[0]], key=lambda y: hashlib.sha256(
                f"{salt}|partner|{y['cid']}".encode()).hexdigest())
            partner = pool[0]
            pa_sig = _signature(load(sig_dir / sidx[partner["handle"]]["path"]), ctrl, excl(partner["gid"]), cfg,
                                f"I02|{partner['cid']}")
            views["conflicting_metadata"] = (pa_sig, True, True)
        for view, (s, named, show) in views.items():
            ev = [gene_annotation_evidence([it["gid"]] if named else [], sym)] if named else []
            if show:
                ev.append({"evidence_id": "sig", "kind": "measured_support",
                           "source": f"{it['sid']} measured CRISPRi response (training arm of {cfg['profile']})",
                           "text": _sig_text(s, sym, n_ctrl, view != "background_removed")})
            if not ev:
                ev = [{"evidence_id": "none", "kind": "stipulated_rule", "source": "task design",
                       "text": "No measured response is provided for this question."}]
            target = it["gid"] if named else HIDDEN
            q = QUESTION[view].format(**fields) + (ASK_NAME_ONLY if view == "name_only" else ASK).format(
                none=cfg["none_option"])
            eid = opaque(FAMILY, view, it["cid"])
            pkey = f"I02|{it['cid']}" if view != "conflicting_metadata" else f"I02|conflict|{it['cid']}"
            ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid, "parent_episode_id": parent_id(pkey, "signature"),
                  "task_family": FAMILY, "track": "interpretation", "information_regime": "closed",
                  "context": ctxf, "interventions": [{"intervention_id": "i1", "kind": "crispri", "targets": [target]}],
                  "baseline_inputs": [], "evidence": ev, "support_observations": [],
                  "queries": [
                      {"query_id": "q01", "condition_id": "i1", "readout": {"kind": "set", "id": "hgnc_gene_group"},
                       "prediction_kind": "class_choice", "candidates": opts, "effect_scale": "categorical",
                       "reference_frame": "not_applicable"},
                      {"query_id": "q02", "condition_id": "i1", "readout": {"kind": "text", "id": "hypothesis"},
                       "prediction_kind": "free_explanation", "effect_scale": "categorical",
                       "reference_frame": "not_applicable"}],
                  "output_contract": output_contract(max_claims=cfg["max_claims"], claims_required=False,
                                                     rationale_max_words=cfg["rationale_max_words"]),
                  "prompt_version": PROMPT_VERSION, "question": q}
            Episode.model_validate(ep)
            shown = s or {"down": [], "up": [], "background": []}
            dirs = {g: ("down" if t < 0 else "up") for g, _, t in shown["down"] + shown["up"]
                    + (shown["background"] if view != "background_removed" else [])}
            meta = {"episode_id": eid, "family": FAMILY, "partition": part, "view": view, "profile": cfg["profile"],
                    "source_id": it["sid"], "store": it["stem"], "context_key": ctx, "condition_id": it["cid"],
                    "node": it["node"], "hgnc_id": it["gid"], "class_family_id": it["fid"],
                    "class_option": cls[it["fid"]]["option"], "options": opts, "prefix_shortcut": shortcut,
                    "signature_handle": it["handle"], "heldout_in_profiles": it["held"],
                    "cluster_id": f"I02:{it['gid']}", "displayed_directions": dirs,
                    "signature_corrupted": view == "corrupted",
                    "signature_own_class_member_share": round(member_share, 4)}
            if view == "conflicting_metadata":
                meta.update({"signature_condition_id": partner["cid"], "signature_hgnc_id": partner["gid"],
                             "signature_class_option": cls[partner["fid"]]["option"],
                             "signature_handle": partner["handle"],
                             "heldout_in_profiles": sorted(set(it["held"]) | set(partner["held"]))})
            recs.append({"episode": ep, "meta": meta})
    if not recs:
        raise SystemExit("I02: no episodes")
    for r in recs:  # no displayed signature may name the hidden target in an identity-hidden view
        ep, m = r["episode"], r["meta"]
        if m["view"] in ("evidence_only", "background_removed", "members_masked", "corrupted"):
            s = sym(m["hgnc_id"]) or ""
            blob = json.dumps(ep)
            if m["hgnc_id"] in blob or (s and re.search(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", blob)):
                print(f"[I02] HARD STOP: hidden target {m['hgnc_id']} visible in {m['episode_id']}", file=sys.stderr)
                raise SystemExit(3)
    d_ = root / "derived" / "tasks" / v / FAMILY
    n, sha_pub = write_jsonl(d_ / "public" / "episodes.jsonl", (r["episode"] for r in recs))
    _, sha_meta = write_jsonl(d_ / "index" / "meta.jsonl", (r["meta"] for r in recs))
    rep = {"family": FAMILY, "split_version": v, "design_version": cfg["design_version"],
           "config_sha256": cfg["_sha256"], "n_episodes": n, "public_sha256": sha_pub, "meta_sha256": sha_meta,
           "n_conditions": len(items), "n_genes": len({i["gid"] for i in items}),
           "by_partition_view": {f"{p}|{w}": k for (p, w), k in sorted(Counter(
               (r["meta"]["partition"], r["meta"]["view"]) for r in recs).items())},
           "by_class": dict(Counter(r["meta"]["class_option"] for r in recs if r["meta"]["view"] == "full")),
           "prefix_shortcut_share": float(np.mean([r["meta"]["prefix_shortcut"] for r in recs
                                                   if r["meta"]["view"] == "full"])),
           "n_heldout_elsewhere": sum(1 for i in items if i["held"]),
           "private_read_guard": [str(p) for p in private_roots(root)]}
    (d_ / "public_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def step_gold(root: Path) -> dict:
    import pandas as pd

    from ..schemas.base import SCHEMA_VERSION
    from ..schemas.gold import Gold
    from ..splits.build import load_profiles
    from .build import _exposure_of
    from .common import write_jsonl

    cfg = load_cfg()
    v = load_profiles()["split_version"]
    des = _design(root, v)
    exp = pd.read_parquet(root / "derived" / "exposure" / "conditions.parquet").set_index("condition_id")
    d_ = root / "derived" / "tasks" / v / FAMILY
    eps_ = [json.loads(x) for x in (d_ / "public" / "episodes.jsonl").read_text().splitlines()]
    metas = {m["episode_id"]: m for m in map(json.loads, (d_ / "index" / "meta.jsonl").read_text().splitlines())}
    golds = []
    for ep in eps_:
        m = metas[ep["episode_id"]]
        cids = [m["condition_id"]] + ([m["signature_condition_id"]] if "signature_condition_id" in m else [])
        expo = [_exposure_of(exp, c) for c in cids]
        strata = {"view": m["view"], "partition": m["partition"], "source_id": m["source_id"],
                  "context_key": m["context_key"], "class": m["class_option"],
                  "prefix_shortcut": str(m["prefix_shortcut"]).lower(), "exposure": "|".join(sorted(set(expo))),
                  "heldout_in_profiles": "|".join(m["heldout_in_profiles"]) or "none",
                  "own_class_member_share_top40": ("high" if m["signature_own_class_member_share"] >= 0.25
                                                   else "low"),
                  "prior_complex_pilot_exposure": "true" if any("corum" in str(exp.loc[c].entries) for c in cids)
                  else "false"}
        control = m["view"] in ("corrupted", "conflicting_metadata")
        if m["view"] == "conflicting_metadata":
            strata.update({"name_class": m["class_option"], "signature_class": m["signature_class_option"]})
        q1 = {"query_id": "q01", "eligible": not control,
              "ineligibility_reason": None if not control else f"{m['view']}_control (no guaranteed class; DR-021)",
              "label_state": None, "categorical_label": None if control else m["class_option"],
              "point_estimate": None, "interval": None,
              "eligible_metrics": [] if control else ["accuracy", "macro_f1", "brier", "log_loss"],
              "accepted_alternatives": [], "cluster_id": m["cluster_id"], "experimental_units": cids,
              "strata": {**strata, "role": "class"}}
        q2 = {"query_id": "q02", "eligible": False, "ineligibility_reason": FREE_REASON, "label_state": None,
              "categorical_label": None, "point_estimate": None, "interval": None, "eligible_metrics": [],
              "accepted_alternatives": [], "cluster_id": m["cluster_id"], "experimental_units": cids,
              "strata": {**strata, "role": "hypothesis"}}
        gold = {"schema_version": SCHEMA_VERSION, "episode_id": ep["episode_id"], "truth_type": "curated_annotation",
                "inference_scope": "conditional_screen", "label_policy_id": f"hgnc_gene_group:{cfg['design_version']}",
                "label_policy_sha256": hashlib.sha256(json.dumps(des, sort_keys=True).encode()).hexdigest(),
                "scorer": {"family": FAMILY, "version": SCORER_VERSION,
                           "config": {"class_order": m["options"], "design_version": cfg["design_version"],
                                      "displayed_directions": m["displayed_directions"],
                                      "feature_direction_grounding": "host analysis: a claim citing a displayed gene "
                                      "with a signed relation must match its displayed direction (knockdown flips)"}},
                "queries": [q1, q2], "mechanism_reference": None,
                "provenance": {"source_ids": [m["source_id"]], "lineage_component_ids": [m["node"]],
                               "split_profile": m["profile"], "partition": m["partition"],
                               "parent_episode_id": ep["parent_episode_id"]}}
        Gold.model_validate(gold)
        golds.append(gold)
    n, sha = write_jsonl(d_ / "private" / "gold.jsonl", golds)
    elig = [q for g in golds for q in g["queries"] if q["eligible"]]
    dist = Counter(q["categorical_label"] for q in elig)
    rep = {"family": FAMILY, "n_gold": n, "gold_sha256": sha, "n_eligible_queries": len(elig),
           "class_distribution_eligible": dict(dist),
           "max_class_share": max(dist.values()) / len(elig) if elig else None}
    (d_ / "private_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def main(argv: list[str] | None = None) -> int:
    from ..determinism import NondeterministicNumerics, require
    from ..paths import resolve_root

    ap = argparse.ArgumentParser(prog="perturb_eval.tasks.signatures")
    ap.add_argument("step", choices=["classes", "signatures", "public", "gold"])
    ap.add_argument("--root")
    a = ap.parse_args(argv)
    try:
        require()
    except NondeterministicNumerics as e:
        print(f"[determinism] refused: {e}", file=sys.stderr)
        return 2
    root = resolve_root(a.root)
    fn = {"classes": step_classes, "signatures": step_signatures, "public": step_public, "gold": step_gold}[a.step]
    print(json.dumps(fn(root), indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
