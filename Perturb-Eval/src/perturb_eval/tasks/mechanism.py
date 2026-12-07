"""M01 (supported mechanistic commitments) and M02 (discriminating intervention + follow-up prediction) on the measured
Adamson 2016 UPR epistasis design (D05; DR-007, DR-013; spec §7 M01/M02, §7.2). Design: ``configs/mechanism.yaml``.

Arms: CRISPRi of the 7 non-empty subsets of the UPR sensors {ATF6, ERN1, EIF2AK3} plus a non-targeting control pool,
under thapsigargin (dev) and tunicamycin (test). No factorial cell is synthesized (T-D08); every arm used is measured.

Readouts: three frozen Reactome branch-target programs (ATF6 chaperone genes; XBP1(S) chaperone genes; ATF4 ER-stress
genes). Activity and its control-only margin eps_prog reuse the P05 machinery (``data.programs``) with this readout
set. The public definition (members, standardizer, eps_prog) is control-only, and the private labels must reproduce
its eps_prog exactly (hard stop otherwise, as for P05).

Split profiles. Within a profile every arm has ONE role:
* MECH-S: the singles are TRAIN (public support); the pairs and the triple are hidden targets.
* MECH-P: the pairs are TRAIN; the singles and the triple are hidden.

An arm public in one profile may be hidden in the other, exactly as across the G-profiles; no arm is ever both
public support and a hidden target within one profile (``audit_profiles``).

M01 (per profile x stressor):
* Supported arms: the profile's train tier.
* Outcome queries: the triple on the 3 readouts.
* Diagnostic queries: the hidden tier on the 3 readouts; the query id doubles as the arm id.
* One free_explanation query: at most five typed claims, which may commit to a diagnostic prediction.

Claims are scored by the deterministic prechecks and the LLM judges (DR-001); outcome and diagnostic queries by the
verifier.

M02 (per profile x stressor x readout R x hypothesis pair (a,b) x panel). The candidate mechanisms are
H_X = "induction of R requires branch X". The episode has:
* q01 (class_choice): pick a candidate arm that discriminates H_a from H_b (its target set contains exactly one of
  a, b), or ``not_identifiable_from_candidates``.
* q02...: the measured label of R under every candidate arm.

Candidates are the profile's hidden arms only, and the episodes are closed (no support). Joint correctness =
discriminating choice AND correct follow-up for the chosen arm (host analysis).

Steps (``python -m perturb_eval.tasks.mechanism <step>``, all under the DR-017 numerics guard):
* ``public-assets`` (guarded): control-only readout program definitions per stressor context.
* ``labels`` (private): readout program labels for every arm, by bootstrap max-t over the 3 readouts.
* ``support`` (private): the TRAIN arms' Δ go to ``public_assets/<v>/mechanism_support`` (audited per profile).
* ``public`` (guarded): M01 and M02 episodes.
* ``gold`` (private): gold joined from the labels, plus curated references if frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any
from ..scoring.episode_scorer import SCORER_VERSION

PKG_ROOT = Path(__file__).resolve().parents[3]
FREE_REASON = "judge_scored_outside_verifier (DR-001)"
TIER = {"singles": 1, "pairs": 2}
DIR3 = ["up", "down", "equivalent_mean"]
M01_QUESTION = (
    "K562 cells were treated with {stressor}. CRISPRi knocked down combinations of the three UPR sensors ATF6, ERN1 "
    "(IRE1alpha) and EIF2AK3 (PERK). Measured responses to {supplied} are supplied as support observations (change "
    "in mean log1p(counts per 10,000) versus non-targeting control cells under the same stressor). A readout "
    "program's activity is the mean of control-standardized expression over its measured members (evidence items "
    "prog01-prog03). (1) Queries {out_range}: for the knockdown of all three sensors (intervention i1), predict each "
    "program's change versus matched control: up, down (beyond plus or minus the stated margin) or equivalent_mean. "
    "(2) Queries {diag_range}: predict the same for the held-out knockdowns {diagnostic}; these query ids are also "
    "the diagnostic arm ids. (3) Query {free_q} (free_explanation): state at most five typed causal claims linking "
    "the sensors to the readout programs under this stressor. Cite evidence ids, keep transcript abundance, protein "
    "activity and pathway membership distinct, mark assumptions, and optionally attach one diagnostic_prediction "
    "(arm id = a diagnostic query id) to a claim.")
M02_QUESTION = (
    "K562 cells were treated with {stressor}; matched non-targeting control cells are the baseline. Readout: program "
    "{readout} (evidence prog01); its activity is the mean of control-standardized expression over its measured "
    "members. Two candidate mechanisms: H1 = induction of the readout under this stressor requires {a}; H2 = it "
    "requires {b}. Under either hypothesis, a CRISPRi knockdown that includes the required sensor lowers the readout "
    "(down versus non-targeting control), and a knockdown that spares it leaves the readout within the margin "
    "(equivalent_mean). Query q01: choose a candidate arm whose measurement would discriminate H1 from H2 (the two "
    "hypotheses predict different labels for it), or not_identifiable_from_candidates if no candidate does. Queries "
    "q02 onward: predict the measured change of the readout under every candidate arm (up, down, equivalent_mean).")


# ------------------------------------------------------------------------------------------------ config + design


def load_cfg() -> dict:
    import yaml

    p = PKG_ROOT / "configs" / "mechanism.yaml"
    cfg = yaml.safe_load(p.read_text())
    cfg["_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return cfg


def readout_programs(cfg: dict, root: Path, resolve) -> dict[str, dict[str, Any]]:
    a = cfg["adamson"]
    gmt = root / a["readout_gmt"]["path"]
    got = hashlib.sha256(gmt.read_bytes()).hexdigest()
    if got != a["readout_gmt"]["sha256"]:
        print(f"[mechanism] HARD STOP: readout GMT sha256 {got} != pinned {a['readout_gmt']['sha256']}",
              file=sys.stderr)
        raise SystemExit(3)
    z = zipfile.ZipFile(gmt)
    want, out = set(a["readout_programs"]), {}
    for line in z.read(z.namelist()[0]).decode().splitlines():
        parts = line.split("\t")
        if len(parts) > 2 and parts[1] in want:
            ids = {resolve(g) for g in parts[2:]}
            out[f"REACTOME:{parts[1]}"] = {"source": "reactome", "title": parts[0],
                                           "members": sorted(i for i in ids if i), "n_symbols": len(parts) - 2,
                                           "n_unresolved": sum(1 for g in parts[2:] if not resolve(g))}
    if len(out) != len(want):
        raise ValueError(f"readout programs missing from the GMT: {sorted(want - {k[9:] for k in out})}")
    return out


def stressor(context_key: str) -> str:
    return dict(kv.split("=", 1) for kv in context_key.split("|"))["treatment"]


def targets_of(row, cfg: dict) -> frozenset[str]:
    name_of = {v: k for k, v in cfg["adamson"]["branches"].items()}
    return frozenset(name_of[h] for h in str(row.hgnc_id).split("+"))


def arm_name(row, cfg: dict) -> str:
    return "+".join(sorted(targets_of(row, cfg)))


def arms_by_context(cons, cfg: dict) -> dict[str, dict[frozenset, Any]]:
    """{context_key: {frozenset(branch names): parent row}} for the configured stressors (measured arms only)."""
    from ..data.labels import parents_of

    a = cfg["adamson"]
    par = parents_of(cons, a["source_id"], a["store"])
    out: dict[str, dict[frozenset, Any]] = {}
    for r in par.itertuples(index=False):
        if stressor(r.context_key) not in a["stressors"]:
            continue
        key = targets_of(r, cfg)
        if key in out.setdefault(r.context_key, {}):
            raise ValueError(f"two primary arms for {sorted(key)} in {r.context_key}")
        out[r.context_key][key] = r
    if len(out) != len(a["stressors"]):
        raise SystemExit(f"stressor contexts found {sorted(out)}, expected {sorted(a['stressors'])}")
    for ctx, arms in out.items():
        if len(arms) != 7:
            raise SystemExit(f"{ctx}: {len(arms)} measured sensor arms, expected 7 (T-D08)")
    return out


def _tier(arms: dict[frozenset, Any], k: int) -> list[Any]:
    return [arms[s] for s in sorted((s for s in arms if len(s) == k), key=lambda s: sorted(s))]


def profile_roles(cfg: dict, arms: dict[str, dict[frozenset, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """profile -> context -> {supplied (train tier), hidden_tier, triple, hidden (= hidden_tier + triple)}."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for prof, p in sorted(cfg["adamson"]["profiles"].items()):
        k = TIER[p["supplied"]]
        for ctx in sorted(arms):
            hid_tier, triple = _tier(arms[ctx], 3 - k), _tier(arms[ctx], 3)[0]
            out.setdefault(prof, {})[ctx] = {"supplied": _tier(arms[ctx], k), "hidden_tier": hid_tier,
                                             "triple": triple, "hidden": hid_tier + [triple]}
    return out


def profile_assignment(cfg: dict, roles: dict) -> dict[str, dict[str, str]]:
    """profile -> {node: train | dev | test}: supplied arms are TRAIN, hidden arms take the stressor's partition."""
    out: dict[str, dict[str, str]] = {}
    for prof, by_ctx in roles.items():
        a: dict[str, str] = {}
        for ctx, r in by_ctx.items():
            part = cfg["adamson"]["stressors"][stressor(ctx)]
            for row in r["supplied"]:
                a[row.node] = "train"
            for row in r["hidden"]:
                a[row.node] = part
        out[prof] = a
    return out


def audit_profiles(roles: dict) -> list[str]:
    """Within each profile: supplied ∩ hidden = ∅ and the two cover all 7 arms of each context."""
    bad = []
    for prof, by_ctx in roles.items():
        for ctx, r in by_ctx.items():
            sup = {x.condition_id for x in r["supplied"]}
            hid = {x.condition_id for x in r["hidden"]}
            if sup & hid:
                bad.append(f"{prof}|{ctx}: supplied and hidden overlap {sorted(sup & hid)}")
            if len(sup | hid) != 7:
                bad.append(f"{prof}|{ctx}: roles cover {len(sup | hid)} of 7 arms")
    return bad


def m01_designs(cfg: dict, roles: dict) -> list[dict[str, Any]]:
    out = []
    for prof, by_ctx in sorted(roles.items()):
        for ctx, r in sorted(by_ctx.items()):
            out.append({"design_id": f"M01|{prof}|{ctx}", "profile": prof, "context_key": ctx,
                        "partition": cfg["adamson"]["stressors"][stressor(ctx)], "query": r["triple"],
                        "supplied": r["supplied"], "diagnostic": r["hidden_tier"]})
    return out


def m02_designs(cfg: dict, roles: dict, readouts: list[str]) -> list[dict[str, Any]]:
    branches = sorted(cfg["adamson"]["branches"])
    panel_rule = cfg["adamson"]["m02"]["panels"]
    out = []
    for prof, by_ctx in sorted(roles.items()):
        for ctx, r in sorted(by_ctx.items()):
            hidden = r["hidden"]
            for R in readouts:
                for a, b in itertools.combinations(branches, 2):
                    disc = [x for x in hidden if len(targets_of(x, cfg) & {a, b}) == 1]
                    nondisc = [x for x in hidden if len(targets_of(x, cfg) & {a, b}) != 1]
                    if len(disc) != 2 or len(nondisc) != 2:
                        raise ValueError(f"{prof}|{ctx}|{a},{b}: {len(disc)} discriminating / {len(nondisc)} not")
                    sets = {"all_hidden": hidden, "non_discriminating_hidden": nondisc}
                    for panel, rule in sorted(panel_rule.items()):
                        cands = sets[rule]
                        out.append({"design_id": f"M02|{prof}|{ctx}|{R}|{a}|{b}|{panel}", "profile": prof,
                                    "context_key": ctx, "readout": R, "a": a, "b": b, "panel": panel,
                                    "candidates": cands,
                                    "discriminating": [x.condition_id for x in cands if x in disc],
                                    "partition": cfg["adamson"]["stressors"][stressor(ctx)]})
    return out


# ------------------------------------------------------------------------------------------------ helpers


def _ctx(root: Path):
    import pandas as pd

    from ..data.build import file_specs, store_path
    from ..data.hgnc import HGNC
    from ..splits.build import load_profiles

    cfg = load_cfg()
    a = cfg["adamson"]
    spec = next(s for s in file_specs([a["source_id"]]) if store_path(root, s[0], s[1]).name == a["store"])
    sp = store_path(root, a["source_id"], spec[1])
    tables = root / "canonical" / a["source_id"] / "_tables"
    cons = pd.read_parquet(tables / f"{a['store']}.constructs.parquet")
    feats = pd.read_parquet(tables / f"{a['store']}.features.parquet")
    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    return cfg, spec, sp, cons, feats, hgnc, load_profiles()["split_version"]


def _intervention(row, iid: str) -> dict[str, Any]:
    return {"intervention_id": iid, "kind": "crispri", "targets": sorted(str(row.hgnc_id).split("+"))}


def _baseline(asset: dict) -> dict:
    return {"handle": asset["handle"], "kind": "profile",
            "representation": "matched_control_pseudobulk_mean_log1p_tp10k", "effect_scale": "mean_log1p_tp10k",
            "gene_universe_sha256": asset["gene_universe_sha256"], "sha256": asset["sha256"],
            "n_cells": asset["n_cells"], "missingness": "genes outside the mapped HGNC universe are absent, not zero"}


def _program_input(pa: dict) -> dict:
    return {"handle": pa["handle"], "kind": "program_definition",
            "representation": "program_members_and_control_standardizer", "effect_scale": "program_activation",
            "gene_universe_sha256": pa["gene_universe_sha256"], "sha256": pa["sha256"],
            "n_cells": pa["n_control_cells"],
            "missingness": "members outside the mapped universe are excluded from the program"}


def _dir3(qid: str, cond: str, prog: str, eps: float) -> dict:
    return {"query_id": qid, "condition_id": cond, "readout": {"kind": "program", "id": prog},
            "prediction_kind": "direction3", "classes": list(DIR3), "effect_scale": "program_activation",
            "reference_frame": "matched_control", "equivalence_margin": round(eps, 6)}


def _support_obs(rec: dict, row, oid: str) -> dict:
    return {"observation_id": oid, "interventions": [_intervention(row, f"{oid}i")], "handle": rec["handle"],
            "effect_scale": "mean_log1p_tp10k_delta", "reference_frame": "matched_control", "sha256": rec["sha256"],
            "n_cells": rec["n_cells"]}


def _read_index(p: Path) -> dict[str, dict]:
    return json.loads(p.read_text()) if p.exists() else {}


# ------------------------------------------------------------------------------------------------ steps


def step_public_assets(root: Path) -> dict:
    from ..access import forbid_private_reads
    from .build import private_roots

    forbid_private_reads(private_roots(root))
    from ..data.csr_store import CSRStore
    from ..data.effects import LabelPolicy
    from ..data.programs import build_program_asset
    from .assets import write_index

    cfg, spec, sp, cons, feats, hgnc, v = _ctx(root)
    progs = readout_programs(cfg, root, lambda s: hgnc.resolve(s).hgnc_id)
    out = root / "derived" / "public_assets" / v / "mechanism_programs"
    st, recs = CSRStore(sp), []
    for ctx in sorted(arms_by_context(cons, cfg)):
        rec = build_program_asset(cfg["adamson"]["source_id"], sp.name, ctx, st, cons, feats, spec[3], progs,
                                  LabelPolicy(), out, min_members=int(cfg["adamson"]["min_members_in_universe"]),
                                  handle_kind="mechprog")
        if sorted(rec["programs"]) != sorted(progs):
            raise SystemExit(f"{ctx}: readout programs dropped {rec['dropped_programs']}")
        recs.append(rec)
    write_index(out, recs)
    return {"n_assets": len(recs), "eps_prog": {r["context_key"]: r["eps"]["eps_prog"] for r in recs},
            "members": {r["context_key"]: {n: x["n_members"] for n, x in r["programs"].items()} for r in recs}}


def step_labels(root: Path) -> dict:
    from ..data.csr_store import CSRStore
    from ..data.effects import LabelPolicy
    from ..data.programs import build_context_program_labels

    cfg, spec, sp, cons, feats, hgnc, v = _ctx(root)
    progs = readout_programs(cfg, root, lambda s: hgnc.resolve(s).hgnc_id)
    pub = {a["context_key"]: a for a in _read_index(
        root / "derived" / "public_assets" / v / "mechanism_programs" / "index.json").values()}
    out = {}
    for ctx in sorted(arms_by_context(cons, cfg)):
        tag = hashlib.sha256(ctx.encode()).hexdigest()[:8]
        dest = root / "derived" / "labels" / v / cfg["adamson"]["source_id"] / f"{sp.name}.{tag}.mechanism.parquet"
        tmp = dest.with_name(f"{sp.name}.{tag}.mechanism.unverified.parquet")
        rep = build_context_program_labels(cfg["adamson"]["source_id"], sp.name, ctx, CSRStore(sp), cons, feats,
                                           spec[3], progs, LabelPolicy(), tmp,
                                           min_members=int(cfg["adamson"]["min_members_in_universe"]))
        p = pub.get(ctx)
        if p is None or p["eps"]["eps_prog"] != rep["eps"]["eps_prog"] or sorted(p["programs"]) != sorted(rep["programs"]):
            tmp.unlink(missing_ok=True)
            tmp.with_suffix(".json").unlink(missing_ok=True)
            print(f"[mechanism] HARD STOP {ctx}: public eps_prog {p and p['eps']['eps_prog']!r} vs labels "
                  f"{rep['eps']['eps_prog']!r}", file=sys.stderr)
            raise SystemExit(3)  # the labels and the public readout definition disagree
        tmp.replace(dest)
        tmp.with_suffix(".json").replace(dest.with_suffix(".json"))
        out[ctx] = {"path": dest.name, "eps_prog": rep["eps"]["eps_prog"], "n_parents": rep["n_parents"],
                    "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                    "class_distribution_x100": rep.get("class_distribution_x100")}
    return out


def step_support(root: Path) -> dict:
    from ..baselines.support import SupportPolicy
    from ..data.outcomes import Outcomes, outcome_index
    from .support import export_support, write_support_index

    cfg, spec, sp, cons, feats, hgnc, v = _ctx(root)
    roles = profile_roles(cfg, arms_by_context(cons, cfg))
    bad = audit_profiles(roles)
    if bad:
        print(f"[mechanism] HARD STOP: profile roles overlap {bad}", file=sys.stderr)
        raise SystemExit(3)
    assign = profile_assignment(cfg, roles)
    out = root / "derived" / "public_assets" / v / "mechanism_support"
    idx = outcome_index(root, cfg["adamson"]["source_id"])
    recs = []
    for prof, by_ctx in sorted(roles.items()):
        pol = SupportPolicy(prof, assign[prof])
        for ctx, r in sorted(by_ctx.items()):
            recs += export_support(Outcomes(idx[ctx]), [(x.condition_id, x.node) for x in r["supplied"]], pol, out)
    write_support_index(out, recs)
    # re-audit what is on disk: every handle's node is TRAIN in its profile, never a hidden arm of that profile
    index = _read_index(out / "index.json")
    leaks = sorted(h for h, x in index.items() if assign.get(x["profile"], {}).get(x["node"]) != "train")
    if leaks:
        print(f"[mechanism] HARD STOP: support handles of non-train arms {leaks[:5]}", file=sys.stderr)
        raise SystemExit(3)
    prof_path = root / "derived" / "tasks" / v / "mechanism_profiles.json"
    prof_path.parent.mkdir(parents=True, exist_ok=True)
    prof_path.write_text(json.dumps({"design_version": cfg["design_version"], "assignment": assign},
                                    indent=1, sort_keys=True))
    return {"n_handles": len(index), "by_profile": dict(Counter(x["profile"] for x in index.values()))}


def step_public(root: Path, family: str) -> dict:
    from ..access import forbid_private_reads
    from .build import private_roots

    forbid_private_reads(private_roots(root))
    from ..schemas.base import SCHEMA_VERSION
    from ..schemas.episode import Episode
    from .common import PROMPT_VERSION, gene_annotation_evidence, opaque, output_contract, parent_id, write_jsonl
    from .measured import program_evidence, public_context

    cfg, spec, sp, cons, feats, hgnc, v = _ctx(root)
    sym = lambda h: hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None  # noqa: E731
    roles = profile_roles(cfg, arms_by_context(cons, cfg))
    if audit_profiles(roles):
        raise SystemExit(3)
    pa_dir = root / "derived" / "public_assets" / v
    progs = {a["context_key"]: a for a in _read_index(pa_dir / "mechanism_programs" / "index.json").values()}
    assets = {(a["source_id"], a["store"], a["context_key"]): a
              for a in _read_index(pa_dir / "controls" / "index.json").values() if not a.get("control_group")}
    sid, genes = cfg["adamson"]["source_id"], list(cfg["adamson"]["branches"].values())
    recs = []
    if family == "M01":
        sup = {(x["profile"], x["condition_id"]): x
               for x in _read_index(pa_dir / "mechanism_support" / "index.json").values()}
        for d in m01_designs(cfg, roles):
            ctx, pg = d["context_key"], progs[d["context_key"]]
            names, eps = sorted(pg["programs"]), float(pg["eps"]["eps_prog"])
            inters = [_intervention(d["query"], "i1")] + [_intervention(r, f"i{k + 2}")
                                                           for k, r in enumerate(d["diagnostic"])]
            queries = [_dir3(f"q{k + 1:02d}", "i1", n, eps) for k, n in enumerate(names)]
            qmeta = {q["query_id"]: {"condition_id": d["query"].condition_id, "program": q["readout"]["id"],
                                     "role": "outcome", "arm": arm_name(d["query"], cfg)} for q in queries}
            for k, r in enumerate(d["diagnostic"]):
                for n in names:
                    q = _dir3(f"q{len(queries) + 1:02d}", f"i{k + 2}", n, eps)
                    queries.append(q)
                    qmeta[q["query_id"]] = {"condition_id": r.condition_id, "program": n, "role": "diagnostic",
                                            "arm": arm_name(r, cfg)}
            fq = f"q{len(queries) + 1:02d}"
            queries.append({"query_id": fq, "condition_id": "i1", "readout": {"kind": "text", "id": "claims"},
                            "prediction_kind": "free_explanation", "effect_scale": "categorical",
                            "reference_frame": "not_applicable"})
            qmeta[fq] = {"condition_id": d["query"].condition_id, "program": None, "role": "free",
                         "arm": arm_name(d["query"], cfg)}
            support = [_support_obs(sup[(d["profile"], r.condition_id)], r, f"s{k + 1}")
                       for k, r in enumerate(d["supplied"])]
            ev = [gene_annotation_evidence(genes, sym)]
            ev += program_evidence(names, pg["members"], sym, {n: pg["programs"][n].get("title") for n in names})
            diag_q = [q for q, m in qmeta.items() if m["role"] == "diagnostic"]
            eid = opaque("M01", d["design_id"])
            ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid,
                  "parent_episode_id": parent_id(d["design_id"], "baseline_profile|mechanism"),
                  "task_family": "M01", "track": "mechanism", "information_regime": "support",
                  "context": public_context(ctx, "crispri"), "interventions": inters,
                  "baseline_inputs": [_baseline(assets[(sid, sp.name, ctx)]), _program_input(pg)], "evidence": ev,
                  "support_observations": support, "queries": queries,
                  "output_contract": output_contract(max_claims=int(cfg["adamson"]["m01"]["max_claims"]),
                                                     claims_required=True, rationale_max_words=600),
                  "prompt_version": PROMPT_VERSION,
                  "question": M01_QUESTION.format(
                      stressor=stressor(ctx).replace("_", " "),
                      supplied="; ".join(f"CRISPRi of {arm_name(r, cfg)} (s{k + 1})"
                                         for k, r in enumerate(d["supplied"])),
                      out_range=f"q01-q{len(names):02d}", diag_range=f"{diag_q[0]}-{diag_q[-1]}",
                      diagnostic="; ".join(f"CRISPRi of {arm_name(r, cfg)} (i{k + 2})"
                                           for k, r in enumerate(d["diagnostic"])), free_q=fq)}
            Episode.model_validate(ep)
            recs.append({"episode": ep, "meta": {
                "episode_id": eid, "family": "M01", "design_id": d["design_id"], "profile": d["profile"],
                "partition": d["partition"], "context_key": ctx, "source_id": sid, "store": sp.name,
                "queries": qmeta, "supplied": [r.condition_id for r in d["supplied"]],
                "conditions": sorted({m["condition_id"] for m in qmeta.values()}),
                "nodes": sorted({r.node for r in [d["query"], *d["diagnostic"], *d["supplied"]]}),
                "program_asset": pg["handle"], "eps_prog": float(pg["eps"]["eps_prog"])}})
    elif family == "M02":
        ni = cfg["adamson"]["m02"]["not_identifiable_option"]
        readouts = sorted(next(iter(progs.values()))["programs"])
        for d in m02_designs(cfg, roles, readouts):
            ctx, pg, R = d["context_key"], progs[d["context_key"]], d["readout"]
            eps = float(pg["eps"]["eps_prog"])
            cands = sorted(d["candidates"], key=lambda r: hashlib.sha256(
                f"{d['design_id']}|{r.condition_id}".encode()).hexdigest())  # outcome-blind option order
            opts = [f"arm{k + 1}" for k in range(len(cands))]
            inters = [_intervention(r, f"i{k + 1}") for k, r in enumerate(cands)]
            q1 = {"query_id": "q01", "condition_id": "i1", "readout": {"kind": "program", "id": R},
                  "prediction_kind": "class_choice", "candidates": opts + [ni], "effect_scale": "categorical",
                  "reference_frame": "not_applicable",
                  "question": "; ".join(f"{o} = CRISPRi of {arm_name(r, cfg)} (intervention i{k + 1})"
                                        for k, (o, r) in enumerate(zip(opts, cands)))}
            queries = [q1] + [_dir3(f"q{k + 2:02d}", f"i{k + 1}", R, eps) for k in range(len(cands))]
            ev = [gene_annotation_evidence(genes, sym)]
            ev += program_evidence([R], pg["members"], sym, {R: pg["programs"][R].get("title")})
            eid = opaque("M02", d["design_id"])
            title = pg["programs"][R].get("title") or R
            ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid,
                  "parent_episode_id": parent_id(d["design_id"], "baseline_profile|mechanism"),
                  "task_family": "M02", "track": "mechanism", "information_regime": "closed",
                  "context": public_context(ctx, "crispri"), "interventions": inters,
                  "baseline_inputs": [_baseline(assets[(sid, sp.name, ctx)]), _program_input(pg)], "evidence": ev,
                  "support_observations": [], "queries": queries, "output_contract": output_contract(),
                  "prompt_version": PROMPT_VERSION,
                  "question": M02_QUESTION.format(stressor=stressor(ctx).replace("_", " "),
                                                  readout=f"{R} ({title})", a=d["a"], b=d["b"])}
            Episode.model_validate(ep)
            accepted = [o for o, r in zip(opts, cands) if r.condition_id in d["discriminating"]]
            recs.append({"episode": ep, "meta": {
                "episode_id": eid, "family": "M02", "design_id": d["design_id"], "profile": d["profile"],
                "panel": d["panel"], "partition": d["partition"], "context_key": ctx, "source_id": sid,
                "store": sp.name, "readout": R, "hypotheses": [d["a"], d["b"]], "accepted_options": accepted or [ni],
                "options": {o: {"arm": arm_name(r, cfg), "condition_id": r.condition_id, "query_id": f"q{k + 2:02d}",
                                "discriminating": r.condition_id in d["discriminating"]}
                            for k, (o, r) in enumerate(zip(opts, cands))},
                "conditions": sorted(r.condition_id for r in cands), "nodes": sorted({r.node for r in cands}),
                "program_asset": pg["handle"], "eps_prog": eps}})
    else:
        raise SystemExit(f"unknown mechanism family {family}")
    hidden_by_prof = {p: {x.condition_id for r in by.values() for x in r["hidden"]} for p, by in roles.items()}
    for r in recs:  # every queried condition is a hidden arm of the episode's own profile
        stray = set(r["meta"]["conditions"]) - hidden_by_prof[r["meta"]["profile"]]
        if stray:
            print(f"[mechanism] HARD STOP: {r['meta']['design_id']} queries non-hidden arms {sorted(stray)}",
                  file=sys.stderr)
            raise SystemExit(3)
    d_ = root / "derived" / "tasks" / v / family
    n, sha_pub = write_jsonl(d_ / "public" / "episodes.jsonl", (r["episode"] for r in recs))
    _, sha_meta = write_jsonl(d_ / "index" / "meta.jsonl", (r["meta"] for r in recs))
    rep = {"family": family, "split_version": v, "n_episodes": n, "design_version": cfg["design_version"],
           "mechanism_config_sha256": cfg["_sha256"], "public_sha256": sha_pub, "meta_sha256": sha_meta,
           "by_partition": dict(Counter(r["meta"]["partition"] for r in recs)),
           "by_profile": dict(Counter(r["meta"]["profile"] for r in recs)),
           "n_queries": sum(len(r["episode"]["queries"]) for r in recs),
           "private_read_guard": [str(p) for p in private_roots(root)]}
    (d_ / "public_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def curated_references(parent_ids: set[str]) -> dict[str, Any]:
    """parent_episode_id -> frozen curated MechanismReference (configs/mechanism_refs/ref-*.json), if any.

    Every reference file must be listed in the directory's _frozen.json with its MechanismReference.sha256(); an
    unlisted file or a changed hash is a lock mismatch (hard stop, exit 3): references are frozen before answers."""
    from ..review.reference import MechanismReference

    d = PKG_ROOT / "configs" / "mechanism_refs"
    files = sorted(d.glob("ref-*.json"))
    frozen = json.loads((d / "_frozen.json").read_text())["sha256"] if (d / "_frozen.json").exists() else {}
    out: dict[str, Any] = {}
    for p in files:
        r = MechanismReference.model_validate_json(p.read_text())
        if frozen.get(p.name) != r.sha256():
            print(f"[mechanism] HARD STOP: reference {p.name} is not frozen or differs from _frozen.json "
                  f"({frozen.get(p.name)} != {r.sha256()})", file=sys.stderr)
            raise SystemExit(3)
        for pid in r.parent_episode_ids:
            if pid in parent_ids:
                if pid in out:
                    raise ValueError(f"two references for parent {pid}")
                out[pid] = r
    return out


def _gold_reference(r, arms_gold: list[dict]) -> dict:
    tier = {1: "direct_experimental", 2: "indirect_experimental", 3: "curated_database", 4: "review"}
    status = {"draft": "draft_unreviewed", "llm_reviewed": "llm_reviewed", "human_reviewed": "human_reviewed",
              "unassessable": "unassessable"}
    known = {a["arm_id"] for a in arms_gold}
    unknown = sorted({a.arm_id for a in r.diagnostic_arms} - known)
    if unknown:
        raise ValueError(f"reference {r.reference_id} names arms that are not diagnostic queries: {unknown}")
    return {"narrowest_supported_claims": [
        {"ref_claim_id": c.ref_claim_id, "subject": c.subject, "relation": c.relation.value, "object": c.object,
         "molecular_layer": c.molecular_layer.value, "context_scope": c.context_scope,
         "evidence_tier": tier[min(x.tier for x in c.citations)],
         "citations": [f"PMID:{x.pmid}" if x.pmid else f"doi:{x.doi}" for x in c.citations],
         "quoted_spans": [x.quote for x in c.citations], "status": status[c.review_status]}
        for c in r.claims if c.role == "supported"],
        "alternatives": [c.ref_claim_id for c in r.claims if c.role == "alternative"],
        "disqualifying_contradictions": [c.statement for c in r.contradictions],
        "context_assumptions": list(r.context_assumptions), "diagnostic_arms": arms_gold,
        "frozen_sha256": r.sha256()}


def step_gold(root: Path, family: str) -> dict:
    import pandas as pd

    from ..data.effects import LabelPolicy
    from ..schemas.base import SCHEMA_VERSION
    from ..schemas.gold import Gold
    from .build import _exposure_of, _worst_exposure
    from .common import write_jsonl

    cfg, spec, sp, cons, feats, hgnc, v = _ctx(root)
    col = cfg["adamson"]["label_column"]
    lab: dict[tuple[str, str], dict] = {}
    for p in sorted((root / "derived" / "labels" / v / cfg["adamson"]["source_id"]).glob(
            f"{sp.name}.*.mechanism.parquet")):
        if ".unverified." in p.name:
            continue
        for row in pd.read_parquet(p).to_dict("records"):
            lab[(row["condition_id"], row["program"])] = row
    exp = pd.read_parquet(root / "derived" / "exposure" / "conditions.parquet").set_index("condition_id")
    d_ = root / "derived" / "tasks" / v / family
    eps_ = [json.loads(x) for x in (d_ / "public" / "episodes.jsonl").read_text().splitlines()]
    metas = {m["episode_id"]: m for m in map(json.loads, (d_ / "index" / "meta.jsonl").read_text().splitlines())}
    refs = curated_references({e["parent_episode_id"] for e in eps_}) if family == "M01" else {}
    pol = LabelPolicy()

    def dir3_gold(qid: str, cid: str, prog: str, cluster: str, strata: dict) -> dict:
        row = lab[(cid, prog)]
        lb = row[col] if row["eligible"] else "ineligible"
        det = lb in DIR3
        return {"query_id": qid, "eligible": det,
                "ineligibility_reason": None if det else ("unresolved_interval" if lb == "unresolved"
                                                          else "zero_information"),
                "label_state": lb if det else ("unresolved" if lb == "unresolved" else None),
                "categorical_label": None, "point_estimate": float(row["delta"]),
                "interval": (float(row["lower"]), float(row["upper"])) if row["eligible"] else None,
                "eligible_metrics": ["direction3"] if det else [], "accepted_alternatives": [],
                "cluster_id": cluster, "experimental_units": [cid],
                # predeclared P05 margin sensitivities (0.5x, 2x eps_prog), carried for the host analysis
                "strata": {**strata, **{f"sens_{k}": (row[k] if row["eligible"] else "ineligible")
                                        for k in ("label_x050", "label_x200")}}}

    golds, n_refs = [], 0
    for ep in eps_:
        m = metas[ep["episode_id"]]
        expo = _worst_exposure([_exposure_of(exp, c) for c in m["conditions"]])
        strata = {"source_id": m["source_id"], "context_key": m["context_key"], "partition": m["partition"],
                  "profile": m["profile"], "exposure": expo}
        qs, arms_gold, ref = [], [], None
        if family == "M01":
            cluster = f"{stressor(m['context_key'])}|{m['profile']}"
            for qid, q in sorted(m["queries"].items()):
                if q["role"] == "free":
                    qs.append({"query_id": qid, "eligible": False, "ineligibility_reason": FREE_REASON,
                               "label_state": None, "categorical_label": None, "point_estimate": None,
                               "interval": None, "eligible_metrics": [], "accepted_alternatives": [],
                               "cluster_id": cluster, "experimental_units": [q["condition_id"]],
                               "strata": {**strata, "role": "free"}})
                    continue
                g = dir3_gold(qid, q["condition_id"], q["program"], cluster,
                              {**strata, "role": q["role"], "arm": q["arm"], "program": q["program"]})
                qs.append(g)
                if q["role"] == "diagnostic":
                    arms_gold.append({"arm_id": qid, "description": f"CRISPRi {q['arm']} on {q['program']}",
                                      "measured_label": g["label_state"], "measured": True})
            r = refs.get(ep["parent_episode_id"])
            if r is not None:
                ref, n_refs = _gold_reference(r, arms_gold), n_refs + 1
            else:
                ref = {"narrowest_supported_claims": [], "alternatives": [], "disqualifying_contradictions": [],
                       "context_assumptions": [], "diagnostic_arms": arms_gold, "frozen_sha256": None}
        else:
            cluster = f"{stressor(m['context_key'])}|{m['readout']}|{m['profile']}"
            acc = m["accepted_options"]
            qs.append({"query_id": "q01", "eligible": True, "ineligibility_reason": None, "label_state": None,
                       "categorical_label": acc[0], "point_estimate": None, "interval": None,
                       "eligible_metrics": ["selection"], "accepted_alternatives": acc[1:], "cluster_id": cluster,
                       "experimental_units": m["conditions"],
                       "strata": {**strata, "role": "selection", "panel": m["panel"],
                                  "hypotheses": "|".join(m["hypotheses"])}})
            for o, x in sorted(m["options"].items(), key=lambda kv: kv[1]["query_id"]):
                qs.append(dir3_gold(x["query_id"], x["condition_id"], m["readout"], cluster,
                                    {**strata, "role": "follow_up", "arm": x["arm"], "option": o,
                                     "discriminating": str(x["discriminating"]).lower(), "panel": m["panel"]}))
        gold = {"schema_version": SCHEMA_VERSION, "episode_id": ep["episode_id"], "truth_type": "measured_outcome",
                "inference_scope": pol.inference_scope, "label_policy_id": pol.name,
                "label_policy_sha256": pol.sha256(),
                "scorer": {"family": family, "version": SCORER_VERSION,
                           "config": {"label_column": col, "design_version": cfg["design_version"]}},
                "queries": qs, "mechanism_reference": ref,
                "provenance": {"source_ids": [m["source_id"]], "lineage_component_ids": m["nodes"],
                               "split_profile": m["profile"], "partition": m["partition"],
                               "parent_episode_id": ep["parent_episode_id"]}}
        golds.append(gold)
    # spec class-sufficiency rule (as ``labels summarize``): each of up/down/equivalent_mean >= 10% of the determinate
    # direction3 labels per family x source; otherwise the endpoint is class_deficient (reported, never a headline)
    det = [q for g in golds for q in g["queries"] if q["eligible"] and q["label_state"]]
    dist = Counter(q["label_state"] for q in det)
    shares = {c: dist.get(c, 0) / max(len(det), 1) for c in DIR3}
    suff = "class_sufficient" if det and min(shares.values()) >= 0.10 else "class_deficient"
    for g in golds:
        for q in g["queries"]:
            if q["strata"].get("role") in ("outcome", "diagnostic", "follow_up"):
                q["strata"]["direction3_class_sufficiency"] = suff
        Gold.model_validate(g)
    n, sha = write_jsonl(d_ / "private" / "gold.jsonl", golds)
    rep = {"family": family, "n_gold": n, "gold_sha256": sha, "n_queries": sum(len(g["queries"]) for g in golds),
           "n_eligible_queries": sum(1 for g in golds for q in g["queries"] if q["eligible"]),
           "direction3_class_distribution": dict(dist), "direction3_class_shares": shares,
           "direction3_class_sufficiency": suff,
           "class_sufficiency_rule": "each of up/down/equivalent_mean >= 10% of determinate labels per family x source",
           "n_curated_references": n_refs}
    (d_ / "private_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def main(argv: list[str] | None = None) -> int:
    from ..determinism import NondeterministicNumerics, require
    from ..paths import resolve_root

    ap = argparse.ArgumentParser(prog="perturb_eval.tasks.mechanism")
    ap.add_argument("step", choices=["public-assets", "labels", "support", "public", "gold"])
    ap.add_argument("--family", choices=["M01", "M02"])
    ap.add_argument("--root")
    a = ap.parse_args(argv)
    try:
        require()
    except NondeterministicNumerics as e:
        print(f"[determinism] refused: {e}", file=sys.stderr)
        return 2
    if a.step in ("public", "gold") and not a.family:
        ap.error("--family is required for public/gold")
    root = resolve_root(a.root)
    fn = {"public-assets": lambda: step_public_assets(root), "labels": lambda: step_labels(root),
          "support": lambda: step_support(root), "public": lambda: step_public(root, a.family),
          "gold": lambda: step_gold(root, a.family)}[a.step]
    print(json.dumps(fn(), indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
