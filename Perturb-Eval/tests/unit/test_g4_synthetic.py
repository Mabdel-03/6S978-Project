"""G4 synthetic families S01–S03 (spec §7 S01–S03, §8, §9.3).

* generation is deterministic (byte-identical) and every record validates against the public/gold schemas;
* every gold answer is re-derived from the PUBLIC rule text alone with independent parsers/evaluators written here
  (recursive linear evaluation, order-free Boolean brute force, brute-force enumeration of the S03 model family), and
  the library oracles agree with each other (S01 symbolic == numeric; Boolean topological == brute force);
* the frozen topology/composition holdout holds on generated episodes, not just on the catalogue;
* S02 minimal pairs differ by exactly one rule and flip (or not) exactly as designed;
* the public episode leaks no gold field, motif, partition, pair role or private id;
* oracle submissions score 1.0 through the verifier and a wrong answer scores < 1.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction

import pytest

from perturb_eval.hashing import canonical_bytes, sha256_obj
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.scoring.grader import grade
from perturb_eval.synthetic import generate as G
from perturb_eval.synthetic.boolean import BooleanSCM, brute_force_state
from perturb_eval.synthetic.scm import LinearSCM, direction3, effect_symbolic, solve_numeric, topology_id
from perturb_eval.tasks.oracle import oracle_submission
from perturb_eval.tasks.smoke import oracle_execution_obj, submission_bytes
from perturb_eval.scoring.episode_scorer import SCORER_VERSION

FAMS = ("S01", "S02", "S03")
PARTS = ("train", "dev", "test")
N = 24
NODE = r"N[0-9A-F]{3}"


@functools.lru_cache(maxsize=None)
def recs(fam: str, part: str, n: int = N) -> tuple:
    return tuple(G.generate(fam, part, n))


def _json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


# ---------------------------------------------------------------- independent public-text parsers / evaluators
def _parse_linear_rule(text: str) -> tuple[str, Fraction | str, dict[str, Fraction | str]]:
    m = re.fullmatch(rf"({NODE}) = (.+)\.", text)
    assert m, text
    toks = m.group(2).split(" ")
    terms = [toks[0]] + [op + t for op, t in zip(toks[1::2], toks[2::2])]
    intercept: Fraction | str = Fraction(0)
    coefs: dict[str, Fraction | str] = {}
    for t in terms:
        sign = -1 if t[0] == "-" else 1
        t = t.lstrip("+-")
        if "*" in t:
            c, p = t.split("*")
        elif re.fullmatch(NODE, t):
            c, p = "1", t
        else:
            c, p = t, None
        val: Fraction | str = c if c.startswith("u") else sign * Fraction(c)
        if p is None:
            intercept = val
        else:
            coefs[p] = val
    return m.group(1), intercept, coefs


def _lin_state(eqs: dict, do: dict) -> dict:
    """Recursive evaluation from the parents (no topological order, no library code)."""
    memo: dict[str, Fraction] = {}

    def val(n: str) -> Fraction:
        if n in do:
            return do[n]
        if n not in memo:
            b, cs = eqs[n]
            memo[n] = b + sum((c * val(p) for p, c in cs.items()), Fraction(0))
        return memo[n]

    return {n: val(n) for n in eqs}


def _interventions(ep: Episode) -> dict[str, dict[str, Fraction]]:
    out = {i.intervention_id: {t: Fraction(i.value) for t in i.targets} for i in ep.interventions}
    out["baseline"] = {}
    return out


_BOOL_PATTERNS = [
    (rf"({NODE}) = ([01]) \(Boolean input; constant at baseline\)\.", lambda m: ("CONST", (), int(m[2]))),
    (rf"({NODE}) = level (\d) \(level input with levels 0 to 3; constant at baseline\)\.",
     lambda m: ("LEVEL", (), int(m[2]))),
    (rf"({NODE}) = NOT ({NODE})\.", lambda m: ("NOT", (m[2],), 0)),
    (rf"({NODE}) = ({NODE}) AND NOT ({NODE})\.", lambda m: ("ANDNOT", (m[2], m[3]), 0)),
    (rf"({NODE}) = ({NODE}(?: AND {NODE})+)\.", lambda m: ("AND", tuple(m[2].split(" AND ")), 0)),
    (rf"({NODE}) = ({NODE}(?: OR {NODE})+)\.", lambda m: ("OR", tuple(m[2].split(" OR ")), 0)),
    (rf"({NODE}) = AT_LEAST_(\d)_OF\(({NODE}(?:, {NODE})+)\)\.",
     lambda m: ("KOFN", tuple(m[3].split(", ")), int(m[2]))),
    (rf"({NODE}) = 1 if ({NODE}) >= (\d), else 0\.", lambda m: ("GE", (m[2],), int(m[3]))),
    (rf"({NODE}) = ({NODE})\.", lambda m: ("ID", (m[2],), 0)),
]


def _parse_bool_rule(text: str) -> tuple[str, tuple]:
    for pat, build in _BOOL_PATTERNS:
        m = re.fullmatch(pat, text)
        if m:
            return m[1], build(m)
    raise AssertionError(f"unparseable rule {text!r}")


def _bool_apply(rule: tuple, v: dict) -> int:
    kind, ps, k = rule
    if kind in ("CONST", "LEVEL"):
        return k
    xs = [v[p] for p in ps]
    return {"ID": lambda: xs[0], "NOT": lambda: 1 - xs[0], "AND": lambda: int(all(xs)), "OR": lambda: int(any(xs)),
            "ANDNOT": lambda: int(xs[0] == 1 and xs[1] == 0), "KOFN": lambda: int(sum(xs) >= k),
            "GE": lambda: int(xs[0] >= k)}[kind]()


def _bool_brute(rules: dict, do: dict) -> dict:
    names = sorted(rules)
    doms = [(do[n],) if n in do else ((0, 1, 2, 3) if rules[n][0] == "LEVEL" else (0, 1)) for n in names]
    sols = []
    for combo in itertools.product(*doms):
        v = dict(zip(names, combo))
        if all(n in do or _bool_apply(rules[n], v) == v[n] for n in names):
            sols.append(v)
    assert len(sols) == 1
    return sols[0]


def _range(label: str) -> tuple[Fraction, Fraction]:
    lo, hi = label.strip("[]").split(", ")
    return Fraction(lo), Fraction(hi)


# ---------------------------------------------------------------- 1. determinism + schema validity
@pytest.mark.parametrize("fam", FAMS)
def test_deterministic_and_schema_valid(fam):
    for part in PARTS:
        a, b = G.generate(fam, part, 9), G.generate(fam, part, 9)
        for x, y in zip(a, b):
            assert canonical_bytes(x.episode) == canonical_bytes(y.episode)
            assert canonical_bytes(x.gold) == canonical_bytes(y.gold)
            assert _json(x.meta) == _json(y.meta)
        assert [canonical_bytes(r.episode) for r in G.generate(fam, part, 4)] == \
               [canonical_bytes(r.episode) for r in a[:4]]  # per-index determinism (prefix-stable)
        for r in a:
            ep, g = Episode.model_validate(r.episode), Gold.model_validate(r.gold)
            assert ep.task_family == fam and ep.track.value == "synthetic" and ep.information_regime.value == "closed"
            assert canonical_bytes(ep) == canonical_bytes(r.episode)  # the dict is already the canonical public form
            assert g.truth_type.value == "synthetic_exact" and g.inference_scope.value == "synthetic_exact"
            assert g.scorer.family == fam and g.scorer.version == SCORER_VERSION
            assert g.provenance.partition == part and g.provenance.split_profile == "GS"
            assert g.episode_id == ep.episode_id and 1 <= len(ep.queries) <= 32
            assert {q.query_id for q in ep.queries} == {q.query_id for q in g.queries}
            assert all(e.kind == "stipulated_rule" for e in ep.evidence)
            names = set(re.findall(NODE, " ".join(e.text for e in ep.evidence)))
            assert names and all(re.fullmatch(NODE, n) for n in names)
            assert r.meta["partition"] == part and r.meta["family"] == fam
    other = G.generate(fam, "train", 3, seed_salt="perturb-eval/other-salt")
    default = G.generate(fam, "train", 3)
    assert [canonical_bytes(r.episode) for r in other] != [canonical_bytes(r.episode) for r in default]
    assert G.generate(fam, "dev", 0) == []


_DIGEST = """
import hashlib, json
from perturb_eval.hashing import canonical_bytes
from perturb_eval.synthetic.generate import generate
h = hashlib.sha256()
for fam in ("S01", "S02", "S03"):
    for part in ("train", "dev", "test"):
        for r in generate(fam, part, 6):
            h.update(canonical_bytes(r.episode) + canonical_bytes(r.gold) + json.dumps(r.meta, sort_keys=True).encode())
print(h.hexdigest())
"""


def test_byte_identical_across_processes_and_hash_seeds():
    """No set/dict iteration order leaks into the output: a fresh interpreter with another hash seed agrees."""
    local = {}
    exec(_DIGEST.replace("print(h.hexdigest())", "local['d'] = h.hexdigest()"), {"local": local})
    src = os.path.join(os.path.dirname(__file__), "..", "..", "src")
    for seed in ("0", "4242"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": os.path.abspath(src)}
        out = subprocess.run([sys.executable, "-c", _DIGEST], env=env, capture_output=True, text=True, check=True)
        assert out.stdout.strip() == local["d"]


def test_episode_ids_unique_and_bad_arguments_rejected():
    ids = [r.episode_id for f in FAMS for p in PARTS for r in recs(f, p)]
    assert len(ids) == len(set(ids))
    with pytest.raises(ValueError):
        G.generate("S04", "train", 1)
    with pytest.raises(ValueError):
        G.generate("S01", "smoke", 1)


# ---------------------------------------------------------------- 2. exact oracles
@pytest.mark.parametrize("part", PARTS)
def test_s01_two_oracles_agree_and_public_rules_reproduce_gold(part):
    n_cancel = 0
    for r in recs("S01", part):
        ep, g = Episode.model_validate(r.episode), Gold.model_validate(r.gold)
        c = r.meta["circuit"]
        scm = LinearSCM(nodes=tuple(c["nodes"]), intercepts={n: Fraction(v) for n, v in c["intercepts"].items()},
                        edges={(p, ch): Fraction(w) for p, ch, w in c["edges"]})
        eqs = {}
        for e in ep.evidence[1:]:
            node, b, cs = _parse_linear_rule(e.text)
            eqs[node] = (b, cs)
        assert set(eqs) == set(scm.nodes)
        ivs = _interventions(ep)
        base_pub = _lin_state(eqs, {})
        qs = {q.query_id: q for q in ep.queries}
        for gq in g.queries:
            q = qs[gq.query_id]
            do = ivs[q.condition_id]
            sym = effect_symbolic(scm, do, q.readout.id)
            num = solve_numeric(scm, do)[q.readout.id] - solve_numeric(scm)[q.readout.id]
            pub = _lin_state(eqs, do)[q.readout.id] - base_pub[q.readout.id]
            assert sym == num == pub  # two library oracles + the public-text evaluator, exactly
            assert gq.point_estimate == float(pub) and Fraction(gq.point_estimate) == pub
            if q.prediction_kind.value == "direction3":
                assert gq.label_state.value == direction3(pub, q.equivalence_margin)
            else:
                assert q.prediction_kind.value == "synthetic_value" and q.equivalence_margin == G.ABS_TOL
            if gq.strata["cancellation"] == "true":
                n_cancel += 1
                assert pub == 0 and int(gq.strata["n_paths"]) >= 2
        assert {gq.strata["n_interventions"] for gq in g.queries} >= {"1", "2"}  # simultaneous interventions asked
    assert n_cancel > 0  # opposite-sign path cancellation (equivalent_mean) is represented in every partition


@pytest.mark.parametrize("part", PARTS)
def test_s02_boolean_oracle_matches_brute_force_from_public_rules(part):
    for r in recs("S02", part):
        ep, g = Episode.model_validate(r.episode), Gold.model_validate(r.gold)
        scm = BooleanSCM.from_json(r.meta["circuit"])
        rules = dict(_parse_bool_rule(e.text) for e in ep.evidence[1:])
        assert set(rules) == set(scm.nodes)
        ivs = {k: {n: int(v) for n, v in d.items()} for k, d in _interventions(ep).items()}
        qs = {q.query_id: q for q in ep.queries}
        for gq in g.queries:
            q = qs[gq.query_id]
            do, out = ivs[q.condition_id], q.readout.id
            a, b, c = scm.evaluate(do)[out], brute_force_state(scm, do)[out], _bool_brute(rules, do)[out]
            assert a == b == c and gq.categorical_label == str(c) and q.candidates == ["0", "1"]


@pytest.mark.parametrize("part", PARTS)
def test_s03_identifiability_by_brute_force_enumeration(part):
    classes = defaultdict(int)
    for r in recs("S03", part):
        ep, g = Episode.model_validate(r.episode), Gold.model_validate(r.gold)
        texts = [e.text for e in ep.evidence[1:]]
        eqs = dict((n, (b, cs)) for n, b, cs in (_parse_linear_rule(t) for t in texts if re.match(rf"{NODE} = ", t)))
        unknowns, obs, cands = {}, [], {}
        for t in texts:
            if m := re.fullmatch(r"Unknown (u\d) takes exactly one of the values: (.+)\.", t):
                unknowns[m[1]] = [Fraction(x) for x in m[2].split(", ")]
            elif m := re.fullmatch(r"Observed exactly at baseline \(no intervention\): (.+)\.", t):
                obs.append(({}, m[1]))
            elif m := re.fullmatch(rf"Observed exactly under do\(({NODE}) = ([^)]+)\): (.+)\.", t):
                obs.append(({m[1]: Fraction(m[2])}, m[3]))
            elif m := re.fullmatch(rf"Candidate experiment (x\d): apply intervention x\d, do\(({NODE}) = ([^)]+)\), "
                                   rf"and measure ({NODE}) exactly\.", t):
                cands[m[1]] = ({m[2]: Fraction(m[3])}, m[4])
        obs = [(do, {k: Fraction(v) for k, v in (kv.split(" = ") for kv in vals.split(", "))}) for do, vals in obs]
        ivs = _interventions(ep)
        for xid, (do, _) in cands.items():
            assert ivs[xid] == do  # public candidate intervention matches its evidence description
        qs = {q.query_id: q for q in ep.queries}
        target, y = ivs["i1"], qs["q1"].readout.id
        syms = sorted(unknowns)
        prior, comp = {}, {}
        for assign in itertools.product(*(unknowns[s] for s in syms)):
            sub = dict(zip(syms, assign))
            num = {n: (sub.get(b, b) if isinstance(b, str) else b,
                       {p: (sub[c] if isinstance(c, str) else c) for p, c in cs.items()}) for n, (b, cs) in eqs.items()}
            eff = _lin_state(num, target)[y] - _lin_state(num, {})[y]
            prior[assign] = eff
            if all(_lin_state(num, do)[k] == v for do, vals in obs for k, v in vals.items()):
                comp[assign] = (eff, num)
        assert comp, "observations must be consistent with the generating model"
        effs = {e for e, _ in comp.values()}
        gq = {q.query_id: q for q in g.queries}
        ident = len(effs) == 1
        assert gq["q1"].categorical_label == ("identifiable" if ident else "not_identifiable")
        assert _range(gq["q2"].categorical_label) == (min(effs), max(effs))
        vals = sorted(set(prior.values()))
        assert {_range(c) for c in qs["q2"].candidates} == {(a, a) for a in vals} | set(itertools.combinations(vals, 2))
        if ident:
            assert gq["q3"].eligible and Fraction(gq["q3"].point_estimate) == effs.pop()
        else:
            assert not gq["q3"].eligible and gq["q3"].ineligibility_reason == "not_identifiable"
        decisive = set()
        for xid, (do, meas) in cands.items():
            seen = {}
            if all(seen.setdefault(_lin_state(num, do)[meas], eff) == eff for eff, num in comp.values()):
                decisive.add(xid)
        accepted = {gq["q4"].categorical_label, *gq["q4"].accepted_alternatives}
        assert qs["q4"].candidates == sorted(cands) + [G.NO_EXPERIMENT]
        if ident:
            assert accepted == {G.NO_EXPERIMENT}
        else:
            assert decisive and accepted == decisive  # gold = exactly the discriminating candidates
        classes[r.meta["identifiability"]] += 1
        assert r.meta["identifiability"] == ("not_identifiable" if not ident else
                                             "identifiable_unique" if len(comp) == 1 else "identifiable_ambiguous")
    assert classes == {"not_identifiable": N // 2, "identifiable_unique": N // 4, "identifiable_ambiguous": N // 4}


# ---------------------------------------------------------------- 3. topology / composition holdout
def _skeleton(fam: str, meta: dict) -> tuple[list[str], list[tuple[str, str]]]:
    if fam == "S02":
        c = meta["circuit"]
        return c["nodes"], [(p, n) for n, gt in c["gates"].items() for p in gt["parents"]]
    return meta["circuit"]["nodes"], [(p, c) for p, c, _ in meta["circuit"]["edges"]]


def test_topology_and_composition_holdout():
    G.check_holdout()
    cat = G.holdout_catalogue()
    topo: dict[str, set[str]] = {p: set() for p in PARTS}
    comp: dict[str, set[str]] = {p: set() for p in PARTS}
    motifs: dict[str, set[str]] = {p: set() for p in PARTS}
    for fam in FAMS:
        for p in PARTS:
            for r in recs(fam, p):
                tid = topology_id(*_skeleton(fam, r.meta))  # recomputed from the actual private circuit
                assert tid == r.meta["topology_id"] and tid in cat["topology"][p]
                assert all(q["strata"]["topology_id"] == tid for q in r.gold["queries"])
                topo[p].add(tid)
                motifs[p].add(r.meta["motif"])
                if fam == "S02":
                    comp[p].add(r.meta["composition_id"])
    for ids in (topo, comp, motifs):
        assert not ids["test"] & (ids["train"] | ids["dev"])
        assert not ids["dev"] & ids["train"]
    # every frozen test core is actually exercised
    assert motifs["test"] == set(G.LINEAR_HOLDOUT["test"]) | set(G.BOOL_HOLDOUT["test"])
    # train covers every S02 gate primitive; the withheld compositions are absent from train
    train_kinds = {gt["kind"] for r in recs("S02", "train") for gt in r.meta["circuit"]["gates"].values()}
    assert train_kinds == {"CONST", "LEVEL", "ID", "NOT", "AND", "OR", "KOFN", "ANDNOT", "GE"}


# ---------------------------------------------------------------- 4. S02 minimal pairs
@pytest.mark.parametrize("part", PARTS)
def test_s02_minimal_pairs_flip_exactly_as_designed(part):
    groups: dict[str, dict] = defaultdict(dict)
    for r in recs("S02", part):
        groups[r.meta["pair_id"]][r.meta["pair_role"]] = r
    assert len(groups) == N // 3
    loci = set()
    for g in groups.values():
        assert set(g) == {"base", "relevant", "irrelevant"}
        base = g["base"]
        lab = {k: {q["query_id"]: q["categorical_label"] for q in v.gold["queries"]} for k, v in g.items()}
        focal = base.meta["focal_query_id"]
        assert {q["query_id"] for q in base.gold["queries"] if q["strata"]["focal"] == "true"} == {focal}
        assert lab["relevant"][focal] != lab["base"][focal]  # the one relevant change flips the focal answer
        assert lab["irrelevant"] == lab["base"]  # the irrelevant change alters no answer at all
        for role in ("relevant", "irrelevant"):
            v = g[role]
            pb, pv = json.loads(canonical_bytes(base.episode)), json.loads(canonical_bytes(v.episode))
            for d in (pb, pv):
                d.pop("episode_id"), d.pop("parent_episode_id")
            diff = [(a["text"], b["text"]) for a, b in zip(pb["evidence"], pv["evidence"]) if a != b]
            assert len(diff) == 1  # exactly one rule/state differs ...
            assert diff[0][1].split(" = ")[0] == v.meta["mutation"]["node"]
            pb["evidence"] = pv["evidence"] = None
            assert pb == pv  # ... and everything else (names, interventions, queries, order) is identical
            assert v.meta["topology_id"] == base.meta["topology_id"]
            assert v.meta["composition_id"] == base.meta["composition_id"]
        loci.add(g["irrelevant"].meta["mutation_locus"])
        scm = BooleanSCM.from_json(base.meta["circuit"])
        out = base.meta["readout"]
        assert g["relevant"].meta["mutation"]["node"] in scm.ancestors(out) | {out}  # at or upstream of the readout
    assert loci <= {"ancestor_insensitive", "non_ancestor"}


# ---------------------------------------------------------------- 5. no leakage into the public episode
_FORBIDDEN = ('"train"', '"dev"', '"test"', "partition", "split", "motif", "topology", "composition", "cancel",
              "focal", "pair", "relevant", "label_state", "categorical_label", "point_estimate",
              "accepted_alternatives", "strata", "eligible", "circ-", "topo-", "comp-", "pair-", "synthetic_exact")
_MOTIF_WORDS = (*G.LINEAR_CORES, *G.BOOL_CORES, "relay", "ffl", "kofn", "shortcut", "bypass", "diamond", "chain")


def _strings(obj) -> list[str]:
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    return [obj] if isinstance(obj, str) else []


@pytest.mark.parametrize("fam", FAMS)
def test_public_episode_leaks_no_gold_or_design_labels(fam):
    first_value_qids = set()
    for p in PARTS:
        for r in recs(fam, p):
            blob = canonical_bytes(r.episode).decode()
            for bad in _FORBIDDEN:
                assert bad not in blob, (fam, p, bad)
            text = " ".join(_strings(r.episode)).lower()  # every public string value (keys are schema field names)
            for bad in _MOTIF_WORDS:
                assert bad not in text, (fam, p, bad)
            for k in ("topology_id", "composition_id", "pair_id", "circuit_id"):
                if r.meta.get(k):
                    assert r.meta[k] not in blob
            if fam == "S01":
                first_value_qids |= {qid for qid, m in r.meta["queries"].items()
                                     if m["role"] == "primary" and m["kind"] == "value"}
    if fam == "S01":
        assert len(first_value_qids) > 3  # query ids are salted, not role-ordered
    if fam == "S03":
        labels = {q["categorical_label"] for p in PARTS for r in recs(fam, p) for q in r.gold["queries"]
                  if q["query_id"] == "q4"}
        assert labels == {"x1", "x2", "x3", G.NO_EXPERIMENT}  # the decisive candidate's position is randomized


# ---------------------------------------------------------------- 6. oracle / wrong submissions through the verifier
def _grade(root, ep: Episode, gold: Gold, sub_obj: dict) -> dict:
    tests, art = root / "tests", root / "artifacts"
    tests.mkdir(parents=True)
    art.mkdir()
    (tests / "episode.json").write_bytes(canonical_bytes(ep))
    (tests / "gold.json").write_bytes(canonical_bytes(gold))
    (tests / "receipt.json").write_text(json.dumps({"episode_id": ep.episode_id,
                                                    "episode_public_sha256": sha256_obj(ep),
                                                    "scorer_version": SCORER_VERSION}))
    sub = submission_bytes(sub_obj)
    (art / "submission.json").write_bytes(sub)
    (art / "execution.json").write_text(json.dumps(oracle_execution_obj(sub, ep)))
    return grade(tests, art, root / "verifier")


def _wrong(sub: dict, ep: Episode, gold: Gold) -> dict:
    sub = json.loads(json.dumps(sub))
    gq = {q.query_id: q for q in gold.queries}
    qs = {q.query_id: q for q in ep.queries}
    for a in sub["answers"]:
        g = gq[a["query_id"]]
        if not g.eligible:
            continue
        q = qs[a["query_id"]]
        if a.get("label") is not None:
            accepted = {g.categorical_label or g.label_state.value, *g.accepted_alternatives}
            classes = q.candidates or q.classes
            bad = next(c for c in classes if c not in accepted)
            a["label"], a["probabilities"] = bad, {c: float(c == bad) for c in classes}
        else:
            a["predicted_effect"] += 1.0
        return sub
    raise AssertionError("no eligible query")


@pytest.mark.parametrize("fam", FAMS)
def test_oracle_scores_one_and_wrong_answer_scores_less(fam, tmp_path):
    for k, r in enumerate(recs(fam, "test")[:4]):  # S03: indices 0 and 2 are not identifiable (ineligible q3)
        ep, gold = Episode.model_validate(r.episode), Gold.model_validate(r.gold)
        res = _grade(tmp_path / f"ok{k}", ep, gold, oracle_submission(ep, gold))
        assert res["reward"] == 1.0, res
        per_q = json.loads((tmp_path / f"ok{k}" / "verifier" / "metrics.json").read_text())["per_query"]
        st = {q["status"] for q in per_q}
        assert "scored" in st and st <= {"scored", "ineligible"}
        if fam == "S03" and r.meta["identifiability"] == "not_identifiable":
            assert "ineligible" in st
        bad = _grade(tmp_path / f"bad{k}", ep, gold, _wrong(oracle_submission(ep, gold), ep, gold))
        assert bad["reward"] < 1.0, bad


def test_s03_accepted_alternative_experiment_scores_one(tmp_path):
    r = next(r for p in PARTS for r in recs("S03", p)
             if any(q["accepted_alternatives"] for q in r.gold["queries"]))
    ep, gold = Episode.model_validate(r.episode), Gold.model_validate(r.gold)
    sub = oracle_submission(ep, gold)
    g4 = next(q for q in gold.queries if q.query_id == "q4")
    alt = g4.accepted_alternatives[0]
    for a in sub["answers"]:
        if a["query_id"] == "q4":
            a["label"], a["probabilities"] = alt, {c: float(c == alt) for c in a["probabilities"]}
    assert _grade(tmp_path / "alt", ep, gold, sub)["reward"] == 1.0
    for a in sub["answers"]:  # claiming no experiment is needed for a non-identifiable effect is wrong
        if a["query_id"] == "q4":
            none = G.NO_EXPERIMENT
            a["label"], a["probabilities"] = none, {c: float(c == none) for c in a["probabilities"]}
    assert _grade(tmp_path / "none", ep, gold, sub)["reward"] < 1.0
