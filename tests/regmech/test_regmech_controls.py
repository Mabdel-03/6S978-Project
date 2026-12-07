"""C7 control answerers: protocol-correct answers from public inputs only, scored by the real host scorer."""
from __future__ import annotations

import json

import pytest

from dnaharness.bm.regmech import controls as CT
from dnaharness.bm.regmech import scoring as S
from dnaharness.bm.regmech.harbor_export import RegMechReleaseWriter
from dnaharness.bm.regmech.release import episodes_for

REL = {"name": "ctl_v1", "tier": "smoke", "seed": 5, "b_split": "dev", "n_b_families": 3, "n_default": 2,
       "days": [0, 3], "conditions": "all"}
B_CONDS = ("b_missing_raw", "b_missing_annotations", "b_missing_no_dna", "b_missing_wrongdna_raw",
           "b_missing_raw_min", "b_missing_no_dna_min")


@pytest.fixture(scope="module")
def rel(tmp_path_factory, synth, conditions):
    tmp = tmp_path_factory.mktemp("ctl")
    with RegMechReleaseWriter("regmech-test", "ctl_v1", "plumbing", "plumbing", conditions, out_root=tmp,
                              sif="/nonexistent/test.sif", provenance={"test": True}) as w:
        for ep in episodes_for(REL, conditions, synth):
            w.add(ep)
        w.close()
    root = tmp / "ctl_v1"
    rows = [json.loads(x) for x in (root / "_meta" / "index.jsonl").read_text().splitlines()]
    return root, [r for r in rows if r["condition"] in B_CONDS]


def _inputs(root, r):
    return json.loads((root / r["condition"] / r["task_name"] / "environment" / "inputs.json").read_text())


def test_true_y11_scores_one_in_both_protocols(rel):
    root, rows = rel
    seen = set()
    for r in rows:
        y11 = next(t["value"] for t in r["gold"]["targets"] if t["target_id"] == r["gold"]["primary_target_id"])
        ans = CT.answer_text(_inputs(root, r), y11)
        res = S.score_record(ans.encode(), r["gold"])
        assert res["parse_status"] == "valid", (r["condition"], res["parse_status"], ans)
        assert res["reward"] == pytest.approx(1.0, abs=1e-3), (r["condition"], res["reward"])
        seen.add(r["gold"]["answer_protocol"])
    assert seen == {"regmech.answer.v1", "regmech.answer_min.v1"}


def test_visible_reads_displayed_singles_and_dna(rel):
    root, rows = rel
    for r in rows:
        add, dna = CT.visible(_inputs(root, r))
        assert add == pytest.approx(r["meta"]["additive_y11"], abs=0.02)        # displayed (2-dp) singles
        assert (dna is not None) == (r["condition"] in ("b_missing_raw", "b_missing_wrongdna_raw",
                                                        "b_missing_raw_min"))


def test_dnahash_is_deterministic_and_dna_sensitive():
    a, b = CT.dnahash_eps("ACGT|TTGA", 0.5), CT.dnahash_eps("ACGT|TTGA", 0.5)
    assert a == b and CT.dnahash_eps("ACGT|TTGC", 0.5) != a and CT.dnahash_eps(None, 0.5) == 0.0


def test_control_answers_follow_the_shown_dna(rel):
    root, rows = rel
    P = {"sd_train_eps": 0.4, "preds": {}}
    for r in rows:
        m = r["meta"]
        P["preds"][(m["family_id"], int(m["day"]), None)] = {"B4": 0.1, "B10": 0.3}
        if m.get("donor_family_id"):
            P["preds"][(m["family_id"], int(m["day"]), m["donor_family_id"])] = {"B4": 0.1, "B10": -0.2}
    for r in rows:
        m = r["meta"]
        key = (m["family_id"], int(m["day"]), m.get("donor_family_id"))
        inp = _inputs(root, r)
        add, dna = CT.visible(inp)
        pt = lambda ans: float(ans.strip().split()[-1]) if ans.startswith("Answer:") else \
            next(p["point"] for p in json.loads(ans)["predictions"] if p["target_id"].endswith("y11"))
        assert pt(CT.control_answer("control-b4", r["condition"], inp, key, P)) == pytest.approx(add + 0.1, abs=1e-4)
        b10 = pt(CT.control_answer("control-b10", r["condition"], inp, key, P))
        want = 0.1 if dna is None else (-0.2 if m.get("donor_family_id") else 0.3)
        assert b10 == pytest.approx(add + want, abs=1e-4), r["condition"]
