"""G4 P03 builders: public episodes from label-free panels validate and leak nothing; gold joins private labels;
the public half runs under the private-read audit hook (T-L05)."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pandas as pd
import pytest

from perturb_eval.data.effects import LabelPolicy
from perturb_eval.hashing import canonical_bytes
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.tasks.common import balanced_shards
from perturb_eval.tasks.measured import gold_p03, public_p03

GENES = [f"HGNC:{i}" for i in range(1, 49)]
CTX = "cell_line=K562|day=8|screen=genome_wide|species=human"


def _inputs():
    cons = pd.DataFrame({"condition_id": ["D02:x:crispri:HGNC:791:ATF6"], "intervention_key": ["crispri:HGNC:791"],
                         "context_key": [CTX], "hgnc_id": ["HGNC:791"], "control_group": [""],
                         "compound_id": [None], "dose_value": [None]})
    panels = pd.DataFrame({"profile": "G02", "partition": "test", "condition_id": cons.condition_id[0],
                           "node": "n", "gene": GENES, "pool": ["train_responsive"] * 16 + ["knowledge"] * 16
                           + ["expression_stratified"] * 16, "rank": range(48), "shortfall": False})
    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 9000}
    return cons, panels, asset


def test_balanced_shards_are_near_equal_and_outcome_blind():
    s = balanced_shards(GENES, key=lambda g: g, salt="x")
    assert [len(x) for x in s] == [24, 24] and sorted(sum(s, [])) == sorted(GENES)
    assert [len(x) for x in balanced_shards(list(range(65)), str, "y")] == [22, 22, 21]
    assert balanced_shards(GENES, key=lambda g: g, salt="x") == s


def test_public_p03_validates_and_contains_no_private_fields():
    cons, panels, asset = _inputs()
    recs = public_p03("D02", "K562_gwps", panels, cons, lambda c, g: asset, lambda h: f"SYM{h[5:]}")
    assert len(recs) == 2 and {r.meta["n_shards"] for r in recs} == {2}
    assert len({r.episode["parent_episode_id"] for r in recs}) == 1
    for r in recs:
        ep = Episode.model_validate(r.episode)
        assert len(ep.queries) == 24 and ep.queries[0].equivalence_margin == 0.10
        blob = canonical_bytes(r.episode).decode()
        for bad in ("G02", '"test"', "train_responsive", "knowledge", "partition", "D02:x", "label_e0", '"delta"',
                    '"lower"', '"interval"', "unresolved", "pool"):
            assert bad not in blob, bad
        assert "HGNC:791=SYM791" in blob  # target annotated for the model


def test_gold_p03_masks_unresolved_and_ineligible():
    cons, panels, asset = _inputs()
    recs = public_p03("D02", "K562_gwps", panels, cons, lambda c, g: asset, lambda h: None)
    lab = {}
    for k, g in enumerate(GENES):
        state = ["up", "down", "equivalent_mean", "unresolved"][k % 4]
        lab[("G02", cons.condition_id[0], g)] = {"label_e010": state, "eligible": k != 0, "delta": 0.1 * (k % 3),
                                                  "lower": -0.1, "upper": 0.2}
    pol = LabelPolicy()
    golds = [Gold.model_validate(gold_p03(r, lab, pol)) for r in recs]
    qs = [q for g in golds for q in g.queries]
    assert len(qs) == 48
    assert sum(q.eligible for q in qs) == 35  # 12 unresolved + 1 ineligible masked
    assert all(q.label_state is None or q.label_state.value != "unresolved" or not q.eligible for q in qs)
    assert all(g.provenance.split_profile == "G02" and g.provenance.partition == "test" for g in golds)


def test_public_builder_runs_under_private_read_guard(tmp_path):
    priv = tmp_path / "derived" / "labels"
    priv.mkdir(parents=True)
    (priv / "secret.parquet").write_text("x")
    code = textwrap.dedent(f"""
        import sys, pandas as pd
        from perturb_eval.access import forbid_private_reads
        forbid_private_reads([{str(priv)!r}])
        sys.path.insert(0, {str(tmp_path)!r})
        from perturb_eval.tasks.measured import public_p03
        cons = pd.DataFrame({{"condition_id": ["c"], "intervention_key": ["crispri:HGNC:1"], "context_key": ["cell_line=K562"],
                             "hgnc_id": ["HGNC:1"], "control_group": [""], "compound_id": [None], "dose_value": [None]}})
        pan = pd.DataFrame({{"profile": "G01", "partition": "dev", "condition_id": "c", "node": "n", "gene": ["HGNC:2"],
                            "pool": "p", "rank": [0], "shortfall": False}})
        a = {{"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a"*64, "sha256": "b"*64, "n_cells": 1}}
        print(len(public_p03("D02", "s", pan, cons, lambda c, g: a, lambda h: None)))
        try:
            open({str(priv / "secret.parquet")!r}).read()
        except PermissionError:
            print("blocked")
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["1", "blocked"]


def test_public_p03_leaves_g08_dose_folds_to_p09():
    """DR-015 ownership: G08 dose folds belong to P09 (and doubles to P07/P08); P03 never builds them."""
    cons, panels, asset = _inputs()
    both = pd.concat([panels, panels.assign(profile="G08i"), panels.assign(profile="G08e")], ignore_index=True)
    recs = public_p03("D02", "K562_gwps", both, cons, lambda c, g: asset, lambda h: None)
    assert {r.meta["profile"] for r in recs} == {"G02"}


def test_train_in_profiles_stratum_marks_arms_public_elsewhere():
    from perturb_eval.tasks.build import add_train_elsewhere_strata

    assign = {"G01": {"n": "test", "m": "train"}, "G02": {"n": "train"}, "G04": {"n": "dev"}}
    golds = [{"episode_id": "e1", "queries": [{"strata": {}}, {"strata": {}}]},
             {"episode_id": "e2", "queries": [{"strata": {}}]}]
    metas = {"e1": {"node": "n"}, "e2": {"node": "x"}}
    add_train_elsewhere_strata(golds, metas, "P03", assign)
    assert golds[0]["queries"][1]["strata"]["train_in_profiles"] == "G02"
    assert golds[1]["queries"][0]["strata"]["train_in_profiles"] == "none"
    g9 = [{"episode_id": "d", "queries": [{"strata": {}}]}]
    m9 = {"d": {"doses": {"10.0": "a", "100.0": "b", "1000.0": "c", "10000.0": "dd"}, "nodes": ["m", "n", "x", "y"],
                "held_out_doses": [100.0, 1000.0]}}
    add_train_elsewhere_strata(g9, m9, "P09", assign)  # node m (10 nM, a TRAIN dose) is support, not scored
    assert g9[0]["queries"][0]["strata"]["train_in_profiles"] == "G02"
