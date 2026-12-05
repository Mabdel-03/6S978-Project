"""The gate is only a gate if it is enforced mechanically and cannot be quietly loosened. These
tests pin the yaml/Check correspondence, the verdict logic, the exit codes, and the fact that the
rendered row parses under rank.py's rules."""
from __future__ import annotations

import json
import re

import pytest
import yaml

from dnaharness.bm import gate as G
from dnaharness.bm import rank

CFG = yaml.safe_load(G.CONFIG.read_text())


def _ok(sub: str = "dms", **over):
    """A metric set that passes every check of `sub`.

    epi is three-way (more_extreme / as_predicted / less_extreme), so its chance level is 1/3 and
    its thresholds scale with that -- which is exactly the bug this fixture exists to catch."""
    m = {"n": 2947, "gold_at_pos0": 0.498, "answer_yes": 0.501, "mapped": 0.962,
         "prompt_text_acc": 0.504, "no_rule_acc": 0.499, "text_probe": 0.671, "bio_probe": 0.742,
         "joint_probe": 0.761, "resid": 0.090, "resid_lo": 0.070, "resid_hi": 0.110,
         "model_wt": 0.588, "model_shuf": 0.571,
         "text_cue_acc": 0.55, "site_text_leak": 0.52,
         "additive_acc": 0.70,
         "oracle": 1.0, "ceiling": 0.81, "composition_premium": 0.12, "perprop_auroc": 0.78,
         "rule_text_leak": 0.51, "covariate_leak": 0.52, "flat_probe_ood": 0.52,
         "perprop_auroc_floor": 0.68, "shortcut_excess": 0.01,
         "additive_oracle": 0.71, "count_rule_acc": 0.5}
    if sub == "epi":
        m.update({"prompt_text_acc": 0.336, "text_probe": 0.371, "bio_probe": 0.420,
                  "joint_probe": 0.440, "resid": 0.069, "resid_lo": 0.030, "resid_hi": 0.105,
                  "model_wt": 0.372, "model_shuf": 0.340, "additive_acc": 0.340})
    m.update(over)
    return m


# ---------------------------------------------------------------------- the yaml / Check contract


def test_registered_before_any_screen_and_version_is_an_int():
    assert isinstance(CFG["version"], int)
    assert str(CFG["registered"]) == "2026-11-27"


def test_every_per_family_key_is_a_known_subfamily():
    assert set(CFG["per_family"]) == set(G.SUBFAMILIES)


def test_every_named_check_exists():
    for sub, body in CFG["per_family"].items():
        for name in (body or {}).get("checks") or CFG["defaults"]["checks"]:
            assert name in G.CHECKS, f"{sub} names unknown check {name!r}"


def test_every_check_has_its_threshold_available():
    """A check whose bound is absent would raise at gate time, i.e. after the screen was paid for."""
    for sub in G.SUBFAMILIES:
        th = G.thresholds(sub)
        for name in th["checks"]:
            assert G.CHECKS[name].bound in th, f"{sub}: {name} needs {G.CHECKS[name].bound}"


def test_no_orphan_thresholds_in_the_yaml():
    """Every numeric threshold must be consumed by some check, or it is decoration."""
    bounds = {c.bound for c in G.CHECKS.values()} | {c.target_key for c in G.CHECKS.values() if c.target_key}
    meta = {"checks", "version", "registered", "screen"}
    for sub in G.SUBFAMILIES:
        th = G.thresholds(sub)
        for key, val in th.items():
            if key in meta or not isinstance(val, (int, float)):
                continue
            assert key in bounds, f"{sub}: threshold {key!r} is not used by any check"


def test_thresholds_merge_defaults_with_family_override():
    base = CFG["defaults"]["resid_acc_min"]
    assert G.thresholds("dms")["resid_acc_min"] == base
    assert G.thresholds("epi")["resid_acc_min"] == 0.04 != base
    assert G.thresholds("mpra-gpra")["resid_acc_min"] == 0.06


def test_unknown_subfamily_raises():
    with pytest.raises(KeyError):
        G.thresholds("nope")


# ------------------------------------------------------------------------------- verdict logic


@pytest.mark.parametrize("sub", G.SUBFAMILIES)
def test_all_families_go_on_good_metrics(sub):
    res = G.evaluate(sub, _ok(sub))
    assert res.verdict == G.GO, G.render(res)
    assert res.missing == []
    assert all(p for _, p, _ in res.checks)


@pytest.mark.parametrize("sub", G.SUBFAMILIES)
def test_missing_metric_is_inconclusive_not_go(sub):
    """bio_probe is checked by every family, so dropping it must never read as GO."""
    m = _ok(sub)
    m.pop("bio_probe")
    res = G.evaluate(sub, m)
    assert res.verdict == G.INCONCLUSIVE
    assert "bio_probe" in res.missing


def test_none_valued_metric_counts_as_missing():
    res = G.evaluate("dms", _ok(resid=None))
    assert res.verdict == G.INCONCLUSIVE


@pytest.mark.parametrize("over, failing", [
    ({"resid": 0.01}, "resid joint-text"),
    ({"resid_lo": -0.01}, "resid lower bound"),
    ({"bio_probe": 0.40}, "bio probe"),
    ({"text_probe": 0.95}, "text probe (headroom)"),
    ({"prompt_text_acc": 0.72}, "model without the bio input (must be chance)"),
    ({"mapped": 0.50}, "native mapped rate"),
    ({"gold_at_pos0": 0.70}, "gold presented first"),
    ({"n": 100}, "usable screening items"),
])
def test_each_failing_metric_gives_nogo_and_names_the_check(over, failing):
    res = G.evaluate("dms", _ok(**over))
    assert res.verdict == G.NOGO
    failed = [label for label, passed, _ in res.checks if not passed]
    assert failing in failed, failed


def test_epi_additive_null_is_gated():
    """A3's real adversary. Because the label IS the presence of epistasis, the additive model is
    chance by construction -- so the check proves the balancing worked, and a high value means it
    did not (the negative-epistasis prior leaked)."""
    assert G.evaluate("epi", _ok("epi", additive_acc=0.72)).verdict == G.NOGO
    assert G.evaluate("epi", _ok("epi", additive_acc=0.34)).verdict == G.GO


def test_epi_chance_is_one_third_not_one_half():
    """The three-way question's chance level. A 0.5 target would make the construction check
    unpassable and silently mark a correctly built family NO-GO."""
    assert G.thresholds("epi")["chance"] == pytest.approx(1 / 3, abs=1e-3)
    assert G.thresholds("dms")["chance"] == 0.5
    # a model sitting at two-way chance in a three-way task is a leak, not a pass
    assert G.evaluate("epi", _ok("epi", prompt_text_acc=0.50)).verdict == G.NOGO


def test_dms_text_cue_is_gated():
    assert G.evaluate("dms", _ok("dms", text_cue_acc=0.85)).verdict == G.NOGO


def test_dms_site_feature_leak_is_gated():
    """The KEGG trap for A1: position + from/to residue + BLOSUM predicts DMS scores well, so if
    any of that reaches the shown text the biological input is redundant."""
    assert G.evaluate("dms", _ok("dms", site_text_leak=0.72)).verdict == G.NOGO


def test_rulecomp_requires_the_flat_probe_to_fail_out_of_distribution():
    """The sharpest check in the study: if a flat readout transfers across rule combinations, the
    family tests interpolation, not reasoning."""
    assert G.evaluate("rulecomp", _ok("rulecomp", flat_probe_ood=0.80)).verdict == G.NOGO
    assert G.evaluate("rulecomp", _ok("rulecomp", flat_probe_ood=0.52)).verdict == G.GO


def test_rulecomp_headline_is_the_composition_premium_not_the_residual():
    """A linear probe cannot represent AND/OR/XOR over LATENT properties with the rule as a side
    feature, so joint - text understates B's ceiling. B is gated on the premium instead, and must
    not be gated on the residual."""
    th = G.thresholds("rulecomp")
    assert "premium" in th["checks"]
    assert "residual" not in th["checks"] and "residual_lo" not in th["checks"]
    assert G.evaluate("rulecomp", _ok("rulecomp", composition_premium=0.01)).verdict == G.NOGO
    # ... and a family with no measurable residual can still pass, which is the point
    m = _ok("rulecomp", composition_premium=0.12)
    m.pop("resid"); m.pop("resid_lo")
    assert G.evaluate("rulecomp", m).verdict == G.GO


def test_rulecomp_gates_both_construction_directions():
    """text-only chance (C1) and bio-only chance (C2). Only the conjunction forces integration."""
    assert G.evaluate("rulecomp", _ok("rulecomp", prompt_text_acc=0.70)).verdict == G.NOGO
    assert G.evaluate("rulecomp", _ok("rulecomp", no_rule_acc=0.70)).verdict == G.NOGO


def test_rulecomp_gates_the_annotation_completeness_metaleak():
    """Richer UniProt entries are likelier to have any feature annotated, so under a conjunctive
    rule 'accept' correlates with entry quality. KEGG never checked its analogue of this."""
    assert G.evaluate("rulecomp", _ok("rulecomp", covariate_leak=0.72)).verdict == G.NOGO


def test_rulecomp_oracle_must_be_near_exact():
    """Anything below ~1.0 on curated values is a bug in the rules engine, not a weak model."""
    assert G.evaluate("rulecomp", _ok("rulecomp", oracle=0.80)).verdict == G.NOGO


def test_rulecomp_uses_binary_balance_not_positional_balance():
    th = G.thresholds("rulecomp")
    assert "balance_binary" in th["checks"]
    assert "balance" not in th["checks"]
    # so a skewed yes-rate is caught ...
    assert G.evaluate("rulecomp", _ok("rulecomp", answer_yes=0.70)).verdict == G.NOGO
    # ... and positional balance, which is meaningless for a binary item, is not required
    m = _ok("rulecomp")
    m.pop("gold_at_pos0")
    assert G.evaluate("rulecomp", m).verdict == G.GO


# ------------------------------------------------------------------------- rendering and the CLI


def test_render_last_line_parses_as_a_ranking_row():
    res = G.evaluate("dms", _ok())
    line = G.render(res).splitlines()[-1]
    assert line.startswith("|")
    assert not line.startswith("|---")
    assert not line.lower().startswith("| family")
    assert len(line.strip("|").split("|")) == 10
    # the heading rank.py looks for, so the row is actually collected
    assert re.search(r"#+\s*Ranking[- ]table row[s]?\s*\n", "## Ranking-table rows\n")
    # HEADER is two lines (column names + separator); the row must match the column line's arity
    assert rank.HEADER.splitlines()[0].count("|") == line.count("|")


def test_render_row_survives_rank_py_line_filter():
    """rank.py keeps a line only if it starts with '|' and is neither the separator nor the header."""
    line = G.render(G.evaluate("dms", _ok())).splitlines()[-1].strip()
    kept = line.startswith("|") and not line.startswith("|---") and not line.lower().startswith("| family")
    assert kept


def test_render_marks_missing_metrics_distinctly_from_failures():
    m = _ok()
    m.pop("bio_probe")
    out = G.render(G.evaluate("dms", m))
    assert "MISSING" in out
    assert "VERDICT: INCONCLUSIVE" in out


def test_ranking_row_tolerates_absent_optional_metrics():
    res = G.evaluate("dms", _ok())
    res.metrics.pop("model_wt")
    row = G.ranking_row(res)
    assert row.count("|") == 11 and "-" in row


@pytest.mark.parametrize("verdict, code", [(G.GO, 0), (G.NOGO, 2), (G.INCONCLUSIVE, 3)])
def test_exit_codes_are_distinct_and_shell_chainable(verdict, code):
    assert G.EXIT[verdict] == code
    assert G.EXIT[G.GO] == 0, "only GO may be 0, or `gate && generate` would run on a failure"


def test_cli_roundtrip_writes_json_and_returns_the_exit_code(tmp_path):
    mf = tmp_path / "m.json"
    mf.write_text(json.dumps(_ok()))
    out = tmp_path / "gate.json"
    rc = G.main(["--subfamily", "dms", "--metrics", str(mf), "--json", str(out)])
    assert rc == 0
    d = json.loads(out.read_text())
    assert d["verdict"] == G.GO and d["subfamily"] == "dms" and d["version"] == CFG["version"]

    mf.write_text(json.dumps(_ok(resid=0.0)))
    assert G.main(["--subfamily", "dms", "--metrics", str(mf)]) == 2


def test_cli_with_no_metrics_is_inconclusive_not_go():
    assert G.main(["--subfamily", "dms"]) == 3



# ----------------------------------------------------------------------------- v3: family B splits

V3 = ["rulecomp-atoms", "rulecomp-flat-id", "rulecomp-flat-ood", "rulecomp-nested", "rulecomp-relational"]


def test_v3_is_an_amendment_not_a_rewrite():
    """v2's `rulecomp` entry stays registered: a superseded threshold is part of the record."""
    assert CFG["version"] >= 3
    assert "rulecomp" in CFG["per_family"]
    for sub in V3:
        assert sub in CFG["per_family"], sub


@pytest.mark.parametrize("sub", V3[1:])
def test_v3_composition_splits_gate_the_configuration_shortcut(sub):
    """A reader that skips one of a rule's properties must not beat the operator's own floor."""
    assert "shortcut" in CFG["per_family"][sub]["checks"]
    res = G.evaluate(sub, _ok(sub, shortcut_excess=0.12))
    assert res.verdict == G.NOGO


@pytest.mark.parametrize("sub", ["rulecomp-flat-ood", "rulecomp-nested", "rulecomp-relational"])
def test_v3_ood_splits_require_a_composition_premium(sub):
    assert "premium" in CFG["per_family"][sub]["checks"]
    assert G.evaluate(sub, _ok(sub, composition_premium=0.02)).verdict == G.NOGO


def test_v3_in_distribution_control_is_not_held_to_a_premium():
    """A flat model trained on in-distribution rules SHOULD do well on them; that is the control."""
    assert "premium" not in CFG["per_family"]["rulecomp-flat-id"]["checks"]
    assert G.evaluate("rulecomp-flat-id", _ok("rulecomp-flat-id", composition_premium=0.0)).verdict == G.GO


@pytest.mark.parametrize("sub", V3)
def test_v3_every_split_gates_its_weakest_property(sub):
    assert G.evaluate(sub, _ok(sub, perprop_auroc_floor=0.55)).verdict == G.NOGO


def test_v3_nested_ceiling_accounts_for_compounding_extraction():
    """Three extractions at 0.9 each give 0.73 before any reasoning error, so the nested split's
    ceiling bar is lower than the flat splits' -- registered, not adjusted after the fact."""
    th = G.thresholds("rulecomp-nested")
    assert th["ceiling_min"] < G.thresholds("rulecomp-flat-ood")["ceiling_min"]



# ----------------------------------------------------------------------------- v4: family M

@pytest.mark.parametrize("sub", ["mutcomp-k2", "mutcomp-deep"])
def test_v4_composition_must_be_reachable_from_the_single_mutant_pieces(sub):
    assert G.evaluate(sub, _ok(sub, additive_oracle=0.55)).verdict == G.NOGO


@pytest.mark.parametrize("sub", ["mutcomp-k2", "mutcomp-deep"])
def test_v4_mutation_count_must_carry_nothing(sub):
    """Both variants of a pair have the same k; a count rule above chance means the pairing is wrong."""
    assert G.evaluate(sub, _ok(sub, count_rule_acc=0.58)).verdict == G.NOGO


def test_v4_additive_threshold_is_principled_not_fitted_to_the_observed_value():
    """additive_oracle was seen at build time (deep 0.709); the bar sits well below it, at 0.60."""
    assert G.thresholds("mutcomp-deep")["additive_oracle_min"] == 0.60



# ----------------------------------------------------------------------------- v5: family R

@pytest.mark.parametrize("sub", ["regcomp-pairs-ood", "regcomp-triads"])
def test_v5_dna_ood_splits_require_a_premium_and_bound_the_shortcut(sub):
    assert G.evaluate(sub, _ok(sub, composition_premium=0.0)).verdict == G.NOGO
    assert G.evaluate(sub, _ok(sub, shortcut_excess=0.2)).verdict == G.NOGO


def test_v5_dna_in_distribution_control_has_no_premium_check():
    assert "premium" not in CFG["per_family"]["regcomp-pairs-id"]["checks"]
