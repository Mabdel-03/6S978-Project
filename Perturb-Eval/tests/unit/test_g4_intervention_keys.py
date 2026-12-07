"""DR-038: '+' joins components of a canonical key only before a '<kind>:' prefix; compound names may contain '+'."""

from __future__ import annotations

from perturb_eval.data.interventions import is_combination, key_modality, key_parts
from perturb_eval.tasks.measured import modality_of


def test_plus_inside_a_compound_name_is_not_a_combination():
    for k in ("chemical:compound:(+)-JQ1@1000nM", "chemical:compound:ENMD-2076 L-(+)-Tartaric acid@10nM"):
        assert key_parts(k) == [k] and not is_combination(k)
        assert key_modality(k) == modality_of(k) == "chemical"


def test_real_combinations_still_split():
    k = "crispra:HGNC:10760+crispra:HGNC:30011"
    assert key_parts(k) == ["crispra:HGNC:10760", "crispra:HGNC:30011"] and is_combination(k)
    assert key_modality(k) == "crispra"
    mixed = "chemical:compound:(+)-JQ1@100nM+crispri:HGNC:1"
    assert key_parts(mixed) == ["chemical:compound:(+)-JQ1@100nM", "crispri:HGNC:1"] and key_modality(mixed) == "mixed"
    assert key_parts("crispri:HGNC:10058") == ["crispri:HGNC:10058"]
