"""bm.facts_arms prompt blocks: facts cover exactly the criterion's properties, bind to the right entity, never
state the answer, and the mismatch arm reads another unit's predictions."""
import random

from dnaharness.bm import facts_arms as FA

FACTS_B = {"units": {"P1": {"true": {"nucleus": True, "signal": False}, "probe": {"nucleus": 0.81, "signal": 0.12}},
                     "P2": {"true": {"nucleus": False, "signal": True}, "probe": {"nucleus": 0.20, "signal": 0.93}}},
           "mismatch_pool": {"P1": {"nucleus": 0.81, "signal": 0.12}, "P2": {"nucleus": 0.20, "signal": 0.93},
                             "P3": {"nucleus": 0.55, "signal": 0.44}}}


SINGLE_PL = {"<PROT:aa>": {"role": "A", "accession": "P1"}}


def _single_row():
    return {"task_name": "t", "rule_id": "xor(nucleus,!signal)", "protein_a": "P1", "protein_b": None}


def test_single_protein_true_facts_cover_only_rule_props():
    blk = FA._binary_block("rulecomp", _single_row(), {"protein": "<PROT:aa>"}, FACTS_B, "true",
                           random.Random(0), [], SINGLE_PL)
    assert "<PROT:aa> (the protein):" in blk
    assert "the protein is found in the nucleus: TRUE" in blk
    assert "the protein has a signal peptide: FALSE" in blk
    assert blk.count("  - ") == 2                       # exactly the two leaves, nothing else


def test_probe_facts_give_probabilities_not_verdicts():
    blk = FA._binary_block("rulecomp", _single_row(), {"protein": "<PROT:aa>"}, FACTS_B, "probe",
                           random.Random(0), [], SINGLE_PL)
    assert "probability 0.81" in blk and "probability 0.12" in blk
    assert "TRUE" not in blk and "FALSE" not in blk
    assert "accept" not in blk.lower() and "reject" not in blk.lower()


def test_relational_entities_bind_by_payload_role_not_display_order():
    # the task writers shuffle presentation order: here role A (P1) is listed SECOND
    row = {"task_name": "t", "rule_id": "and(A.nucleus,B.signal)", "protein_a": "P1", "protein_b": "P2"}
    inputs = {"proteins": [{"code": "DOB2", "protein": "<PROT:b>"}, {"code": "KIM4", "protein": "<PROT:a>"}]}
    pl = {"<PROT:a>": {"role": "A", "accession": "P1"}, "<PROT:b>": {"role": "B", "accession": "P2"}}
    blk = FA._binary_block("rulecomp", row, inputs, FACTS_B, "true", random.Random(0), [], pl)
    assert "protein KIM4 is found in the nucleus: TRUE" in blk          # KIM4 = role A = P1
    assert "protein DOB2 has a signal peptide: TRUE" in blk             # DOB2 = role B = P2


def test_role_unit_disagreeing_with_index_raises():
    import pytest
    row = {"task_name": "t", "rule_id": "and(A.nucleus,B.signal)", "protein_a": "P1", "protein_b": "P2"}
    inputs = {"proteins": [{"code": "DOB2", "protein": "<PROT:b>"}, {"code": "KIM4", "protein": "<PROT:a>"}]}
    pl = {"<PROT:a>": {"role": "A", "accession": "P2"}, "<PROT:b>": {"role": "B", "accession": "P1"}}
    with pytest.raises(ValueError):
        FA._binary_block("rulecomp", row, inputs, FACTS_B, "true", random.Random(0), [], pl)


def test_mismatch_reads_another_unit():
    blk = FA._binary_block("rulecomp", _single_row(), {"protein": "<PROT:aa>"}, FACTS_B, "mismatch",
                           random.Random(3), ["P1", "P2", "P3"], SINGLE_PL)
    assert "probability 0.81" not in blk                                 # never its own predictions


def test_regcomp_facts_are_levels():
    facts = {"units": {"E1": {"true": {"K562": False}, "probe": {"K562": 0.3}}}}
    row = {"task_name": "t", "rule_id": "is(K562)", "elements": ["E1"]}
    blk = FA._binary_block("regcomp", row, {"elements": [{"code": "GOF5", "dna": "<DNA:x>"}]}, facts, "true",
                           random.Random(0), [], {"<DNA:x>": {"role": "A", "element": "E1"}})
    assert "element GOF5's expression level in erythroleukemia K562 cells: LOW" in blk


def test_mut_block_lists_values_per_candidate_without_substitution_names():
    facts = {"units": {"D|A1V": {"true": -0.5, "probe": -0.2}, "D|C2W": {"true": 0.4, "probe": 0.1},
                       "D|E3K": {"true": 1.0, "probe": 0.3}, "D|F4L": {"true": -2.0, "probe": -0.9}}}
    row = {"DMS_id": "D", "cand_codes": ["XAB1", "YCD2"], "cand_ids": ["A1V:C2W", "E3K:F4L"]}
    blk = FA._mut_block(row, facts, "true", None)
    assert "candidate XAB1 (2 substitutions): -0.50, +0.40" in blk
    assert "candidate YCD2 (2 substitutions): +1.00, -2.00" in blk
    assert "A1V" not in blk and "E3K" not in blk
