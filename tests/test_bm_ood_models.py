"""Model-comparison plumbing of the OOD suite: native-model prompts (bm.models.ood_prompt) and the comparison's
diagnostic verdict parser (bm.ood_compare.lenient_binary)."""
import json

import pytest

from dnaharness.bm.models import ood_prompt as O
from dnaharness.bm.runner import Task

MUT_INSTR = ("# Which variant is fitter?\n\n- `wildtype`: an opaque handle to the wild-type protein.\n"
             "- `candidates`: the two variants, each with a `code`, a `variant` handle (the full variant sequence), "
             "and `parts`: one handle per single-substitution variant; together the parts make up the candidate's "
             "substitutions.\n- `assay`: what was measured.\n")


def _task(tmp_path, inputs, payload, instr="Decide.\n"):
    d = tmp_path / "t"
    d.mkdir(exist_ok=True)
    (d / "instruction.md").write_text(instr)
    return Task(name="t", dataset="wt", inputs=inputs, payload=payload, dir=d)


def test_relational_slots_in_reading_order_with_codes(tmp_path):
    inputs = {"proteins": [{"code": "NIJ7", "protein": "<PROT:aaaaaaaaaaaaaaaa>"},
                           {"code": "LAP8", "protein": "<PROT:bbbbbbbbbbbbbbbb>"}], "criterion": "c"}
    payload = {"<PROT:aaaaaaaaaaaaaaaa>": {"sequence": "MKA"}, "<PROT:bbbbbbbbbbbbbbbb>": {"sequence": "MKB"}}
    segs = O.segments(_task(tmp_path, inputs, payload))
    assert [k for k, _ in segs] == ["text", "text", "protein", "text", "protein", "text"]
    assert segs[1][1] == "<PROT:aaaaaaaaaaaaaaaa> (protein NIJ7):" and segs[2][1] == "MKA"
    assert segs[3][1] == "<PROT:bbbbbbbbbbbbbbbb> (protein LAP8):" and segs[4][1] == "MKB"
    # the final text is exactly the text-only arm's prompt: no sequence appears in it
    assert "MKA" not in segs[-1][1] and "<PROT:aaaaaaaaaaaaaaaa>" in segs[-1][1]
    assert O.n_bio(segs) == 2


def test_no_bio_condition_has_only_the_text_prompt(tmp_path):
    inputs = {"proteins": [{"code": "NIJ7"}, {"code": "LAP8"}], "criterion": "c"}
    segs = O.segments(_task(tmp_path, inputs, {}))
    assert len(segs) == 1 and segs[0][0] == "text" and O.n_bio(segs) == 0


def test_mutcomp_parts_dropped_from_slots_inputs_and_instruction(tmp_path):
    inputs = {"wildtype": "<PROT:0000000000000000>",
              "candidates": [{"code": "DEJ9", "variant": "<PROT:1111111111111111>",
                              "parts": ["<PROT:2222222222222222>", "<PROT:3333333333333333>"]},
                             {"code": "DOH9", "variant": "<PROT:4444444444444444>",
                              "parts": ["<PROT:5555555555555555>", "<PROT:6666666666666666>"]}], "assay": "a"}
    payload = {h: {"sequence": f"S{i}"} for i, h in enumerate(
        ["<PROT:0000000000000000>", "<PROT:1111111111111111>", "<PROT:2222222222222222>", "<PROT:3333333333333333>",
         "<PROT:4444444444444444>", "<PROT:5555555555555555>", "<PROT:6666666666666666>"])}
    t = _task(tmp_path, inputs, payload, MUT_INSTR)
    segs = O.segments(t)
    assert O.n_bio(segs) == 3                                  # wild type + two variants
    text = segs[-1][1]
    assert "parts" not in text and "<PROT:2222222222222222>" not in text
    assert "a `variant` handle (the full variant sequence)." in text
    full = O.segments(t, parts=True)
    assert O.n_bio(full) == 7 and "<PROT:2222222222222222>" in full[-1][1]


def test_dna_slots_and_as_text(tmp_path):
    inputs = {"elements": [{"code": "MEM7", "dna": "<DNA:aaaaaaaaaaaaaaaa>"}], "criterion": "c"}
    segs = O.segments(_task(tmp_path, inputs, {"<DNA:aaaaaaaaaaaaaaaa>": {"sequence": "ACGT"}}))
    assert [k for k, _ in segs] == ["text", "text", "dna", "text"]
    assert "DNA encoder" in segs[0][1]
    txt = O.as_text(segs)
    assert "encoder" not in txt.splitlines()[0] and "ACGT" in txt and txt.endswith("answer directly.")


def test_text_prompt_matches_text_llm_prompt(tmp_path):
    pytest.importorskip("dnaharness.bm.models.text_llm")
    from dnaharness.bm.models.text_llm import prompt_for
    inputs = {"protein": "<PROT:aaaaaaaaaaaaaaaa>", "criterion": "c"}
    t = _task(tmp_path, inputs, {"<PROT:aaaaaaaaaaaaaaaa>": {"sequence": "MK"}})
    assert O.segments(t)[-1][1] == prompt_for(t)


@pytest.mark.parametrize("text,want", [
    ("the protein should be accepted.", "accept"),
    ("should be `ACCEPTED`.", "accept"),
    ("so it should not be accepted", "reject"),
    ("it is not rejected", "accept"),
    ("a criterion for acceptance; its role in lipid metabolism", None),
    ("Answer: reject", "reject"),
    ("is accepted ... Therefore the word is `reject`", "reject"),
])
def test_lenient_binary(text, want):
    pytest.importorskip("pandas")
    from dnaharness.bm.ood_compare import lenient_binary
    assert lenient_binary(text) == want


def test_sample_file_shape_if_present():
    if not O.SAMPLE.exists():
        pytest.skip("sample not built")
    s = json.load(open(O.SAMPLE))
    for ds in O.PROTEIN_DATASETS + O.DNA_DATASETS:
        conds = s[ds]
        if ds.endswith("leafatoms"):
            assert list(conds) == ["wt"]
        else:
            n = {len(v) for v in conds.values()}
            assert len(conds) == 3 and n == {300}
