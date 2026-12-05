"""Embedding skills: label-free readouts on synthetic Evo2 outputs, held-out cv fits, and the REPL tools."""
import numpy as np
import pandas as pd
import pytest

from dnaharness.runtime import skills as RS
from dnaharness.runtime.prompts import KEGG_LABELS
from dnaharness.skills import build as B


class FakeStore:
    """Causal toy encoder: embedding[t] depends only on x[:t+1], like Evo2."""

    def __init__(self, seqs):
        self.seqs = seqs

    def _emb(self, s):
        rng = {c: np.random.default_rng(ord(c)).normal(size=8) for c in "ACGT"}
        out, acc = [], np.zeros(8)
        for c in s:
            acc = 0.9 * acc + rng[c]
            out.append(acc.copy())
        return np.array(out)

    def emb(self, sha):
        return self._emb(self.seqs[sha])

    def mean(self, sha):
        return self.emb(sha).mean(0)

    def lp(self, sha):
        s = self.seqs[sha]
        return np.array([-1.0 if c in "GC" else -2.0 for c in s[1:]])


REF = "ACGTACGTAC" * 10
SNV = REF[:50] + ("A" if REF[50] != "A" else "C") + REF[51:]
DEL = REF[:50] + REF[53:]


def _ff(ref, var):
    st = FakeStore({"r": ref, "v": var})
    return B.free_features(ref, var, "r", "v", st)


def test_identical_pair_has_zero_effect():
    f = _ff(REF, REF)
    assert f["variant_effect"]["identical_sequences"]
    assert f["variant_effect"]["delta_ll"] == 0
    assert f["embedding_delta"]["peak"] == 0 and f["embedding_delta"]["peak_offset"] is None


def test_snv_changes_start_at_the_edit():
    f = _ff(REF, SNV)
    assert f["variant_effect"]["edit_start"] == 50
    assert f["variant_effect"]["edit_len_ref"] == f["variant_effect"]["edit_len_var"] == 1
    assert f["embedding_delta"]["peak_offset"] >= 50
    assert sum(f["embedding_delta"]["profile"][:4]) == 0      # bins wholly before the edit are unchanged


def test_deletion_is_aligned_on_the_suffix():
    f = _ff(REF, DEL)
    ve = f["variant_effect"]
    assert ve["edit_len_ref"] - ve["edit_len_var"] == 3
    assert f["embedding_delta"]["window_len"] == len(DEL)


def test_cv_excludes_the_held_out_pair():
    rng = np.random.default_rng(0)
    lab = pd.DataFrame({"row_id": [f"r{i}" for i in range(12)], "pair_id": [f"p{i // 2}" for i in range(12)],
                        "label": ["a", "b"] * 6, "text_group_id": ["t0"] * 12})
    X = rng.normal(size=(12, 6))
    cv = B.CV(lab, X, n_pca=3)
    _, _, Z, keep = cv.fit(frozenset({"p0", "p3"}))
    assert keep.sum() == 8 and not keep[[0, 1, 6, 7]].any()
    ro = cv.readouts(X[0], frozenset({"p0"}), "t0", k=2)
    assert len(ro["probe"]) == 2 and abs(sum(x["p"] for x in ro["probe"]) - 1) < 0.01
    assert all(n["same_question"] for n in ro["neighbors"])


def _entry(regime):
    f = _ff(REF, SNV)
    e = {"regime": regime, **f}
    if regime == "cv":
        e.update(probe=[{"label": "melanoma", "p": 0.6}], neighbors=[{"label": "melanoma", "sim": 0.9}])
    return e


def test_tool_sets_match_regime():
    assert set(RS.make_tools(_entry("free"))) == {"variant_effect", "embedding_delta", "normalize_label"}
    cvt = RS.make_tools(_entry("cv"))
    assert {"embedding_probe", "similar_variants"} <= set(cvt)
    assert cvt["embedding_probe"]["tool"]()[0]["label"] == "melanoma"


def test_no_dna_keeps_the_tool_set_but_reports_absence():
    t = RS.make_tools({"regime": "cv"})
    assert {"embedding_probe", "similar_variants", "variant_effect"} <= set(t)
    assert "No DNA" in t["variant_effect"]["tool"]()["note"]
    assert "No DNA" in t["embedding_probe"]["tool"]()[0]["note"]


@pytest.mark.parametrize("guess,want", [("Melanoma", "melanoma"), ("parkinson disease", "parkinson's disease"),
                                        ("AML acute myeloid leukaemia", "acute myeloid leukemia")])
def test_normalize_label(guess, want):
    out = RS.make_tools(None)["normalize_label"]["tool"](guess)
    assert want in out and all(o in KEGG_LABELS for o in out)


def test_skills_prompt_has_no_format_braces():
    assert "{" not in RS.SKILLS_PROMPT and "}" not in RS.SKILLS_PROMPT


def test_hidden_tools_are_dropped():
    e = {**_entry("cv"), "hide": ["embedding_probe"]}
    e.pop("probe")
    assert "embedding_probe" not in RS.make_tools(e) and "similar_variants" in RS.make_tools(e)
    assert RS.tool_names({"regime": "cv_group"})[-2:] == ["embedding_probe", "similar_variants"]


def test_direct_skills_prompt_carries_every_readout():
    from dnaharness.runtime import prompts
    p = prompts.direct_skills_prompt("Which disease?", REF, SNV, _entry("cv"))
    for k in ("variant_effect", "embedding_delta", "embedding_probe", "similar_variants", "melanoma", "Answer:"):
        assert k in p
    assert "normalize_label" not in p
    assert "No DNA" in prompts.direct_skills_prompt("Q?", None, None, {"regime": "cv"})


def test_infra_errors_are_tagged_not_scored(tmp_path):
    from dnaharness.analysis.collect import _infra_error
    msg = "BadRequestError: 400 - Your credit balance is too low to access the Anthropic API."
    assert _infra_error({"error": msg}, {}) == "billing"
    assert _infra_error({"status": "ok"}, {}) is None
    rj = tmp_path / "response.json"
    rj.write_text('{"error": "{\\"message\\": \\"Your credit balance is too low\\"}", "content": null}')
    assert _infra_error({}, {}, rj) == "billing"


def test_direct_skills_without_skills_is_the_raw_call():
    from dnaharness.harbor_ext.agents import DirectAgent
    from dnaharness.runtime import prompts
    inp = {"question": "Q?", "reference_sequence": REF, "variant_sequence": SNV,
           "dna_handles": {"reference": "<DNA:aaaaaaaaaaaaaaaa>", "variant": "<DNA:bbbbbbbbbbbbbbbb>"}}
    msgs = DirectAgent._messages(None, inp, "skills")
    assert msgs[0]["content"] == prompts.direct_raw_prompt("Q?", REF, SNV)
