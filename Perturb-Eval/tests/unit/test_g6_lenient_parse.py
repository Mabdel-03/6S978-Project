"""DR-032 lenient-parse sensitivity: exactly two repairs (a stray quote glued to a numeric VALUE; a complete answers
object followed by stray closers); strings are never altered; a strictly parseable output is never re-parsed;
structural errors, duplicates and non-finite values stay invalid; repaired text goes through the same strict parser;
the text protocol hash does not depend on the sensitivity module."""

from __future__ import annotations

import json

from perturb_eval.analysis.lenient_parse import lenient_parse, repair
from perturb_eval.models.prompting import parse
from test_g5_prompting import _p03_episode  # noqa: E402


def _probs(ep, last_text: str | None = None):
    qs = [q.query_id for q in ep.queries]
    parts = [f'{{"query_id": "{q}", "probabilities": {{"up": 0.2, "down": 0.3, "equivalent_mean": 0.5}}}}'
             for q in qs[:-1]]
    parts.append(last_text or f'{{"query_id": "{qs[-1]}", "probabilities": {{"up": 0.1, "down": 0.1, '
                              f'"equivalent_mean": 0.8"}}}}')
    return qs, '{\n  "answers": [\n    ' + ",\n    ".join(parts) + "\n  ]\n}"


def test_stray_quote_after_number_is_repaired_without_touching_strings():
    ep, _ = _p03_episode()
    qs, text = _probs(ep)
    sub, _, rep = parse(text, ep)
    assert sub is None and rep.code == "unparseable_json"
    res = lenient_parse("<think>reasoning 0.5\" here</think>" + text, ep)
    assert res.repaired and res.repairs == ["stray_quote_after_number"] and res.status == "ok"
    assert res.strict_status == "invalid_output" and res.strict_code == "unparseable_json"
    by = {a["query_id"]: a for a in res.submission["answers"]}
    assert set(by) == set(qs)  # every query id string intact (the q01" closing quote is never stripped)
    assert by[qs[-1]]["probabilities"] == {"up": 0.1, "down": 0.1, "equivalent_mean": 0.8}


def test_complete_object_then_trailing_closer():
    ep, _ = _p03_episode()
    qs = [q.query_id for q in ep.queries]
    obj = {"answers": [{"query_id": q, "probabilities": {"up": 0.6, "down": 0.2, "equivalent_mean": 0.2}}
                       for q in qs]}
    for junk in ("}", "]}", "\n}\n"):
        text = json.dumps(obj) + junk
        assert parse(text, ep)[0] is None
        res = lenient_parse(text, ep)
        assert res.repaired and res.repairs == ["complete_object_then_trailing"] and len(res.submission["answers"]) \
            == len(qs)
    # both malformations at once
    _, t2 = _probs(ep)
    res = lenient_parse(t2 + "}", ep)
    assert res.repaired and res.repairs == ["stray_quote_after_number", "complete_object_then_trailing"]


def test_strict_success_is_never_reparsed_and_string_digits_untouched():
    ep, _ = _p03_episode()
    qs = [q.query_id for q in ep.queries]
    obj = {"answers": [{"query_id": q, "probabilities": {"up": 0.6, "down": 0.2, "equivalent_mean": 0.2}}
                       for q in qs], "rationale": 'ratio: 0.8", then more'}
    text = json.dumps(obj)
    res = lenient_parse(text, ep)
    assert not res.repaired and res.repairs == [] and res.status == "ok"
    assert res.submission == parse(text, ep)[0]
    # in a broken doc, a string ending in ':<number>' keeps its closing quote; only the glued value quote goes
    fixed, reps = repair('{"answers": [{"query_id": "q01", "note": "x: 3", "esc": "a\\" b: 2", '
                         '"probabilities": {"up": 1.0"}}]}')
    assert reps == ["stray_quote_after_number"]
    assert json.loads(fixed) == {"answers": [{"query_id": "q01", "note": "x: 3", "esc": 'a" b: 2',
                                              "probabilities": {"up": 1.0}}]}


def test_structural_errors_duplicates_and_nonfinite_stay_invalid():
    ep, _ = _p03_episode()
    qs = [q.query_id for q in ep.queries]
    a = [f'{{"query_id": "{q}", "probabilities": {{"up": 0.6, "down": 0.2, "equivalent_mean": 0.2}}}}' for q in qs]
    split = '{"answers": [' + ", ".join(a[:2]) + "], [" + ", ".join(a[2:]) + "]}"  # list split into two lists
    res = lenient_parse(split, ep)
    assert not res.repaired and res.status == "invalid_output"
    dup = '{"answers": [' + ", ".join(a) + '], "answers": []}}'
    res = lenient_parse(dup, ep)
    assert not res.repaired and res.status == "invalid_output"
    nan = '{"answers": [{"query_id": "%s", "probabilities": {"up": NaN, "down": 0.5"}}]}' % qs[0]
    res = lenient_parse(nan, ep)
    assert not res.repaired and res.status == "invalid_output"


def test_text_protocol_hash_excludes_the_sensitivity():
    import hashlib
    from pathlib import Path

    from perturb_eval.models import manifest, prompting

    assert manifest.text_protocol_sha256() == hashlib.sha256(Path(prompting.__file__).read_bytes()).hexdigest()
    assert "lenient" not in Path(prompting.__file__).read_text()
