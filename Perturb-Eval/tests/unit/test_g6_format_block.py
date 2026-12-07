"""DR-034: the answer contract shows an example for EVERY answer key an episode needs (not only the first two
queries' keys) and names the "probabilities" key in the rule text, so an episode that mixes kinds (S01: value +
direction3) can be answered from the prompt alone; an answer that follows the shown examples parses for every query."""

from __future__ import annotations

import json

from perturb_eval.models.prompting import _format_block, answer_key, parse
from perturb_eval.synthetic import generate as G


def _keys_shown(block: str) -> set[str]:
    head = block.split("\n- ")[0]
    return {k for k in ("probabilities", "value", "genes", "ranked", "summary") if f'"{k}":' in head}


def _follow_examples(ep) -> str:
    ans = []
    for q in ep.queries:
        k = answer_key(q)
        if k == "value":
            ans.append({"query_id": q.query_id, "value": 0.0})
        elif k == "probabilities":
            opts = list(q.candidates or q.classes)
            ans.append({"query_id": q.query_id, "probabilities": {c: (1.0 if i == 0 else 0.0)
                                                                  for i, c in enumerate(opts)}})
        elif k == "summary":
            ans.append({"query_id": q.query_id, "summary": "x"})
    return json.dumps({"answers": ans})


def test_every_needed_answer_key_has_an_example():
    for fam in ("S01", "S02", "S03"):
        for ep in G.generate(fam, "dev", 24):
            from perturb_eval.schemas.episode import Episode

            ep = Episode.model_validate(ep.episode) if hasattr(ep, "episode") else ep
            block = _format_block(ep)
            need = {answer_key(q) for q in ep.queries}
            assert need <= _keys_shown(block), (fam, need, block)
            assert '"probabilities"' in block or "probabilities" not in need


def test_value_first_s01_episode_still_shows_probabilities_and_parses():
    from perturb_eval.schemas.episode import Episode

    eps = [Episode.model_validate(r.episode) for r in G.generate("S01", "dev", 24)]
    ep = next(e for e in eps if {answer_key(q) for q in e.queries} == {"value", "probabilities"})
    vals = [q for q in ep.queries if answer_key(q) == "value"]
    rest = [q for q in ep.queries if answer_key(q) != "value"]
    ep = ep.model_copy(update={"queries": vals + rest})  # the pilot failure: two value queries first
    block = _format_block(ep)
    assert _keys_shown(block) == {"value", "probabilities"}
    assert 'give "probabilities" for exactly the listed classes' in block
    sub, _, rep = parse(_follow_examples(ep), ep)
    assert rep.status == "ok" and not rep.dropped and len(sub["answers"]) == len(ep.queries)
    # predicted_effect: the prompt says where it goes; placed there it is kept, placed inside probabilities it is not
    assert 'next to "probabilities"' in block and 'never put it inside "probabilities"' in block
    d = next(q for q in ep.queries if q.prediction_kind.value == "direction3")
    ok = {"answers": [{"query_id": d.query_id, "probabilities": {c: 1.0 / len(d.classes) for c in d.classes},
                       "predicted_effect": -0.3}]}
    bad = {"answers": [{"query_id": d.query_id, "probabilities": {**{c: 1.0 / len(d.classes) for c in d.classes},
                                                                  "predicted_effect": -0.3}}]}
    sub, _, rep = parse(json.dumps(ok), ep)
    assert sub["answers"][0]["predicted_effect"] == -0.3 and not rep.dropped.get(d.query_id)
    _, _, rep = parse(json.dumps(bad), ep)
    assert rep.dropped[d.query_id] == "probability_keys_mismatch"
