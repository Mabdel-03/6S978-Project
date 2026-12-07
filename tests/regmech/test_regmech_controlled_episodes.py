"""C_grounded release episodes (bm/regmech/controlled_episodes.py) under the real release writer: public inputs carry
no gold or generator metadata and no DNA outside raw conditions; facts appear only in c_symbolic; native tasks have
one handle per construct; every C condition pairs by item; the two minimal-protocol variants share one seeded set
subset; the host oracle reproduces gold and a flipped answer scores 0; an unaudited corpus is refused."""
import copy
import json
import re

import numpy as np
import pytest

from dnaharness.bm.regmech import controlled as C
from dnaharness.bm.regmech import controlled_episodes as CE
from dnaharness.bm.regmech import provenance as P
from dnaharness.bm.regmech import scoring as S
from dnaharness.bm.regmech.contracts import ContractError
from dnaharness.bm.regmech.harbor_export import RegMechReleaseWriter

MICRO = {"schema_version": C.SCHEMA_CONFIG,
         "splits": {"train": {"matched_sets": 4, "atoms_only": 2, "holdout_fraction": 0.0},
                    "dev": {"matched_sets": 6, "atoms_only": 4, "holdout_fraction": 0.5},
                    "eval": {"matched_sets": 6, "atoms_only": 4, "holdout_fraction": 0.5}},
         "catalog": {"samples_per_cell": 150, "max_examples": 4}}
C_CONDS = ["c_symbolic", "c_raw", "c_native", "c_native_min", "c_raw_min", "c_atoms_raw", "c_atoms_native"]
PRIVATE = {"output", "atom_values", "node_values", "planted", "structure", "set_id", "twin_id", "member",
           "relation_to_base", "prior_stratum", "episode_key", "edit", "graph_change", "answer", "split",
           "question_predicate_id", "generator_version", "data_provenance"}
DNA_RUN = re.compile(r"[ACGT]{20,}")


@pytest.fixture(scope="module")
def ctrl_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("regmech_root")
    rng = np.random.default_rng(5)
    seqs = ["".join(rng.choice(list("ACGT"), 160)) for _ in range(60)]
    corpus = C.build_corpus(MICRO, seqs, seed=1729, run_audit=False)
    out = root / "controlled" / "ctest"
    C.write_corpus(corpus, str(out))
    m = json.loads((out / "manifest.json").read_text())
    m["audits"] = {"all_pass": True, "note": "test corpus; the G8 audits are tested in test_regmech_controlled"}
    (out / "manifest.json").write_text(json.dumps(m))
    return root, corpus


@pytest.fixture
def patched(ctrl_root, monkeypatch, conditions):
    root, corpus = ctrl_root
    monkeypatch.setattr(P, "regmech_root", lambda: root)
    conds = copy.deepcopy(conditions)
    for c in ("c_native_min", "c_raw_min"):
        conds[c]["n_sets"] = {"pilot": 3, "eval": 3}
    rel = {"name": "ctest_v1", "tier": "pilot", "seed": 3, "conditions": C_CONDS, "controlled_corpus": "ctest"}
    return rel, conds, corpus


def test_episodes_pair_and_hide_gold(patched):
    rel, conds, corpus = patched
    out = CE.episodes_for_release(rel, conds)
    assert set(out) == set(C_CONDS)
    dev = [e for e in corpus["episodes"] if e["split"] == "dev"]
    by_key = {e["episode_key"]: e for e in dev}
    n_sets = len({e["set_id"] for e in dev if e["member"] != "ATOM"})
    n_atoms = sum(e["member"] == "ATOM" for e in dev)
    ids = {c: [e.item_id for e in eps] for c, eps in out.items()}
    assert len(ids["c_symbolic"]) == 5 * n_sets and ids["c_symbolic"] == ids["c_raw"] == ids["c_native"]
    assert len(ids["c_raw_min"]) == 15 and ids["c_raw_min"] == ids["c_native_min"]
    assert set(ids["c_raw_min"]) <= set(ids["c_raw"])
    assert len(ids["c_atoms_raw"]) == n_atoms and ids["c_atoms_raw"] == ids["c_atoms_native"]
    for cid, eps in out.items():
        rep = conds[cid]["representation"]
        for ep in eps:
            src = by_key[ep.item_id.split("|", 1)[1]]
            inp = ep.inputs
            assert not PRIVATE & set(inp), (cid, PRIVATE & set(inp))
            text = json.dumps(inp)
            gold_val = src["answer"] if src["member"] == "ATOM" else src["output"]
            assert ep.gold["targets"][0]["value"] == gold_val and ep.meta["answer"] == gold_val
            assert ep.meta["c_set_id"] == src["set_id"] and ep.meta["family_split"] == "dev"
            if rep == "facts":
                assert "constructs" not in inp and not DNA_RUN.search(text) and ep.sequences == {}
                assert inp["facts"]["predicate_values"] == src["atom_values"]
            else:
                assert "facts" not in inp and inp["matching_rules"] == src["matching_rules"]
                assert [c["construct_id"] for c in inp["constructs"]] == [c["construct_id"] for c in src["constructs"]]
                if rep == "native":
                    assert not DNA_RUN.search(text) and all(c["dna_handle"] is None for c in inp["constructs"])
                    assert ep.native and len(inp["constructs"]) <= 4
                else:
                    assert all(c["dna"] == ep.sequences[c["construct_id"]] for c in inp["constructs"])
            if conds[cid].get("atoms_only"):
                assert len(inp["predicate_definitions"]) == 1 and "rule_graph" not in inp
            else:
                assert inp["rule_graph"] == src["rule_graph"] and inp["synthetic_context"] == src["synthetic_context"]
                nodes = ep.gold["evidence"]["node_values"]
                assert nodes[src["rule_graph"]["output_node"]] == gold_val


def test_writer_oracle_and_flipped_answer(patched, tmp_path):
    rel, conds, _ = patched
    out = CE.episodes_for_release(rel, conds)
    with RegMechReleaseWriter("regmech-smoke", "ctest_v1", "plumbing", "plumbing", conds, out_root=tmp_path,
                              sif="/nonexistent/test.sif", provenance={"test": True}) as w:
        for cid in C_CONDS:
            for ep in out[cid][:6]:
                w.add(ep)
        w.close()
    root = tmp_path / "ctest_v1"
    rows = [json.loads(x) for x in (root / "_meta" / "index.jsonl").read_text().splitlines()]
    assert {r["condition"] for r in rows} == set(C_CONDS)
    handles = json.loads((root / "_meta" / "handles.json").read_text())
    for r in rows:
        tdir = root / r["condition"] / r["task_name"]
        inp = json.loads((tdir / "environment" / "inputs.json").read_text())
        gold = json.loads((tdir / "tests" / "gold.json").read_text())
        if conds[r["condition"]]["representation"] == "native":
            hs = [c["dna_handle"] for c in inp["constructs"]]
            assert all(h in handles for h in hs) and len(set(hs)) == len(hs)
        v = gold["targets"][0]["value"]
        if gold["answer_protocol"] == S.MIN_SCHEMA:
            good, bad = f"Answer: {v}\n", f"Answer: {1 - v}\n"
        else:
            mk = lambda x: json.dumps({"schema_version": S.ANSWER_SCHEMA, "episode_id": gold["episode_id"],
                                       "predictions": [{"target_id": "target_output", "point": x}]})
            good, bad = mk(v), mk(1 - v)
        assert S.score_record(good.encode(), gold)["reward"] == 1.0
        assert S.score_record(bad.encode(), gold)["reward"] == 0.0
        assert S.score_record(b"Answer: 0.5\n" if gold["answer_protocol"] == S.MIN_SCHEMA else
                              json.dumps({"schema_version": S.ANSWER_SCHEMA, "episode_id": gold["episode_id"],
                                          "predictions": [{"target_id": "target_output", "point": 0.5}]}).encode(),
                              gold)["reward"] == 0.0


def test_unaudited_corpus_and_train_split_refused(ctrl_root, monkeypatch, tmp_path):
    root, corpus = ctrl_root
    bad = tmp_path / "controlled" / "unaudited"
    C.write_corpus(corpus, str(bad))
    monkeypatch.setattr(P, "regmech_root", lambda: tmp_path)
    with pytest.raises(ContractError, match="audits"):
        CE.load_split("dev", "unaudited")
    with pytest.raises(ContractError, match="never released"):
        CE.load_split("train", "unaudited")
