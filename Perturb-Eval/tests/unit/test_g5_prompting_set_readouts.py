"""G5 text protocol 3 (DR-042): set readouts get a universe baseline instead of an empty list.

Protocol 2 rendered "... per query gene): ." for P04 ``mapped_universe`` and legacy K562-Set cluster readouts, so the
model was asked about "every gene of the mapped universe given by the baseline profile" and shown no gene. Expected
values below are written by hand from the fixture, not computed with the renderer's helpers."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from perturb_eval.models.prompting import P04_BASELINE_GENES, P04_MAX_GENES, PublicAssets, parse, render
from perturb_eval.schemas.base import SCHEMA_VERSION
from perturb_eval.schemas.episode import Episode

SHA = "0" * 64


def _asset(tmp_path, ids, syms, mu, handle="ctrl-u"):
    np.savez(tmp_path / f"{handle}.npz", hgnc_ids=np.array(ids), symbols=np.array(syms),
             mean_log1p_tp10k=np.asarray(mu, np.float32), mean_tp10k=np.expm1(np.asarray(mu, np.float32)),
             detection=np.full(len(ids), 0.5, np.float32), n_cells=np.int64(321))
    (tmp_path / "index.json").write_text(json.dumps({handle: {"path": f"{handle}.npz"}}))
    return PublicAssets(tmp_path)


def _episode(family, queries, handle="ctrl-u"):
    return Episode.model_validate({
        "schema_version": SCHEMA_VERSION, "episode_id": "pe-set", "parent_episode_id": "pe-parent",
        "task_family": family, "track": "prediction", "information_regime": "closed",
        "context": {"species": "human", "cell_line": "K562"},
        "interventions": [{"intervention_id": "i1", "kind": "crispri", "targets": ["HGNC:5"]}],
        "baseline_inputs": [{"kind": "profile", "handle": handle,
                             "representation": "matched_control_pseudobulk_mean_log1p_tp10k",
                             "effect_scale": "mean_log1p_tp10k", "n_cells": 321, "sha256": SHA,
                             "gene_universe_sha256": SHA, "missingness": "absent"}],
        "evidence": [{"evidence_id": "genes", "kind": "gene_annotation", "text": "HGNC:5=G5.", "source": "HGNC"}],
        "queries": queries, "question": "Predict the full response.",
        "output_contract": {"schema_version": SCHEMA_VERSION, "max_json_bytes": 1048576, "max_claims": 0,
                            "claims_required": False, "rationale_max_words": None},
        "support_observations": [], "prompt_version": "perturb-eval-prompt-v1"})


P04_Q = [{"query_id": "q01", "condition_id": "i1", "readout": {"kind": "set", "id": "mapped_universe"},
          "prediction_kind": "numeric_delta", "reference_frame": "matched_control",
          "effect_scale": "mean_log1p_tp10k_delta"},
         {"query_id": "q02", "condition_id": "i1", "readout": {"kind": "set", "id": "mapped_universe"},
          "prediction_kind": "signed_rank", "reference_frame": "matched_control", "effect_scale": "signed_rank"}]


def _user(ep, assets):
    return render(ep, assets)[1]["content"]


def test_small_universe_is_listed_whole_in_hand_computed_bins(tmp_path):
    # 6 genes; bins of 0.25: 1.30 -> [1.25,1.50); 1.10 and 1.00 -> [1.00,1.25); 0.30 -> [0.25,0.50); 0.0 x2 -> [0,0.25)
    ids = ["HGNC:9", "HGNC:3", "HGNC:7", "HGNC:1", "HGNC:4", "HGNC:2"]
    syms = ["NINE", "THREE", "SEVEN", "ONE", "FOUR", "TWO"]
    mu = [1.0, 1.3, 0.0, 1.1, 0.3, 0.0]
    u = _user(_episode("P04", P04_Q), _asset(tmp_path, ids, syms, mu))
    assert "per query gene): ." not in u
    assert "The mapped universe is these 6 genes, highest control mean first" in u
    rows = re.findall(r"^  \[(\d\.\d\d), (\d\.\d\d)\): (.*)$", u, re.M)
    # equal means are ordered by HGNC id as a string: "HGNC:2" < "HGNC:7"
    assert rows == [("1.25", "1.50", "THREE"), ("1.00", "1.25", "ONE, NINE"), ("0.25", "0.50", "FOUR"),
                    ("0.00", "0.25", "TWO, SEVEN")]
    assert "321 matched control cells" in u
    # the answer contract names genes by symbol and states both caps
    assert '"gene": "SYMBOL"' in u and "HGNC:1234" not in u
    assert f"list up to {P04_MAX_GENES} genes with your predicted change" in u
    assert f"list up to {P04_MAX_GENES} genes from most to least affected" in u


def test_large_universe_shows_the_top_genes_and_the_bound(tmp_path):
    n = P04_BASELINE_GENES + 250
    ids = [f"HGNC:{100000 + i}" for i in range(n)]
    syms = [f"G{i:05d}" for i in range(n)]
    mu = [4.0 - 3.9 * i / n for i in range(n)]  # strictly decreasing with i
    u = _user(_episode("P04", P04_Q), _asset(tmp_path, ids, syms, mu))
    shown = re.findall(r"G\d{5}", u)
    assert shown == syms[:P04_BASELINE_GENES]  # exactly the top block, in order, once each
    bound = 4.0 - 3.9 * (P04_BASELINE_GENES - 1) / n
    assert f"The mapped universe has {n} genes; listed are the {P04_BASELINE_GENES} with the highest control mean" in u
    assert f"of at most {np.float32(bound):.2f})" in u


def test_legacy_cluster_set_readout_gets_the_universe_listing(tmp_path):
    q = [{"query_id": "q01", "condition_id": "i1", "readout": {"kind": "set", "id": "18-cell cycle"},
          "prediction_kind": "binary_de", "classes": ["de", "not_de"], "reference_frame": "matched_control",
          "effect_scale": "mean_log1p_tp10k_delta"}]
    u = _user(_episode("P01", q), _asset(tmp_path, ["HGNC:1", "HGNC:2"], ["ONE", "TWO"], [0.6, 2.2]))
    assert "The mapped universe is these 2 genes" in u
    assert re.findall(r"^  \[.*$", u, re.M) == ["  [2.00, 2.25): TWO", "  [0.50, 0.75): ONE"]
    assert "numeric_delta" not in u.split("Output format:")[1]  # no P04 rule in a class-only episode


def test_gene_readouts_render_as_in_protocol_2(tmp_path):
    q = [{"query_id": "q01", "condition_id": "i1", "readout": {"kind": "gene", "id": "HGNC:2"},
          "prediction_kind": "binary_de", "classes": ["de", "not_de"], "reference_frame": "matched_control",
          "effect_scale": "mean_log1p_tp10k_delta"}]
    u = _user(_episode("P01", q), _asset(tmp_path, ["HGNC:1", "HGNC:2"], ["ONE", "TWO"], [0.6, 2.2]))
    # symbols come from the episode evidence (only HGNC:5 here), so the row is keyed by the HGNC id
    assert "(mean log1p(counts per 10,000) per query gene): HGNC:2: mean 2.200, detected in 50% of cells." in u
    assert "mapped universe" not in u


@pytest.mark.parametrize("gene", ["TWO", "HGNC:2"])
def test_parse_passes_symbol_or_id_through_to_the_engine_mapper(tmp_path, gene):
    ep = _episode("P04", P04_Q)
    txt = json.dumps({"answers": [{"query_id": "q01", "genes": [{"gene": gene, "delta": -0.5}]},
                                  {"query_id": "q02", "ranked": [{"gene": gene, "sign": -1}]}]})
    sub, specs, rep = parse(txt, ep)
    assert rep.status == "ok" and sub is not None
    assert [(s["name"], s["genes"], s["values"]) for s in specs] == [("delta_profile", [gene], [-0.5]),
                                                                       ("ranked_genes", [gene], [-1.0])]
