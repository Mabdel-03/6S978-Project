"""G5 text protocol, program readouts (M01/M02/P05): the chat renderer must show the measured inputs of program
episodes. Support arms get the EXACT program activity change (mean over all members of delta_g / control sd_g, the
label pipeline's definition, linear in arm means), members are listed by control expression (capped), ineligible
members are n/a, and gene-readout episodes render exactly as before."""

from __future__ import annotations

import json
import re

import numpy as np

from perturb_eval.models import prompting
from perturb_eval.models.prompting import PublicAssets, render
from perturb_eval.schemas.base import SCHEMA_VERSION
from perturb_eval.schemas.episode import Episode

G = [f"HGNC:{i}" for i in range(1, 81)]  # 80 genes; P1 = first 70 (over the member cap), P2 = 70..79


def _assets(tmp_path):
    rng = np.random.default_rng(0)
    mu = rng.uniform(0, 3, len(G)).astype(np.float32)
    sd = rng.uniform(0.2, 1.0, len(G)).astype(np.float32)
    delta = rng.normal(0, 0.3, len(G)).astype(np.float32)
    elig = np.ones(len(G), bool)
    elig[71] = False
    idx = {}
    np.savez(tmp_path / "prog.npz", hgnc_ids=np.array(G), control_mean_log1p_tp10k=mu, control_sd_log1p_tp10k=sd,
             program_names=np.array(["P1", "P2"]), member_ptr=np.array([0, 70, 80], np.int64),
             member_idx=np.arange(80, dtype=np.int64), eps_prog=np.float64(0.05))
    np.savez(tmp_path / "ctrl.npz", hgnc_ids=np.array(G), symbols=np.array([f"S{i}" for i in range(1, 81)]),
             mean_log1p_tp10k=mu, mean_tp10k=np.expm1(mu), detection=np.full(len(G), 0.5, np.float32),
             n_cells=np.int64(100))
    np.savez(tmp_path / "sup.npz", genes=np.array(G), delta=delta, se=np.full(len(G), 0.01, np.float32),
             eligible=elig, n_cells=np.int64(50))
    for h, f in (("prog-x", "prog.npz"), ("ctrl-x", "ctrl.npz"), ("sup-x", "sup.npz")):
        idx[h] = {"path": f}
    (tmp_path / "index.json").write_text(json.dumps(idx))
    return PublicAssets(tmp_path), mu, sd, delta


def _episode(readouts):
    qs = [{"query_id": f"q{i + 1:02d}", "condition_id": "i1", "readout": r, "prediction_kind": "direction3",
           "classes": ["up", "down", "equivalent_mean"], "reference_frame": "matched_control",
           "effect_scale": "program_activation" if r["kind"] == "program" else "mean_log1p_tp10k_delta",
           "equivalence_margin": 0.05} for i, r in enumerate(readouts)]
    sha = "0" * 64
    ep = {"schema_version": SCHEMA_VERSION, "episode_id": "pe-test", "parent_episode_id": "pe-parent",
          "task_family": "M01", "track": "mechanism", "information_regime": "closed",
          "context": {"species": "human", "cell_line": "K562"},
          "interventions": [{"intervention_id": "i1", "kind": "crispri", "targets": ["HGNC:5"]}],
          "baseline_inputs": [
              {"kind": "profile", "handle": "ctrl-x", "representation": "matched_control_pseudobulk_mean_log1p_tp10k",
               "effect_scale": "mean_log1p_tp10k", "n_cells": 100, "sha256": sha, "gene_universe_sha256": sha,
               "missingness": "absent"},
              {"kind": "program_definition", "handle": "prog-x", "representation": "program_members_and_control_standardizer",
               "effect_scale": "program_activation", "n_cells": 100, "sha256": sha, "gene_universe_sha256": sha,
               "missingness": "excluded"}],
          "evidence": [{"evidence_id": "genes", "kind": "gene_annotation", "text": "HGNC:5=GENE5.", "source": "HGNC"}],
          "support_observations": [{"observation_id": "s1", "handle": "sup-x", "n_cells": 50, "sha256": sha,
                                    "effect_scale": "mean_log1p_tp10k_delta", "reference_frame": "matched_control",
                                    "interventions": [{"intervention_id": "s1i", "kind": "crispri",
                                                       "targets": ["HGNC:7"]}]}],
          "queries": qs, "prompt_version": "v1", "question": "Predict.",
          "output_contract": {"schema_version": SCHEMA_VERSION, "max_claims": 0, "max_json_bytes": 1 << 20,
                              "claims_required": False}}
    return Episode.model_validate(ep)


def test_program_support_activity_is_exact_and_members_capped(tmp_path):
    A, mu, sd, delta = _assets(tmp_path)
    u = render(_episode([{"kind": "program", "id": "P1"}, {"kind": "program", "id": "P2"}]), A)[1]["content"]
    m = re.search(r"Program activity change versus matched control \(same scale as the query margins\): "
                  r"P1 ([-+0-9.]+); P2 ([-+0-9.]+)\.", u)
    assert m
    for j, (lo, hi) in enumerate(((0, 70), (70, 80))):
        exact = float(np.mean(delta[lo:hi].astype(np.float64) / sd[lo:hi].astype(np.float64)))
        assert abs(float(m.group(j + 1)) - exact) <= 5e-5
    sup = u.split("Supplied measured support:")[1]
    p1 = next(ln for ln in sup.splitlines() if ln.startswith("  P1 (top 60 of 70"))  # support member line
    assert p1.count("(0.010)") == 60  # capped at MEMBER_CAP
    order = sorted(range(70), key=lambda i: (-float(mu[i]), G[i]))[:prompting.MEMBER_CAP]
    assert [t.split()[0] for t in p1.split(": ", 1)[1].split(", ")] == [("GENE5" if i == 4 else f"S{i + 1}") for i in order]  # episode annotation wins
    assert "S72 n/a" in u  # ineligible member (index 71) of P2
    base = u.split("Baseline measurements:")[1].split("Supplied measured support:")[0]
    assert "  P2: " in base and "(50%)" in base and "activity is the mean over its measured members" in base


def test_gene_readout_episode_unchanged_by_program_path(tmp_path):
    A, mu, sd, delta = _assets(tmp_path)
    u = render(_episode([{"kind": "gene", "id": "HGNC:3"}]), A)[1]["content"]
    assert "GENE5" in u and "Program activity change" not in u
    assert f"HGNC:3 {float(delta[2]):+.3f} (s.e. 0.010)" in u  # the gene-readout support format
    assert "per query gene" in u


def test_gene_annotation_listed_only_when_claims_allowed(tmp_path):
    A, *_ = _assets(tmp_path)
    ep = _episode([{"kind": "program", "id": "P1"}])
    assert "[genes]" not in render(ep, A)[1]["content"]
    ep2 = Episode.model_validate({**ep.model_dump(mode="json"),
                                  "output_contract": {**ep.output_contract.model_dump(mode="json"), "max_claims": 3}})
    assert "[genes] HGNC:5=GENE5." in render(ep2, A)[1]["content"]
