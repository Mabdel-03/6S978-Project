"""I02 design helpers (tasks/signatures.py): deterministic gene buckets, option strings, prefix shortcut rule, signature
selection on the UNCLIPPED t with excluded genes never shown, the corrupted control (same displayed genes, values
permuted), and the leave-one-gene-out sufficiency score on separable synthetic classes."""

from __future__ import annotations

import numpy as np

from perturb_eval.tasks import signatures as sg


def _cfg():
    return sg.load_cfg()


def test_buckets_are_deterministic_and_roughly_balanced():
    cfg = _cfg()
    ids = [f"HGNC:{i}" for i in range(1, 4001)]
    b = [sg.gene_bucket(cfg, h) for h in ids]
    assert b == [sg.gene_bucket(cfg, h) for h in ids]
    assert 0.45 < b.count("design") / len(b) < 0.55
    p = [sg.eval_partition(cfg, h) for h in ids]
    assert 0.25 < p.count("dev") / len(p) < 0.35


def test_option_name_and_prefix_rule():
    assert sg.option_name("Aminoacyl tRNA synthetases, Class II") == "Aminoacyl tRNA synthetases Class II"
    assert sg.prefix_shortcut("PSMD6", "PSM") and not sg.prefix_shortcut("ATF6", "PSM")
    assert not sg.prefix_shortcut("MED12", "NULL") and not sg.prefix_shortcut("MED12", "")


def _asset(n=60, seed=0):
    rng = np.random.default_rng(seed)
    genes = np.array([f"HGNC:{i}" for i in range(1, n + 1)])
    delta = rng.normal(0, 0.3, n).astype(np.float32)
    delta[0], delta[1] = -2.0, 3.0  # huge effects on genes 1 and 2
    se = np.full(n, 0.01, np.float32)
    elig = np.ones(n, bool)
    ctrl = {"hgnc_ids": genes, "mean_log1p_tp10k": rng.uniform(0, 3, n).astype(np.float32)}
    return {"genes": genes, "delta": delta, "se": se, "eligible": elig}, ctrl


def test_signature_uses_unclipped_t_and_hides_excluded_genes():
    cfg = _cfg()
    a, ctrl = _asset()
    sig = sg._signature(a, ctrl, {"HGNC:2"}, cfg, "salt")
    assert sig["down"][0][0] == "HGNC:1" and abs(sig["down"][0][2] + 200.0) < 1e-3  # unclipped, first by t
    shown = [g for g, _, _ in sig["down"] + sig["up"] + sig["background"]]
    assert "HGNC:2" not in shown and len(set(shown)) == len(shown)
    ts = [t for _, _, t in sig["down"]]
    assert ts == sorted(ts)
    assert all(abs(t) < cfg["signature"]["background_t_max"] for _, _, t in sig["background"])
    assert sig == sg._signature(a, ctrl, {"HGNC:2"}, cfg, "salt")  # deterministic


def test_corrupted_keeps_displayed_genes_and_value_multiset():
    cfg = _cfg()
    a, ctrl = _asset(seed=1)
    sig = sg._signature(a, ctrl, set(), cfg, "salt")
    bad = sg._permute(sig, "salt")
    rows = sig["down"] + sig["up"] + sig["background"]
    brows = bad["down"] + bad["up"]
    assert sorted(g for g, _, _ in brows) == sorted(g for g, _, _ in rows)  # same displayed genes
    assert sorted(round(d, 6) for _, d, _ in rows if d != 0) == sorted(round(d, 6) for _, d, _ in brows if d != 0)
    assert bad != sig


def test_logo_auroc_separates_synthetic_classes():
    cfg = _cfg()
    rng = np.random.default_rng(2)
    proto = {"A": rng.normal(0, 3, 200), "B": rng.normal(0, 3, 200)}
    rows = [{"fid": c, "gene": f"{c}{k}", "ctx": "x", "t": proto[c] + rng.normal(0, 1, 200)}
            for c in "AB" for k in range(6)]
    sc = sg.logo_auroc(rows, ["A", "B"], cfg)
    assert sc["A"]["auroc"] == 1.0 and sc["B"]["auroc"] == 1.0 and sc["A"]["n_pos"] == 6
