"""G5 CellGemma native protocol (hermetic; a tiny synthetic decoder written as safetensors).

The numpy decoder must equal an independent scalar re-implementation of the model card's ``ExpressionDecoder``
(BatchNorm(eval) -> Linear/ReLU stack -> ELU-like transform); top-genes order is value-descending with ties by decoder
order; the output parser keeps first places and counts unknown/repeat/other tokens; the pseudocell is the control
mean restricted to the universe and rescaled to the target sum; perturbation text follows the card (KG sentence,
combination entries, drug name + concentration in uM) and flags CRISPRa / missing SMILES; reconstruction leaves
unlisted genes at baseline; dose-shape probabilities from per-dose probabilities sum to one.
"""

from __future__ import annotations

import json
import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from perturb_eval.models import cellgemma as cg


def _write_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for k, a in sorted(tensors.items()):
        b = np.ascontiguousarray(a, "<f4").tobytes()
        header[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


@pytest.fixture()
def snap(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "decoders" / "toy"
    d.mkdir(parents=True)
    genes = ["g0", "G1", "G2", "G3", "G4", "G5"]
    (d / "mean_delta_global.json").write_text(json.dumps({g: v for g, v in zip(genes, [0.1, -0.2, 0.0, 0.5, -1.0, 0.0])}))
    (d / "config.json").write_text(json.dumps({"input_dim": 12, "hidden_dims": [4, 4]}))
    t = {"bn0.weight": rng.normal(1, 0.1, 13), "bn0.bias": rng.normal(0, 0.1, 13),
         "bn0.running_mean": rng.normal(0, 1, 13), "bn0.running_var": rng.uniform(0.5, 2, 13),
         "bn0.num_batches_tracked": np.array([7.0]),
         "mlp.1.weight": rng.normal(0, 0.5, (4, 13)), "mlp.1.bias": rng.normal(0, 0.1, 4),
         "mlp.3.weight": rng.normal(0, 0.5, (4, 4)), "mlp.3.bias": rng.normal(0, 0.1, 4),
         "mlp.5.weight": rng.normal(0, 0.5, (1, 4)), "mlp.5.bias": np.array([0.05])}
    _write_safetensors(d / "model.safetensors", t)
    (tmp_path / "kg_sentences.json").write_text(json.dumps({"G1": "G1 is a kinase.", "TP53": "TP53 is a TF."}))
    return tmp_path, {k: np.asarray(v, np.float32).astype(np.float64) for k, v in t.items()}


def _card_decoder(w, feats, ctrl):
    """Scalar transcription of the card's ExpressionDecoder.forward (eval mode)."""
    x = list(feats) + [ctrl]
    x = [(v - m) / math.sqrt(var + 1e-5) * g + b for v, m, var, g, b in
         zip(x, w["bn0.running_mean"], w["bn0.running_var"], w["bn0.weight"], w["bn0.bias"])]
    for i, name in enumerate(("mlp.1", "mlp.3", "mlp.5")):
        W, b = w[f"{name}.weight"], w[f"{name}.bias"]
        x = [sum(W[r][c] * x[c] for c in range(len(x))) + b[r] for r in range(len(b))]
        if i < 2:
            x = [max(0.0, v) for v in x]
    x = x[0]
    eps = 1e-6
    ctrl_safe = ctrl - (eps if x >= 0 else -eps)
    neg = ctrl_safe * (math.exp(min(x / ctrl_safe, 88.0)) - 1.0)
    return (x if x > 0 else neg) + eps


def test_decoder_matches_card_and_reconstruction(snap):
    root, w = snap
    dec = cg.Decoder.load(root, "toy")
    assert dec.genes == ["G0", "G1", "G2", "G3", "G4", "G5"] and dec.target_sum is None
    rng = np.random.default_rng(1)
    feats = np.array([[rng.integers(0, 2), rng.integers(0, 50), 7, 3, *cg.TASK_ONE_HOT] for _ in range(40)], float)
    ctrl = rng.uniform(0.01, 3, 40)
    got = dec.delta(feats, ctrl)
    want = [_card_decoder(w, f, c) for f, c in zip(feats, ctrl)]
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)
    ctrl_v = np.array([0.0, 1.0, 2.0, 0.5, 3.0, 0.0])
    base = cg.baseline(ctrl_v, dec)
    np.testing.assert_allclose(base, np.maximum(0, ctrl_v + dec.mean_delta))
    p = cg.parse_output("+G3 -G1 +g3 +NOTAGENE word -G4", dec)
    assert p.up == ["G3"] and p.down == ["G1", "G4"] and (p.n_unknown, p.n_repeats, p.n_other) == (1, 1, 1)
    assert p.ranked == [("G3", 1), ("G1", -1), ("G4", -1)]
    assert p.card_up == ["G3", "G3"] and p.card_down == ["G1", "G4"]  # the card keeps repeats
    d = cg.reconstruct(p, ctrl_v, base, dec)
    unlisted = [0, 2, 5]
    np.testing.assert_allclose(d[unlisted], (base - ctrl_v)[unlisted])  # baseline elsewhere
    f_g1 = [0.0, 0.0, 2.0, 2.0, *cg.TASK_ONE_HOT]  # first down gene: is_up 0, rank 0, |up| 2 (repeat), |down| 2
    assert d[1] == pytest.approx(base[1] + _card_decoder(w, f_g1, base[1]) - ctrl_v[1], abs=1e-10)
    f_g3_last = [1.0, 1.0, 2.0, 2.0, *cg.TASK_ONE_HOT]  # repeated gene: the card's LAST row wins
    assert d[3] == pytest.approx(base[3] + _card_decoder(w, f_g3_last, base[3]) - ctrl_v[3], abs=1e-10)


def test_top_genes_ties_and_pseudocell(snap):
    root, _ = snap
    dec = cg.Decoder.load(root, "toy")
    v = np.array([1.0, 2.0, 1.0, 0.0, 2.0, -1.0])
    assert cg.top_genes(v, dec) == "G1 G4 G0 G2"  # value desc, ties by decoder order, >0 only
    assert cg.top_genes(v, dec, k=2) == "G1 G4"
    x, cov = cg.pseudocell(dec, ["G1", "G2", "OTHER", "g0"], np.array([10.0, 30.0, 100.0, 60.0]), 1000.0)
    np.testing.assert_allclose(np.expm1(x).sum(), 1000.0)  # rescaled over the universe only
    np.testing.assert_allclose(np.expm1(x)[[0, 1, 2]], [600.0, 100.0, 300.0])
    assert cov == {"universe": 6, "measured_in_universe": 3}
    pr = cg.build_prompt("Gene knockdown: X", x, cg.baseline(x, dec), dec)
    assert pr.startswith("<bos><|turn>user\n" + cg.PREAMBLE) and pr.endswith("Target: <turn|>\n<|turn>model\n")
    assert "\n\nSource: G0 G2 G1\n\nMean Global prediction: " in pr


def test_perturbation_text(snap):
    root, _ = snap
    kg = cg.load_kg(root)
    I = lambda **k: SimpleNamespace(**{"dose": None, "compound": None, **k})  # noqa: E731
    t, n = cg.perturbation_text([I(kind=SimpleNamespace(value="crispri"), targets=["HGNC:1", "HGNC:2"])], kg,
                                {"HGNC:1": "G1", "HGNC:2": "ZZZ"})
    assert t == "Gene knockdown: G1 is a kinase.\nGene knockdown: ZZZ" and n["missing_kg"] == ["ZZZ"]
    t, n = cg.perturbation_text([I(kind=SimpleNamespace(value="crispra"), targets=["HGNC:9"])], kg, {"HGNC:9": "tp53"})
    assert t == "Gene activation: TP53 is a TF." and n["crispra_undocumented_prefix"]
    drug = I(kind=SimpleNamespace(value="chemical"), targets=["Dex"], dose=SimpleNamespace(value=100.0, unit="nM"),
             compound=SimpleNamespace(name="Dexamethasone", smiles=None))
    t, n = cg.perturbation_text([drug], kg, {})
    assert t == "Drug name: Dexamethasone\nConcentration: 0.1 uM" and n["smiles_omitted"]


def test_dose_shape_probabilities_sum_to_one():
    import itertools

    from perturb_eval.data.dose import dose_shape

    rng = np.random.default_rng(3)
    pr = rng.dirichlet(np.ones(3), size=4)
    tot = {}
    for seq in itertools.product(range(3), repeat=4):
        s = dose_shape([["up", "down", "equivalent_mean"][k] for k in seq])
        tot[s] = tot.get(s, 0.0) + float(np.prod([pr[i][k] for i, k in enumerate(seq)]))
    assert set(tot) == {"flat", "monotone_increasing", "monotone_decreasing", "nonmonotone"}
    assert sum(tot.values()) == pytest.approx(1.0)


def test_calibration_fit_recovers_monotone_map():
    from perturb_eval.models.calibration import Calibrator, features, fit_multinomial

    rng = np.random.default_rng(4)
    v = rng.normal(0, 0.3, 4000)
    y = np.where(v > 0.1, 0, np.where(v < -0.1, 1, 2))
    flip = rng.random(4000) < 0.1
    y[flip] = rng.integers(0, 3, flip.sum())
    X = features("direction3", v, np.zeros_like(v), 0.1)
    W, b, mu, sd = fit_multinomial(X, y, 3)
    cal = Calibrator({"direction3": {"classes": ["up", "down", "equivalent_mean"], "W": W.tolist(), "b": b.tolist(),
                                     "mu": mu.tolist(), "sd": sd.tolist()}})
    P = cal.proba("direction3", features("direction3", [0.5, -0.5, 0.0], [0, 0, 0], 0.1))
    assert P.argmax(1).tolist() == [0, 1, 2] and np.allclose(P.sum(1), 1)
    assert Calibrator.from_json(cal.to_json()).sha256() == cal.sha256()


def test_parity_similarity_and_bootstrap(snap):
    from perturb_eval.models.cellgemma_parity import _boot_ci, similarity

    root, _ = snap
    dec = cg.Decoder.load(root, "toy")
    ctrl = np.array([0.5, 1.0, 2.0, 0.5, 3.0, 0.1])
    base = cg.baseline(ctrl, dec)
    pa, pb = cg.parse_output("+G1 -G2 +G3", dec), cg.parse_output("+G1 +G2 -G4", dec)
    da, db = cg.reconstruct(pa, ctrl, base, dec), cg.reconstruct(pb, ctrl, base, dec)
    s = similarity(pa, pb, da, db, base - ctrl, dec.order)
    assert s["signed_jaccard"] == pytest.approx(1 / 5)  # {(G1,+)} of {(G1,+),(G2,-),(G3,+),(G2,+),(G4,-)}
    assert s["up_jaccard"] == pytest.approx(1 / 3) and s["down_jaccard"] == 0.0
    assert s["sign_agreement_shared"] == pytest.approx(1 / 2)  # G1 agrees, G2 flips
    same = similarity(pa, pa, da, da, base - ctrl, dec.order)
    assert same["signed_jaccard"] == 1.0 and same["residual_pearson"] == pytest.approx(1.0)
    m, lo, hi = _boot_ci(np.array([0.0, 0.1, -0.1, 0.05]), 500, 0, 0.95)
    assert lo <= m <= hi
