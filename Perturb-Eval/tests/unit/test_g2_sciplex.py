"""sci-Plex-style chemical source: compound x dose constructs, species filter, plate-matched vehicle controls."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
import scipy.sparse as sp

from perturb_eval.data.build import construct_table, load_field_maps, map_features
from perturb_eval.data.csr_store import CSRStore, build_store
from perturb_eval.data.effects import LabelPolicy
from perturb_eval.data.importers.geo10x import _frame
from perturb_eval.data.outcomes import Outcomes, compute_context

IDS = ["ENSG00000118217", "ENSG00000178607", "ENSG00000105610", "ENSG00000105879", "ENSMUSG00000000001",
       "ENSG00000100219"]
SYM = ["ATF6", "ERN1", "KLF1", "CBLL1", "Atf6", "XBP1"]


def _write(path, rng):
    mu = 20 * np.array([4.0, 3.0, 2.0, 2.0, 0.01, 6.0])
    rows, obs = [], {k: [] for k in ("cell_line", "time", "perturbation", "dose_value", "dose_unit", "plate", "well",
                                     "replicate")}

    def add(n, cl, pert, dose, plate, well, rep, mult=None):
        lam = mu.copy()
        if plate == "plate2":
            lam[3] *= 3.0  # plate batch effect on CBLL1 for EVERY cell of plate2 (vehicle and treated)
        for j, f in (mult or {}).items():
            lam[j] *= f
        rows.append(rng.poisson(lam, size=(n, 6)))
        for k, v in zip(obs, (cl, 24.0, pert, dose, "nM", plate, well, rep)):
            obs[k] += [v] * n

    for plate, rep in (("plate1", "rep1"), ("plate2", "rep2"), ("plate3", "rep1"), ("plate4", "rep2")):
        add(80, "A549", "control", 0.0, plate, "A1", rep)
    # DrugA on plates 1+2 (KLF1 up 4x at 1000 nM); DrugB on plates 3+4; unassigned cells (NaN cell line) dropped
    for plate, rep in (("plate1", "rep1"), ("plate2", "rep2")):
        add(60, "A549", "DrugA ", 1000.0, plate, "B2", rep, {2: 4.0})
        add(60, "A549", "DrugA ", 10.0, plate, "B3", rep)
    for plate, rep in (("plate3", "rep1"), ("plate4", "rep2")):
        add(60, "A549", "DrugB", 1000.0, plate, "C2", rep)
    X = np.concatenate(rows).astype(np.int64)
    n = X.shape[0]
    X = np.concatenate([X, rng.poisson(mu, size=(20, 6))])
    for k in obs:
        obs[k] += [np.nan if k in ("time", "dose_value") else None] * 20
    obs["cell_line"] = np.array(obs["cell_line"], dtype=object)
    perm = rng.permutation(X.shape[0])
    X = X[perm]
    obs = {k: np.asarray(v, dtype=object if k not in ("time", "dose_value") else float)[perm] for k, v in obs.items()}
    obs["ncounts"] = X.sum(1).astype(np.int64)
    M = sp.csr_matrix(X)
    with h5py.File(path, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["encoding-version"] = "0.1.0"
        g = f.create_group("X")
        g.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": np.array(M.shape)})
        g.create_dataset("data", data=M.data)
        g.create_dataset("indices", data=M.indices.astype(np.int32))
        g.create_dataset("indptr", data=M.indptr.astype(np.int64))
        _frame(f, "obs", "_index", [f"c{i}" for i in range(X.shape[0])], obs)
        _frame(f, "var", "gene_symbol", SYM, {"ensembl_id": np.array(IDS, dtype=object)})
    return n


@pytest.fixture()
def sciplex(tmp_path, hgnc_mini):
    n = _write(tmp_path / "s.h5ad", np.random.default_rng(5))
    fmt = load_field_maps()["formats"]["scperturb_sciplex3"]
    build_store(tmp_path / "s.h5ad", tmp_path / "st", source_id="DX", source_sha256="b" * 64,
                sort_cols=list(fmt["sort_cols"]), scratch_root=tmp_path / "scr", cell_filters=fmt["cell_filters"])
    st = CSRStore(tmp_path / "st")
    f = map_features(st.var, fmt, hgnc_mini, st.manifest["var_index"])
    c = construct_table(st, fmt, {"screen": "sciplex3"}, "DX", "s.h5ad", hgnc_mini, f)
    return st, f, c, fmt, n


def test_species_filter_constructs_and_plate_groups(sciplex):
    st, f, c, fmt, n = sciplex
    assert st.n == n  # unassigned cells filtered
    mouse = f[f.source_id.str.startswith("ENSMUSG")]
    assert not mouse.in_mapped_universe.any() and (mouse.how == "non_target_species").all()
    tr = c[~c.is_control].set_index("construct")
    assert set(tr.index) == {"DrugA |1000.0", "DrugA |10.0", "DrugB|1000.0"}
    assert tr.loc["DrugA |1000.0", "intervention_key"] == "chemical:compound:DrugA@1000nM"
    assert tr.loc["DrugA |1000.0", "control_group"] == "plate1+plate2"
    assert tr.loc["DrugB|1000.0", "matched_control_cells"] == 160 and tr.loc["DrugA |10.0", "n_wells"] == 2
    assert c[c.is_control].n_cells.sum() == 320 and tr.qc_pass.all()


def test_plate_matched_control_removes_plate_batch_effect(sciplex, tmp_path):
    st, f, c, fmt, _ = sciplex
    ctx = c.context_key.iloc[0]
    rep = compute_context(st, c, f, fmt, LabelPolicy(bootstrap_draws=200), tmp_path / "o.npz", source_id="DX",
                          context_key=ctx)
    o = Outcomes(tmp_path / "o.npz")
    assert rep["n_control_groups"] == 2 and set(o.control_groups) == {"plate1+plate2", "plate3+plate4"}
    pos = o.pos
    hi = o.row[c.loc[c.construct == "DrugA |1000.0", "condition_id"].item()]
    lo = o.row[c.loc[c.construct == "DrugA |10.0", "condition_id"].item()]
    assert o.delta[hi, pos["HGNC:6"]] > 0.5  # KLF1 up at 1000 nM
    assert abs(o.delta[lo, pos["HGNC:6"]]) < 4 * o.se_raw[lo, pos["HGNC:6"]]  # null arm: within noise
    # CBLL1 plate effect (plate2 x3 for every cell): DrugA sits on plates 1+2 and its matched pool is plates 1+2, so
    # the matched delta is null; the pooled control (plates 1-4) mixes in unshifted plates 3+4 and is biased up.
    z = np.load(tmp_path / "o.npz")
    assert z["m0_group"].shape[0] == 2
    j = pos["HGNC:5"]
    assert abs(o.delta[lo, j]) < 4 * o.se_raw[lo, j]
    assert z["delta_pooled_control"][lo, j] > 0.2 and z["delta_pooled_control"][lo, j] > 4 * o.se_raw[lo, j]


def test_panel_intervals_reproduce_stored_se_under_plate_matching(sciplex, tmp_path):
    from perturb_eval.data.effects import ControlDraws, panel_intervals
    from perturb_eval.data.outcomes import UniverseProjector, control_context, universe, z_rows

    st, f, c, fmt, _ = sciplex
    ctx = c.context_key.iloc[0]
    pol = LabelPolicy(bootstrap_draws=200)
    compute_context(st, c, f, fmt, pol, tmp_path / "o.npz", source_id="DX", context_key=ctx)
    o = Outcomes(tmp_path / "o.npz")
    r = c[c.construct == "DrugB|1000.0"].iloc[0]
    grp = r.control_group
    ids, cols = universe(f)
    proj = UniverseProjector(st.m, cols)
    lib = st.obs["ncounts"].to_numpy(float)
    ctrl_rows = c[c.is_control]
    rows = np.concatenate([np.arange(a, b) for a, b in zip(ctrl_rows.start, ctrl_rows.stop)])
    z0 = np.concatenate([z_rows(st, int(a), int(b), proj, lib) for a, b in zip(ctrl_rows.start, ctrl_rows.stop)])
    keep = np.isin(st.obs["plate"].astype(str).to_numpy()[rows], grp.split("+"))
    ctrl = ControlDraws.build(z0[keep], pol, "DX", control_context(ctx, grp))
    zp = z_rows(st, int(r.start), int(r.stop), proj, lib)
    i = o.row[r.condition_id]
    panel = [o.pos["HGNC:1"], o.pos["HGNC:5"], o.pos["HGNC:6"]]
    from perturb_eval.data.labels import eligible_mask

    # DR-014/DR-055: a plate group supplies the bootstrap, the pooled control decides eligibility
    res = panel_intervals(zp, ctrl, panel, pol, r.condition_id, eligible_base=eligible_mask(o, pol))
    np.testing.assert_allclose(res.se, np.maximum(o.se_raw[i, panel], pol.variance_floor), rtol=1e-4)
    np.testing.assert_allclose(res.delta, o.delta[i, panel], atol=1e-5)
