"""Adapted C2S (DR-024), hermetic: example construction, leakage machine check, prompt protocol, export, lock.

* examples are a pure function of (salt, profile, node, resample) and the cells: same inputs -> same draws, records
  and canonical SHA-256; a different resample draws different cells; the list hash ignores order and sees any change;
* the control/target sentence arithmetic is the public control asset's (mean of expm1(float64 z) cast to float32,
  then the engine's ``control_sentence``);
* the prompt is ``TEMPLATE_T10`` verbatim (the literal string the C2S engine sends); the phrase is the engine's;
* the leakage check passes a clean selection and FAILS when a test arm, a held-out target component (readthrough), a
  held-out material lineage, or a dev/train target overlap is injected; the read check fails on a read inside a
  held-out condition, a treated read outside the selected arms and a control read outside the control constructs;
* response tokens stay within the inference budget ``c2s.max_new_tokens`` (whole trailing genes dropped, EOS kept);
* the export check accepts parent-identical tensor names/shapes/dtype and rejects anything else, and a local-path lock
  written with ``models.resolve.lock_snapshot`` verifies with ``models.manifest.verify_snapshot`` (no manifest change);
* the training config's systems equal the registry's adapted systems (parent, split profile).
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
import yaml

from perturb_eval.models import c2s
from perturb_eval.paths import CONFIG_DIR
from perturb_eval.training import examples as ex
from perturb_eval.training.config import load_config
from perturb_eval.training.leakage import ReadLedger, check_reads, check_selection, write_incident
from perturb_eval.training.select import ArmRef, Selection

SALT = "test-salt"


def _arm(node: str, targets=("HGNC:1",), start=0, stop=50, modality="crispri", sym="AAA", **kw) -> ArmRef:
    base = dict(node=node, source_id="D02", stem="store", context_key="cell_line=K562", construct=f"c-{node}",
                condition_id=f"cond-{node}", start=start, stop=stop, n_cells=stop - start, control_group="",
                intervention_key=f"k-{node}", modality=modality, targets=tuple(targets), cell_line="K562",
                target_symbol_src=sym)
    base.update(kw)
    return ArmRef(**base)


def _cells(n: int, g: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.poisson(rng.gamma(0.5, 2.0, size=g), size=(n, g)).astype(np.float64)
    lib = np.maximum(x.sum(1, keepdims=True), 1.0)
    return np.log1p(1e4 * x / lib).astype(np.float32)


# ------------------------------------------------------------------------------------------------ examples

def test_examples_are_deterministic_and_hash_canonical():
    symbols = [f"G{i}" for i in range(400)]
    ctrl, arm_z = _cells(300, 400, 1), _cells(40, 400, 2)
    a = _arm("cond:D02:store:abcd1234:k-x", targets=("HGNC:2", "HGNC:1"))

    def build(resample: int) -> dict:
        rng, seed = ex.rng_for(SALT, "G02", a.node, resample)
        ci, pi = ex.draw_subsets(rng, len(ctrl), arm_z.shape[0], 200, 0.8)
        assert len(ci) == 200 and len(pi) == 32 and np.all(np.diff(ci) > 0) and np.all(np.diff(pi) > 0)
        cs = ex.sentence(symbols, ex.pseudobulk_mean_tp10k(ctrl[ci]), 100)
        ts = ex.sentence(symbols, ex.pseudobulk_mean_tp10k(arm_z[pi]), 100)
        return ex.make_record("G02", "train", a, resample, seed, "CRISPRi knockdown of AAA and BBB", cs, ts,
                              len(ctrl), len(ci), len(pi), "handle")

    r0, r0b, r1 = build(0), build(0), build(1)
    assert r0 == r0b
    assert r0["seed"] != r1["seed"] and r0["control_genes"] != r1["control_genes"]
    assert r0["example_id"] == ex.example_id("G02", a.node, 0, "train") != r1["example_id"]
    h = ex.examples_sha256([r0, r1])
    assert h == ex.examples_sha256([r1, r0])  # canonical order
    bad = dict(r1, target_genes=r1["target_genes"].replace("G", "H", 1))
    assert ex.examples_sha256([r0, bad]) != h
    # pool of fewer cells than requested: every cell, no draw
    rng, _ = ex.rng_for(SALT, "G02", a.node, 0)
    ci, pi = ex.draw_subsets(rng, 50, 1, 200, 0.8)
    assert list(ci) == list(range(50)) and list(pi) == [0]


def test_sentence_arithmetic_is_the_public_asset_rule():
    z = _cells(64, 50, 3)
    m = ex.pseudobulk_mean_tp10k(z)
    assert m.dtype == np.float32
    assert np.array_equal(m, np.expm1(z.astype(np.float64)).mean(0).astype(np.float32))
    syms = [f"g{i}" for i in range(50)]
    assert ex.sentence(syms, m, 20) == c2s.control_sentence(syms, c2s.log1p_values(m), 20)
    assert all(s == s.upper() for s in ex.sentence(syms, m, 20))


def test_prompt_is_template_t10_verbatim_and_phrase_is_the_engines():
    rec = {"phrase": "CRISPRi knockdown of MYC", "control_genes": "C A B"}
    assert ex.prompt_of(rec) == c2s.TEMPLATE_T10.format(num_genes=3, perturbation="CRISPRi knockdown of MYC",
                                                        control_cell_sentence="C A B")
    assert ex.prompt_of(rec) == ("Given the following cell sentence of 3 expressed genes representing a cell's basal "
                                 "state, predict the cell sentence after applying the perturbation: CRISPRi knockdown "
                                 "of MYC.\nControl cell sentence: C A B.\n\nPerturbed cell sentence:")
    assert ex.response_of(["X", "Y"]) == "X Y."
    sym = {"HGNC:1": "myc", "HGNC:2": "MAX"}.get
    assert ex.phrase_for(_arm("n", targets=("HGNC:2", "HGNC:1")), sym) == "CRISPRi knockdown of MYC and MAX"
    assert ex.phrase_for(_arm("n", modality="crispra", targets=("HGNC:1",)), sym) == "CRISPRa activation of MYC"
    drug = _arm("n", modality="chemical", targets=(), compound_id="CHEM:Belinostat", dose_value=1000.0)
    assert ex.phrase_for(drug, sym) == "Belinostat at 1000 nM"
    assert ex.phrase_for(_arm("n", modality="mixed"), sym) is None


class _Tok:
    """Word-level fake tokenizer: one id per whitespace word, plus BOS on default calls (as Gemma)."""
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=True):
        ids = [10 + (hash(w) % 1000) for w in text.split()]
        return {"input_ids": ([2] if add_special_tokens else []) + ids}


def test_tokenize_respects_the_inference_budget():
    tok = _Tok()
    genes = [f"G{i}" for i in range(50)]
    rec = {"phrase": "CRISPRi knockdown of A", "control_genes": " ".join(genes[:10]), "target_genes": " ".join(genes)}
    n_prompt = len(tok(ex.prompt_of(rec))["input_ids"])
    t = ex.tokenize_example(tok, rec, 8192)
    budget = c2s.max_new_tokens(10, n_prompt, 8192)
    assert t["budget"] == budget == 72 and not t["skipped"]
    assert t["response_ids"][-1] == tok.eos_token_id and t["response_ids"][0] != 2  # no BOS inside the response
    assert t["genes_kept"] == 50 and t["genes_dropped"] == 0
    small = n_prompt + 30  # context leaves 30 tokens: 29 genes + EOS
    t2 = ex.tokenize_example(tok, rec, small)
    assert t2["budget"] == 30 and len(t2["response_ids"]) <= 30 and t2["genes_kept"] == 29
    assert t2["genes_dropped"] == 21 and t2["response_ids"][-1] == tok.eos_token_id
    t3 = ex.tokenize_example(tok, rec, n_prompt + 10)  # below MIN_NEW_TOKENS: skipped, never silently shortened
    assert t3["skipped"]


# ------------------------------------------------------------------------------------------------ leakage

def _selection(train, dev, test_nodes=(), test_comp=(), lineage=(), extra_assign=None):
    assign = {a.node: "train" for a in train} | {a.node: "dev" for a in dev} | {n: "test" for n in test_nodes}
    assign.update(extra_assign or {})
    held = [_arm(n, targets=("HGNC:99",), start=900, stop=950) for n in test_nodes]
    return Selection(profile="G02", rule="test", assignment=assign, train=list(train), dev=list(dev),
                     test_nodes=set(test_nodes), test_target_components=set(test_comp), test_lineage_nodes=set(lineage),
                     arms_by_node={a.node: [a] for a in [*train, *dev, *held]})


TCOMP = {"HGNC:1": "t1", "HGNC:2": "t2", "HGNC:3": "t3", "HGNC:4": "t3", "HGNC:99": "t99"}.get  # 3/4: readthrough


def test_leakage_check_passes_clean_and_fails_on_an_injected_test_arm():
    tr = [_arm("a", ("HGNC:1",), 0, 50), _arm("b", ("HGNC:2",), 50, 100)]
    dv = [_arm("d", ("HGNC:3",), 100, 150)]
    sel = _selection(tr, dv, test_nodes=["t"], test_comp=["t99"])
    assert check_selection(sel, dv, TCOMP, {}) == []
    # a test node injected into the training arms: partition (L1) and test-node (L2) violations
    sel2 = _selection(tr, dv, test_nodes=["t"], test_comp=["t99"])
    sel2.train = tr + [_arm("t", ("HGNC:99",), 900, 950)]
    v = check_selection(sel2, dv, TCOMP, {})
    assert any(x.startswith("L1") for x in v) and any(x.startswith("L2") for x in v)
    assert any(x.startswith("L3") for x in v)
    # a train arm whose target is a readthrough partner of a held-out target (same component t3): L3
    sel3 = _selection(tr + [_arm("c", ("HGNC:4",), 150, 200)], [], test_nodes=["t"], test_comp=["t3"])
    assert any(x.startswith("L3") and "HGNC:4" in x for x in check_selection(sel3, [], TCOMP, {}))
    # a train arm in the material-lineage component of a held-out node (near replicate): L4
    mcomp = {"a": "m1", "t": "m1"}
    assert any(x.startswith("L4") for x in check_selection(_selection(tr, [], test_nodes=["t"]), [], TCOMP, mcomp))
    # an early-stopping arm sharing a target component with training: L5
    dv5 = [_arm("e", ("HGNC:1",), 200, 250)]
    assert any(x.startswith("L5") for x in check_selection(_selection(tr, dv5), dv5, TCOMP, {}))
    # G00: an unresolved held-out symbol
    sel6 = _selection([_arm("f", ("HGNC:2",), 0, 10, sym="orphan")], [])
    sel6.test_symbols = {"ORPHAN"}
    assert any(x.startswith("L3") for x in check_selection(sel6, [], TCOMP, {}))


def test_read_check_catches_held_out_and_stray_reads(tmp_path):
    tr = [_arm("a", ("HGNC:1",), 0, 50)]
    sel = _selection(tr, [], test_nodes=["t"])
    ctrl = {("D02", "store", "cell_line=K562"): [(1000, 1100)]}
    ok = ReadLedger()
    ok.add_range("D02", "store", "treated", 0, 50)
    ok.add("D02", "store", "control", [1000, 1001, 1002, 1050])
    assert check_reads(ok, sel, tr, ctrl) == []
    bad = ReadLedger()
    bad.add_range("D02", "store", "treated", 910, 920)   # inside the held-out condition
    bad.add_range("D02", "store", "treated", 60, 70)     # outside every selected arm
    bad.add("D02", "store", "control", [5, 6])           # not a control construct
    v = check_reads(bad, sel, tr, ctrl)
    assert any("overlap a held-out" in x for x in v)
    assert any("outside every selected arm" in x for x in v)
    assert any("outside the context's control constructs" in x for x in v)
    # a contiguous control read spanning two ADJACENT control constructs is inside the control rows
    ctrl2 = {("D02", "store", "cell_line=K562"): [(1000, 1003), (1003, 1006)]}
    adj = ReadLedger()
    adj.add("D02", "store", "control", [1001, 1002, 1003, 1004])
    assert check_reads(adj, sel, tr, ctrl2) == []
    gap = {("D02", "store", "cell_line=K562"): [(1000, 1003), (1004, 1006)]}
    assert check_reads(adj, sel, tr, gap)  # ... but not across a gap
    p = write_incident(tmp_path, "G02", v, {"stage": "test"})
    assert p.name.startswith("INCIDENT-") and p.name.endswith("-adapted-c2s.md") and "L6" in p.read_text()


# ------------------------------------------------------------------------------------------------ export / lock

def _fake_safetensors(path, tensors: dict[str, tuple[str, list[int]]]):
    off, hdr = 0, {"__metadata__": {"format": "pt"}}
    for k, (dt, shape) in tensors.items():
        n = int(np.prod(shape)) * {"F32": 4, "BF16": 2}[dt]
        hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * off)


def test_export_check_and_local_lock_verify(tmp_path):
    from perturb_eval.models.manifest import verify_snapshot
    from perturb_eval.models.resolve import lock_snapshot
    from perturb_eval.training.export import check_export, snapshot_tensors

    par, fin = tmp_path / "parent", tmp_path / "final"
    par.mkdir()
    fin.mkdir()
    spec = {"w": ("BF16", [4, 2]), "b": ("BF16", [2])}
    _fake_safetensors(par / "model-00001-of-00002.safetensors", {"w": spec["w"]})
    _fake_safetensors(par / "model-00002-of-00002.safetensors", {"b": spec["b"]})
    for name, body in (("config.json", "{}"), ("tokenizer_config.json", "{\"a\": 1}"),
                       ("model.safetensors.index.json", "{}"), ("trainer_state.json", "{}")):
        (par / name).write_text(body)
    assert snapshot_tensors(par) == {"w": {"dtype": "BF16", "shape": [4, 2]}, "b": {"dtype": "BF16", "shape": [2]}}
    _fake_safetensors(fin / "model.safetensors", spec)
    for name in ("config.json", "tokenizer_config.json"):
        (fin / name).write_bytes((par / name).read_bytes())
    assert check_export(fin, str(par), "bfloat16") == []
    assert check_export(fin, str(par), "float32")  # dtype differs
    (fin / "config.json").write_text("{\"changed\": true}")
    assert any("config.json" in x for x in check_export(fin, str(par), "bfloat16"))
    (fin / "config.json").write_bytes((par / "config.json").read_bytes())
    _fake_safetensors(fin / "model.safetensors", {"w": ("BF16", [4, 3]), "b": spec["b"]})
    assert any("shape" in x for x in check_export(fin, str(par), "bfloat16"))
    _fake_safetensors(fin / "model.safetensors", spec)
    lock = lock_snapshot("c2s_test_adapted", {"repo": "perturb-eval-local/c2s_test_adapted"}, fin)
    assert set(lock["files"]) == {"model.safetensors", "config.json", "tokenizer_config.json"}
    assert all(f["blob"] is None for f in lock["files"].values())
    assert verify_snapshot(lock, full=True) == []
    (fin / "extra.txt").write_text("x")
    assert verify_snapshot(lock)  # an unlocked file is a problem


def test_training_config_matches_registry():
    cfg = load_config()
    reg = yaml.safe_load((CONFIG_DIR / "models" / "systems.yaml").read_text())
    systems = reg.get("systems", reg)
    adapted = {k: v for k, v in systems.items() if isinstance(v, dict) and v.get("regime") == "adapted"}
    assert set(adapted) == set(cfg["systems"])
    for k, v in cfg["systems"].items():
        assert adapted[k]["parent"] == v["parent"] and adapted[k]["split_profile"] == v["profile"]
    assert cfg["data"]["top_genes"] == c2s.TOP_GENES
    assert cfg["recipe"]["micro_batch"] * cfg["recipe"]["grad_accum"] == 8
    assert cfg["recipe"]["learning_rate"] == pytest.approx(1e-5)


def test_trainer_loss_is_response_only_and_aligned():
    """The trainer's loss (input = prompt + response[:-1], logits kept on the response positions) equals the HF
    causal-LM loss with the prompt labels masked (upstream ``tokenize_loss_on_response``). Runs where torch exists
    (env pe-train); skipped in pe-orch."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from types import SimpleNamespace

    from perturb_eval.training.trainer import Trainer

    torch.manual_seed(0)
    cfg = transformers.GPTNeoXConfig(vocab_size=97, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                     intermediate_size=64, max_position_embeddings=128)
    model = transformers.GPTNeoXForCausalLM(cfg).eval()
    stub = SimpleNamespace(torch=torch, model=model, device="cpu")
    p, r = [5, 6, 7, 8, 9, 10], [11, 12, 13, 0]  # response ends with EOS (0)
    ours = Trainer._forward_loss_sum(stub, p, r)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref = model(input_ids=torch.tensor([p + r]), labels=torch.tensor([[-100] * len(p) + r])).loss.float()
    assert float(ours.detach()) / len(r) == pytest.approx(float(ref), rel=2e-2)
    assert Trainer._forward_loss_sum(stub, p, [11, 12, 14, 0]) != ours  # every response token is a label
