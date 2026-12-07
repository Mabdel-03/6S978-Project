"""G5 composite system (cellgemma_plus_qwen3_8b, DR-026): CellGemma's cached Δ̂ as a labeled tool block for Qwen.

* real mode: top increases/decreases over the decoder genes (symbol + HGNC ID via the public control asset), Δ̂ of
  every queried gene (or "outside CellGemma's gene set"), program activity computed exactly like the benchmark's
  definition (mean over covered members of Δ̂_g / control sd_g, coverage stated);
* shuffled mode keeps the magnitudes and destroys gene identity (deterministic per profile key and draw);
* withheld mode keeps the format and carries no CellGemma number; it never touches the cache;
* unavailable conditions state the reason; a supported profile missing from the cache is infrastructure (raised);
* the chat prompt without tool blocks is byte-identical to the plain renderer; the block sits before the queries;
* S-track episodes are unsupported_interface without calling the server;
* manifests: a composite's identity is its two components; the three tool modes have distinct system configs.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest

from perturb_eval.models.composite import TOOL_HEADER, WITHHELD, ToolBlockBuilder, query_conditions, shuffle_seed
from perturb_eval.models.prompting import _symbols, render
from perturb_eval.services.engine import EngineUnavailable
from test_g5_prompting_programs import _assets, _episode  # noqa: E402

DEC_GENES = [f"S{i}" for i in range(1, 61)] + ["XTRA1", "XTRA2"]  # members 61..80 of P2 are outside the decoder


class FakeRT:
    def __init__(self, assets, delta, cached=True, decoder="k562", supported=True):
        self.assets, self.delta, self.cached = assets, delta, cached
        self.decoder, self.supported = decoder, supported
        self.universe = SimpleNamespace(genes=[g.upper() for g in DEC_GENES],
                                        order={g.upper(): i for i, g in enumerate(DEC_GENES)})
        self.profile_calls = 0

    def decoder_for(self, h):
        return self.decoder if h == "ctrl-x" else None

    def spec(self, inters, h, sym):
        if not self.supported:
            return None
        return SimpleNamespace(key="k" * 64, decoder=self.decoder, handle=h)

    def profile(self, spec, draw, audit):
        assert audit is False  # the composite never regenerates CellGemma
        self.profile_calls += 1
        if not self.cached:
            raise EngineUnavailable("profile not in the cache and no CellGemma server configured")
        return SimpleNamespace(delta_dec=self.delta, universe=self.universe, spec=spec,
                               gen={"finish_reason": "stop", "text": "GENE1 GENE2"}), False


def _delta():
    d = np.linspace(-0.5, 0.5, len(DEC_GENES))
    d[4] = 3.0  # S5 largest increase
    d[6] = -2.5  # S7 largest decrease
    return d


def _block(ep, rt, mode="real", draw=0, k=3):
    return ToolBlockBuilder(rt, mode, k, 50).build(ep, _symbols(ep), draw)


def test_real_block_lists_top_genes_queried_values_and_exact_program_activity(tmp_path):
    A, mu, sd, _ = _assets(tmp_path)
    d = _delta()
    ep = _episode([{"kind": "gene", "id": "HGNC:5"}, {"kind": "gene", "id": "HGNC:70"}])
    res = _block(ep, FakeRT(A, d))
    txt = res.blocks[0]
    assert txt.startswith(TOOL_HEADER) and query_conditions(ep) == ["i1"]
    line = txt.splitlines()[1]
    assert line.startswith("- i1 (i1: crispri of GENE5 (HGNC:5)): ")
    assert "largest predicted increases: S5 (HGNC:5) +3.000" in line
    assert "largest predicted decreases: S7 (HGNC:7) -2.500" in line
    assert f"GENE5 {d[4]:+.3f}" in line  # episode annotation symbol for the queried gene
    assert "S70 outside CellGemma's gene set" in line
    assert res.meta["conditions"]["i1"]["status"] == "ok" and res.meta["mode"] == "real"

    ep2 = _episode([{"kind": "program", "id": "P1"}, {"kind": "program", "id": "P2"}])
    t2 = _block(ep2, FakeRT(A, d)).blocks[0]
    # P2's members (S71..S80) are all outside the decoder: stated, never computed
    assert "P2 not available (no member in CellGemma's gene set)" in t2
    m1 = re.search(r"P1 ([-+0-9.]+) \(60 of 70 members\)", t2)
    exact = float(np.mean([d[i] / float(sd[i]) for i in range(60)]))
    assert m1 and abs(float(m1.group(1)) - exact) <= 5e-5


def test_shuffled_keeps_magnitudes_and_withheld_has_no_numbers(tmp_path):
    A, *_ = _assets(tmp_path)
    d = _delta()
    ep = _episode([{"kind": "gene", "id": "HGNC:5"}])
    real = _block(ep, FakeRT(A, d), k=100).blocks[0]
    sh1 = _block(ep, FakeRT(A, d), "shuffled", k=100).blocks[0]
    sh2 = _block(ep, FakeRT(A, d), "shuffled", k=100).blocks[0]
    sh_other_draw = _block(ep, FakeRT(A, d), "shuffled", draw=1, k=100).blocks[0]
    assert sh1 == sh2 and sh1 != real and sh1 != sh_other_draw
    nums = lambda t: sorted(re.findall(r"[-+]\d+\.\d{3}", t.split("queried genes")[0]))  # noqa: E731
    assert nums(sh1) == nums(real)  # same values listed, different genes
    perm = np.random.default_rng(shuffle_seed("k" * 64, 0)).permutation(d.size)
    assert f"GENE5 {d[perm][4]:+.3f}" in sh1
    rt = FakeRT(A, d, cached=False)
    wh = _block(ep, rt, "withheld")
    assert wh.blocks[0].splitlines()[1].endswith(WITHHELD) and not re.search(r"[-+]\d+\.\d{3}", wh.blocks[0])
    assert rt.profile_calls == 0 and wh.meta["conditions"]["i1"] == {"status": "withheld"}


def test_unavailable_reasons_and_cache_miss_is_infrastructure(tmp_path):
    A, *_ = _assets(tmp_path)
    ep = _episode([{"kind": "gene", "id": "HGNC:5"}])
    t = _block(ep, FakeRT(A, _delta(), decoder=None)).blocks[0]
    assert "not available (CellGemma has no decoder for this dataset)." in t
    t = _block(ep, FakeRT(A, _delta(), supported=False)).blocks[0]
    assert "not available (CellGemma's input format cannot express this intervention)." in t
    ep_nb = _episode([{"kind": "gene", "id": "HGNC:5"}]).model_copy(update={"baseline_inputs": []})
    t = _block(ep_nb, FakeRT(A, _delta())).blocks[0]
    assert "not available (no matched-control profile is provided in this task)." in t
    with pytest.raises(EngineUnavailable):
        _block(ep, FakeRT(A, _delta(), cached=False))
    with pytest.raises(ValueError):
        ToolBlockBuilder(FakeRT(A, _delta()), "null", 3, 3)


def test_render_hook_is_inert_without_blocks_and_places_block_before_queries(tmp_path):
    A, *_ = _assets(tmp_path)
    ep = _episode([{"kind": "gene", "id": "HGNC:5"}])
    assert render(ep, A) == render(ep, A, tool_blocks=None) == render(ep, A, tool_blocks=[])
    blk = _block(ep, FakeRT(A, _delta())).blocks
    u = render(ep, A, tool_blocks=blk)[1]["content"]
    assert u.index("Supplied measured support:") < u.index("Tool outputs.") < u.index("Queries (query_id")
    assert u.replace("\n\n" + blk[0], "") == render(ep, A)[1]["content"]


def test_composite_engine_routes_tool_block_and_refuses_synthetic(tmp_path):
    from perturb_eval.services.composite_engine import CompositeEngine

    A, *_ = _assets(tmp_path)
    serving = {"max_model_len": 4096, "max_new_tokens": 512, "sampling": {"temperature": 0.6}, "system_role": "native"}
    comp = {"chat": "qwen3_8b_think", "tool": "cellgemma_e4b", "tool_mode": "real", "top_k": 3, "top_k_profile": 50,
            "draw_map": "same_draw"}
    eng = CompositeEngine("cellgemma_plus_qwen3_8b", "http://127.0.0.1:1", "k", "m", serving, A,
                          FakeRT(A, _delta()), comp)
    ep = _episode([{"kind": "gene", "id": "HGNC:5"}])
    req = SimpleNamespace(episode=ep, draw_index=0, seed=7, budget=SimpleNamespace(max_generated_tokens=512))
    blocks, meta = eng.tool(req)
    body = eng.body(req, blocks)
    assert "Tool outputs." in body["messages"][1]["content"] and meta["conditions"]["i1"]["status"] == "ok"
    assert "S" not in "".join(f[0] for f in eng.capabilities()["families"])
    syn = SimpleNamespace(episode=SimpleNamespace(task_family="S01"), draw_index=0)
    out = eng.predict(syn)
    assert out.status == "unsupported_interface" and out.submission is None


def test_composite_manifest_and_configs_distinguish_tool_modes():
    from perturb_eval.models import manifest as mf

    m = mf.model_manifest("cellgemma_plus_qwen3_8b")
    assert m == {"composite": {"chat": {"qwen3_8b_think": mf.model_manifest("qwen3_8b_think")},
                               "tool": {"cellgemma_e4b": mf.model_manifest("cellgemma_e4b")}}}
    assert mf.model_manifest("cellgemma_plus_qwen3_8b_shuffledtool") == m  # same weights
    shas = {s: mf.system_config_sha256(s, "vllm-composite") for s in
            ("cellgemma_plus_qwen3_8b", "cellgemma_plus_qwen3_8b_shuffledtool", "cellgemma_plus_qwen3_8b_withheldtool")}
    assert len(set(shas.values())) == 3
    cfg = mf.system_config("cellgemma_plus_qwen3_8b", "vllm-composite")
    assert cfg["chat"] == mf.system_config("qwen3_8b_think", "vllm-chat")  # the chat component's exact config
    assert cfg["composite"]["tool_mode"] == "real" and cfg["composite"]["draw_map"] == "same_draw"
