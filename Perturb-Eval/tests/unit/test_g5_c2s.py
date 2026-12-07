"""G5 C2S native protocol + profile engine (hermetic; fake vLLM completions server).

Tutorial-10 prompt verbatim; control sentence = top genes by expression, ties by symbol; completion cleaning keeps
the first line without the final period; the rank model is fit on the control profile only; reading back a copy of
the control gives Δ̂ = 0 everywhere; a gene moved up gets Δ̂ > 0 and a dropped gene Δ̂ < 0; through ProfileEngine a
P03 episode is answered from ONE cached generation (second request: no new completion), the request body is greedy
with the 4 x genes + 32 budget capped by the context, and a view without a control profile is unsupported_interface.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from perturb_eval.models import c2s
from perturb_eval.services.c2s_engine import C2SEngine, C2SRuntime


def test_prompt_sentence_phrase_and_cleaning():
    s = c2s.control_sentence(["b", "A", "c", None, "d"], np.array([1.0, 1.0, 3.0, 9.0, 0.0]), top_k=10)
    assert s == ["C", "A", "B"]  # value desc, ties by symbol, zero and missing symbols excluded
    p = c2s.build_prompt("CRISPRi knockdown of MYC", s)
    assert p == ("Given the following cell sentence of 3 expressed genes representing a cell's basal state, predict "
                 "the cell sentence after applying the perturbation: CRISPRi knockdown of MYC.\n"
                 "Control cell sentence: C A B.\n\nPerturbed cell sentence:")
    I = lambda **k: SimpleNamespace(**{"dose": None, "compound": None, **k})  # noqa: E731
    t, _ = c2s.perturbation_phrase([I(kind=SimpleNamespace(value="crispri"), targets=["HGNC:1", "HGNC:2"])],
                                   {"HGNC:1": "myc", "HGNC:2": "MAX"})
    assert t == "CRISPRi knockdown of MYC and MAX"
    drug = I(kind=SimpleNamespace(value="chemical"), targets=["x"], dose=SimpleNamespace(value=1000.0, unit="nM"),
             compound=SimpleNamespace(name="Belinostat", smiles=None))
    assert c2s.perturbation_phrase([drug], {})[0] == "Belinostat at 1000 nM"
    assert c2s.clean_completion("\n  A B C.\nignored") == "A B C"
    assert c2s.max_new_tokens(1000, 3500, 8192) == 4032 and c2s.max_new_tokens(1000, 6000, 8192) == 2192


def test_rank_model_and_readout():
    y = 3.0 - 1.2 * np.log10(1 + np.arange(200))
    m = c2s.fit_rank_model(np.concatenate([y, np.zeros(10)]))
    assert m.slope == pytest.approx(-1.2) and m.intercept == pytest.approx(3.0) and m.r_squared == pytest.approx(1.0)
    uni = c2s.Universe(["G0", "G1", "G2", "G3", "G4"])
    ctrl = ["G0", "G1", "G2"]
    same = c2s.parse_sentence("G0 G1 G2", uni)
    assert np.all(c2s.readout(same, ctrl, uni, m) == 0) and same.ranked == []
    moved = c2s.parse_sentence("G2 G0 G1 G1 NOTAGENE.", uni)  # G2 up, G0/G1 down a rank, a repeat and an unknown
    d = c2s.readout(moved, ctrl, uni, m)
    assert d[2] > 0 and d[0] < 0 and d[1] < 0 and d[3] == 0 and (moved.n_repeats, moved.n_unknown) == (1, 1)
    dropped = c2s.parse_sentence("G0 G1 G4", uni)
    d2 = c2s.readout(dropped, ctrl, uni, m)
    assert d2[2] < 0 and d2[4] > 0 and dropped.up == ["G4"]


class _Fake:
    def __init__(self):
        self.bodies = []

    def complete(self, prompt):
        sent = prompt.split("Control cell sentence: ", 1)[1].split(".\n", 1)[0].split()
        return " " + " ".join([sent[-1]] + sent[:-2]) + "."  # last gene to the top, second-to-last dropped


def _server(fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if self.path == "/tokenize":
                return self._send(200, {"count": len(body["prompt"].split()), "max_model_len": 8192})
            fake.bodies.append(body)
            return self._send(200, {"choices": [{"text": fake.complete(body["prompt"]), "finish_reason": "stop"}],
                                    "usage": {"completion_tokens": 50}})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_engine_end_to_end(tmp_path):
    from test_g5_prompting import _p03_episode

    from perturb_eval.hashing import sha256_obj
    from perturb_eval.runs.predict import PlanItem, build_request

    ep, asset = _p03_episode()
    qids = [q.readout.id for q in ep.queries]
    ids = sorted(set(qids) | {f"HGNC:{i}" for i in range(1, 60)}, key=lambda h: (h == qids[0], h))
    vals = np.linspace(50, 1, len(ids)).astype(np.float32)  # qids[0] is the least expressed gene
    d = tmp_path / "pa" / "controls"
    d.mkdir(parents=True)
    np.savez(d / "a.npz", hgnc_ids=np.array(ids), symbols=np.array([f"SYM{h[5:]}" for h in ids]),
             mean_tp10k=vals, mean_log1p_tp10k=np.log1p(vals))
    (d / "index.json").write_text(json.dumps({asset["handle"]: {"path": "a.npz", "sha256": "e" * 64}}))
    fake = _Fake()
    srv, url = _server(fake)
    try:
        rt = C2SRuntime("c2s_scale_2b", tmp_path / "pa", tmp_path / "cache", "d" * 64, 8192, base_url=url,
                        api_key="k", served_model="served")
        eng = C2SEngine(rt)
        req = build_request(PlanItem(ep, sha256_obj(ep), 0, "P03"), run_id="r", system_id="c2s_scale_2b",
                            system_config_sha256="c" * 64, model_manifest_sha256="d" * 64, view="full",
                            max_generated_tokens=10_000, timeout_s=60.0)
        out = eng.predict(req)
        assert out.status == "ok" and len(fake.bodies) == 1
        b = fake.bodies[0]
        n = len(ids)
        assert b["temperature"] == 0.0 and b["max_tokens"] == min(4 * n + 32, 8192 - len(b["prompt"].split()))
        assert f"cell sentence of {n} expressed genes" in b["prompt"]
        probs = {a["query_id"]: a["probabilities"] for a in out.submission["answers"]}
        assert set(probs) == {q.query_id for q in ep.queries}
        assert all(abs(sum(p.values()) - 1) < 1e-9 for p in probs.values())
        q_up = ep.queries[0].query_id  # its gene was moved from the bottom of the sentence to the top
        assert ep.queries[0].readout.id == qids[0] and max(probs[q_up], key=probs[q_up].get) == "up"
        out2 = eng.predict(req)
        assert len(fake.bodies) == 1 and out2.submission == out.submission  # served from the profile cache
        ep_meta = ep.model_copy(update={"baseline_inputs": []})
        req3 = build_request(PlanItem(ep_meta, sha256_obj(ep_meta), 0, "P03"), run_id="r", system_id="c2s_scale_2b",
                             system_config_sha256="c" * 64, model_manifest_sha256="d" * 64, view="full",
                             max_generated_tokens=10_000, timeout_s=60.0)
        assert eng.predict(req3).status == "unsupported_interface"
    finally:
        srv.shutdown()
