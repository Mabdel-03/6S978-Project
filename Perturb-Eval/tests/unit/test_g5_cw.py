"""G5 CellWhisperer engine against a fake worker (no GPU, no $PE data).

Covers: deterministic compact rendering inside the released 2,048-token budget (public fields only); the strict line
parser (label-only answers keep probabilities null, stated binary probabilities are kept as stated, malformed /
duplicate / unknown lines never become answers); a refused (overflowing) prompt -> length_limit/context_overflow and a
capped generation -> length_limit/max_new_tokens; worker 5xx / transport errors -> service_error (never a scored
zero, never ledgered); a served identity that differs from the lock or the declared cw_worker block -> problems and a
hard stop (exit 3) in `run predict`; the drop-embedding flag changes the system-config hash and never sends Z; the
T-M03 counters are checked and surfaced in the raw record and the parse report; Z is cached per asset sha256; the
log-likelihood track is a separate engine producing softmax probabilities; the worker's pure helpers (EOS split,
cross-request batching by image kind) behave.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from perturb_eval.data.hgnc import HGNC
from perturb_eval.engines import cw_worker
from perturb_eval.hashing import sha256_obj
from perturb_eval.models import cw_prompting as cwp
from perturb_eval.models.manifest import registry, serving, system_config, system_config_sha256
from perturb_eval.models.prompting import PublicAssets
from perturb_eval.runs.predict import PlanItem, build_request
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.submission import Submission
from perturb_eval.services.app import FrontEnd, FrontEndConfig
from perturb_eval.services.cw_engine import (WORKER_SRC, CWClient, CWEngine, ZStore, check_cw_served,
                                             cw_parity_status, engine_name)

N_GENES = 40
HANDLE = "ctrl-test0001"


# ------------------------------------------------------------------------------------------------ fixtures
def _hgnc(tmp: Path) -> HGNC:
    rows = ["hgnc_id\tsymbol\tstatus\tensembl_gene_id\tprev_symbol\talias_symbol"]
    for i in range(1, N_GENES + 1):
        ens = f"ENSG{i:011d}" if i % 10 else ""  # every 10th gene has no Ensembl id
        rows.append(f"HGNC:{i}\tG{i}\tApproved\t{ens}\t\t")
    p = tmp / "hgnc.tsv"
    p.write_text("\n".join(rows) + "\n")
    return HGNC(p)


def _assets(tmp: Path) -> tuple[PublicAssets, str]:
    d = tmp / "pa" / "controls"
    d.mkdir(parents=True)
    ids = np.array([f"HGNC:{i}" for i in range(1, N_GENES + 1)])
    mean = np.linspace(0.0, 50.0, N_GENES).astype(np.float32)
    np.savez(d / "a.npz", hgnc_ids=ids, symbols=np.array([f"G{i}" for i in range(1, N_GENES + 1)]),
             mean_tp10k=mean, mean_log1p_tp10k=np.log1p(mean), detection=np.full(N_GENES, 0.5, np.float32),
             n_cells=np.array(100))
    sha = hashlib.sha256((d / "a.npz").read_bytes()).hexdigest()
    (d / "index.json").write_text(json.dumps({HANDLE: {"path": "a.npz", "sha256": sha}}))
    return PublicAssets(tmp / "pa"), sha


def _episode(n_queries: int = 6, profile_sha: str | None = "0" * 64, eid: str = "pe-test000001",
             gene_offset: int = 0) -> Episode:
    genes = [f"HGNC:{gene_offset + i}" for i in range(2, 2 + n_queries)]
    sym = "; ".join(f"{g}=G{g[5:]}" for g in ["HGNC:1", *genes])
    d = {"schema_version": "1.0.0", "episode_id": eid, "parent_episode_id": "pe-parent00001", "task_family": "P01",
         "track": "prediction", "information_regime": "closed",
         "context": {"species": "human", "cell_line": "HepG2",
                     "protocol": "CRISPR interference (dCas9-KRAB) single-cell Perturb-seq"},
         "interventions": [{"intervention_id": "i1", "kind": "crispri", "targets": ["HGNC:1"]}],
         "baseline_inputs": [] if profile_sha is None else [
             {"handle": HANDLE, "kind": "profile", "representation": "matched_control_pseudobulk_mean_log1p_tp10k",
              "effect_scale": "mean_log1p_tp10k", "gene_universe_sha256": "1" * 64, "sha256": profile_sha,
              "n_cells": 100, "missingness": "genes outside the mapped HGNC universe are absent, not zero"}],
         "evidence": [{"evidence_id": "genes", "kind": "gene_annotation", "source": "HGNC complete set (locked)",
                       "text": f"Approved HGNC symbols for every gene identifier in this episode: {sym}."}],
         "support_observations": [],
         "queries": [{"query_id": f"q{k + 1:02d}", "condition_id": "i1", "readout": {"kind": "gene", "id": g},
                      "prediction_kind": "binary_de", "classes": ["de", "not_de"],
                      "effect_scale": "legacy_perturbqa_de", "reference_frame": "matched_control"}
                     for k, g in enumerate(genes)],
         "output_contract": {"schema_version": "1.0.0", "max_claims": 0, "max_json_bytes": 1048576,
                             "claims_required": False},
         "prompt_version": "perturb-eval-prompt-v1",
         "question": "Knockdown of G1 by CRISPR interference in HepG2 cells: for each query readout, is it "
                     "differentially expressed relative to non-targeting control cells (de) or not (not_de)? "
                     "Give a probability for each class."}
    return Episode.model_validate(d)


WORKER = copy.deepcopy(serving()["cw_worker"])
LOCK_FILES = {
    "cellwhisperer_clip_v1.ckpt": {"bytes": 10, "blob": "f" * 64, "sha256": "f" * 64},
    "chat/default/config.json": {"bytes": 5, "blob": "a" * 64, "sha256": "a" * 64},
    "chat/default/model-00001-of-00004.safetensors": {"bytes": 999, "blob": "b" * 64, "sha256": "b" * 64},
    "geneformer/token_dictionary.pkl": {"bytes": 7, "blob": "c" * 64, "sha256": "c" * 64},
    "geneformer/gene_median_dictionary.pkl": {"bytes": 8, "blob": "d" * 64, "sha256": "d" * 64},
}
LOCK = {"snapshot": "/snap/cw", "revision": "f" * 64, "files": LOCK_FILES, "tokenizer_model_max_length": 2048,
        "mm_projector_type": "mlp2x_8t_gelu", "mm_hidden_size": 2048, "repo_id": "author:cellwhisperer_clip_v1",
        "files_digest": "e" * 64}


def _identity() -> dict:
    w = WORKER
    files = {k: {"bytes": v["bytes"], "blob": v["blob"],
                 "sha256": None if "safetensors" in k else v["sha256"]} for k, v in LOCK_FILES.items()}
    return {"status": "ok", "worker_version": w["worker_version"], "snapshot": LOCK["snapshot"], "files": files,
            "ckpt_sha256": LOCK["revision"],
            "geneformer_dicts": {"token_dictionary.pkl": "c" * 64, "gene_median_dictionary.pkl": "d" * 64},
            "tokenizer_model_max_length": 2048, "tokenizer_max_length": 2048, "max_position_embeddings": 32768,
            "max_new_tokens": w["max_new_tokens"], "projector_type": "mlp2x_8t_gelu",
            "num_projector_tokens": w["num_projector_tokens"], "mm_hidden_size": 2048, "conv_mode": w["conv_mode"],
            "image_layout": w["image_layout"], "decoding": dict(w["decoding"]), "dtype": w["dtype"],
            "clip_dtype": w["clip_dtype"], "geneformer_max_tokens": w["geneformer_max_tokens"],
            "tokenizer_class": w["tokenizer_class"],
            "released_tokenizer_padding_side": w["released_tokenizer_padding_side"],
            "batching": {"generate_max_batch": w["max_batch"], "score_token_budget": w["score_token_budget"],
                         "score_max_batch": w["score_max_batch"]},
            "versions": dict(w["versions"]),
            "code_sha256": {**w["code_sha256"], "worker": hashlib.sha256(WORKER_SRC.read_bytes()).hexdigest()},
            "device": "fake"}


class FakeWorker:
    """Programmable stand-in for engines/cw_worker.py (same endpoints, auth and T-M03 record)."""

    def __init__(self):
        self.mode = "ok"
        self.calls: list[tuple[str, dict]] = []
        self.inflight = self.max_inflight = 0
        self.lk = threading.Lock()
        self.identity = _identity()
        self.key = "k" * 24

    def z(self) -> str:
        z = np.random.default_rng(0).normal(size=2048).astype("<f4")
        return base64.b64encode((z / np.linalg.norm(z)).astype("<f4").tobytes()).decode()

    def tm03(self, image: bool, n_prompt: int) -> dict:
        t = {"image": image, "batch_size": 1, "projector_calls": 1 if image else 0,
             "projector_rows": 1 if image else 0, "projector_out_shape": [1, 8, 4096] if image else None,
             "image_tokens_spliced": 8 if image else 0, "z_input_norm": 1.001 if image else None,
             "spliced_len": n_prompt, "expected_spliced_len": n_prompt, "lm_forward_calls": 40}
        if self.mode == "no_projector":
            t.update(projector_calls=0)
        if self.mode == "projector_on_noz":
            t.update(projector_calls=1, image_tokens_spliced=8)
        if self.mode == "rows_mismatch" and image:
            t.update(projector_rows=0)
        return t

    def answer(self, prompt: str, prefix: str) -> str:
        """Continuation after the assistant prefix (the engine parses prefix + continuation)."""
        qs = [ln.split()[0] for ln in prompt.splitlines() if ln[:1] == "q" and ln[1:3].isdigit()]
        lab = ["de", "not_de (0.7)", "NOT_DE", "de (p=0.9)"]
        full = "\n".join(f"{q}: {lab[(int(q[1:]) - 1) % 4]}" for q in qs)
        if self.mode == "garbage_even" and int(qs[0][1:]) % 2 == 0:
            full = f"{prefix} These genes are probably differentially expressed."
        if self.mode == "foreign":  # an unknown id and another episode query inside one conversation
            full += f"\nq77: de\n{'q02' if qs[0] == 'q01' else 'q01'}: de"
        assert full.startswith(prefix)
        return full[len(prefix):]


def _server(fw: FakeWorker):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _auth(self):
            if self.headers.get("authorization") != f"Bearer {fw.key}":
                self._send(401, {"error": {"code": "unauthorized", "message": "no"}})
                return False
            return True

        def do_GET(self):
            if self._auth():
                self._send(200, fw.identity)

        def do_POST(self):
            if not self._auth():
                return
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            fw.calls.append((self.path, body))
            if fw.mode == "crash":
                return self._send(500, {"error": {"code": "internal", "message": "CUDA error"}})
            if self.path == "/embed":
                zb = fw.z()
                return self._send(200, {"z_b64": zb, "z_sha256": hashlib.sha256(base64.b64decode(zb)).hexdigest(),
                                        "qc": {"n_tokens": len(body["values"]), "tokenization_deterministic": True,
                                               "embedding_repeat_max_abs_diff": 0.0}, "input_sha256": "9" * 64})
            image = bool(body.get("z_b64"))
            if self.path == "/generate":
                with fw.lk:
                    fw.inflight += 1
                    fw.max_inflight = max(fw.max_inflight, fw.inflight)
                try:
                    if fw.mode == "slow":
                        time.sleep(0.05)
                    if fw.mode == "overflow" or (fw.mode == "overflow_q02" and "\nq02 " in body["prompt"]):
                        return self._send(422, {"error": {"code": "context_overflow", "message": "too long",
                                                          "spliced_len": 2100, "limit": 2048}})
                    n = len(body["prompt"].split()) + (8 if image else 0)
                    text, fin = fw.answer(body["prompt"], body.get("assistant_prefix") or ""), "stop"
                    if fw.mode == "length" or (fw.mode == "length_q01" and "\nq01 " in body["prompt"]):
                        text, fin = "q01: de\n" * 400, "length"
                    if fw.mode == "garbage":
                        text = "These genes are probably all differentially expressed."
                finally:
                    with fw.lk:
                        fw.inflight -= 1
                return self._send(200, {"text": text, "finish_reason": fin, "prompt_tokens": n,
                                        "generated_tokens": 77, "t_m03": fw.tm03(image, n),
                                        "templated_prompt_sha256": "1" * 64, "input_ids_sha256": "2" * 64,
                                        "output_ids_sha256": "3" * 64, "max_new_tokens": body["max_new_tokens"],
                                        "limit": 2048, "assistant_prefix": body.get("assistant_prefix") or ""})
            if self.path == "/score":
                scores = [[{"logp_sum": -1.0 * (ci + 1), "logp_mean": -0.5 * (ci + 1), "n_tokens": 2,
                            "prefix_ok": True, "spliced_len": 300} for ci, _ in enumerate(it["continuations"])]
                          for it in body["items"]]
                t = fw.tm03(image, 300)
                t.pop("spliced_len")
                t.pop("expected_spliced_len")
                return self._send(200, {"scores": scores, "t_m03": t, "limit": 2048})
            return self._send(404, {"error": {"code": "not_found", "message": self.path}})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _make(tmp: Path, fw: FakeWorker, url: str, system: str = "cellwhisperer_v1", cfg_sha: str = "c" * 64):
    reg = registry()["systems"][system]
    assets, sha = _assets(tmp) if not (tmp / "pa").exists() else (PublicAssets(tmp / "pa"), None)
    client = CWClient(url, fw.key, timeout=30.0)
    zs = ZStore(tmp / "run" / "cellwhisperer" / "z", client, assets, _hgnc(tmp), fw.identity)
    eng = CWEngine(system, reg, WORKER, serving()["cw_tracks"][reg["track"]], client,
                   None if reg["drop_embedding"] else zs, fw.identity, report_path=tmp / "parse.jsonl",
                   hardware="cpu-test")
    core = FrontEnd(FrontEndConfig(run_id="r1", system_id=system, system_config_sha256=cfg_sha,
                                   model_manifest_sha256="d" * 64, token="t", run_dir=tmp / "run",
                                   writer="w1"), eng)
    return eng, core


def _req(ep, core, system="cellwhisperer_v1", draw=0):
    return build_request(PlanItem(ep, sha256_obj(ep), draw, "P01"), run_id="r1", system_id=system,
                         system_config_sha256=core.cfg.system_config_sha256,
                         model_manifest_sha256=core.cfg.model_manifest_sha256, view="full",
                         max_generated_tokens=1024, timeout_s=60.0)


@pytest.fixture()
def rig(tmp_path):
    fw = FakeWorker()
    srv, url = _server(fw)
    yield fw, url, tmp_path
    srv.shutdown()


def _asset_sha(tmp: Path) -> str:
    return hashlib.sha256((tmp / "pa" / "controls" / "a.npz").read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ rendering
def _query_lines(prompt: str) -> list[str]:
    return [ln for ln in prompt.splitlines() if ln[:1] == "q" and ln[1:3].isdigit()]


def test_protocol3_one_query_per_conversation_deterministic_and_within_budget():
    assert cwp.CW_PROTOCOL_VERSION == "pe-cw-protocol-3"
    ep = _episode(32)
    c1, c2 = cwp.conversations(ep), cwp.conversations(ep)
    assert c1 == c2 and [c["query_id"] for c in c1] == [f"q{i:02d}" for i in range(1, 33)]
    head = None
    for i, c in enumerate(c1, start=1):
        assert _query_lines(c["prompt"]) == [f"q{i:02d} G{i + 1} (HGNC:{i + 1})"]  # exactly one query line
        assert c["prefix"] == f"q{i:02d}:" and c["options"] == ["de", "not_de"]
        assert '"qNN: <answer>"' in c["prompt"] and "Allowed answers: de, not_de." in c["prompt"]
        assert "(0.8" not in c["prompt"] and f"q{i:02d}: de" not in c["prompt"]  # no copyable example answer
        assert "<image>" not in c["prompt"]  # the worker adds the template and the single image placeholder
        h = c["prompt"].split("\nQuery:\n")[0]
        assert head is None or h == head  # the same header (question, context, interventions) everywhere
        head = h
        # sentencepiece (byte fallback) never emits more tokens than bytes: templated + 8 Z tokens - 1 placeholder
        # + the prefix; the worker's tokenizer remains the authority (HTTP 422) per conversation
        assert cwp.prompt_size_bound(c["prompt"]) + 7 + 4 <= 2048
    assert "Approved HGNC symbols" not in head and "Intervention i1: crispri of G1 (HGNC:1)." in head
    # the log-likelihood track scores exactly the generate conversations
    items = cwp.loglik_items(ep)
    assert [(it["prompt"], it["prefix"], it["continuations"]) for it in items] == \
        [(c["prompt"], c["prefix"], c["options"]) for c in c1]


def test_render_uses_public_fields_only():
    ep = _episode(4)
    text = "\n".join(c["prompt"] for c in cwp.conversations(ep))
    pub = json.dumps(ep.model_dump(mode="json"))
    for tok in ("gold", "label_state", "point_estimate", "accepted_alternatives"):
        assert tok not in text and tok not in pub


def test_merge_keeps_own_answers_in_query_order_and_types_failures():
    ep = _episode(4)
    parts = []
    for qid, txt in (("q03", "q03: de"), ("q01", "q01: not_de (0.9)\nq02: de"), ("q04", "q04: perhaps")):
        sub, rep = cwp.parse(txt, ep, [qid])
        parts.append({"query_id": qid, "status": rep.status, "code": rep.code,
                      "answers": sub["answers"] if sub else [], "report": rep})
    parts.append({"query_id": "q02", "status": "length_limit", "code": "context_overflow", "answers": [],
                  "report": None})
    sub, rep = cwp.merge(ep, parts)
    assert [a["query_id"] for a in sub["answers"]] == ["q01", "q03"]  # q02's line inside q01's conversation ignored
    assert rep["status"] == "ok" and rep["n_asked"] == 4 and rep["n_answered"] == 2
    assert rep["dropped"] == {"q02": "context_overflow", "q04": "label_not_in_options"}
    assert rep["foreign_query_ids"] == ["q02"] and rep["conversation_status"] == {
        "ok": 2, "invalid_output:no_valid_answers": 1, "length_limit:context_overflow": 1}
    Submission.model_validate(sub)
    # nothing answered: length_limit only when every conversation hit a length limit
    ll = [{"query_id": q, "status": "length_limit", "code": c, "answers": [], "report": None}
          for q, c in (("q01", "max_new_tokens"), ("q02", "context_overflow"))]
    assert cwp.merge(ep, ll)[1]["code"] == "context_overflow"
    assert cwp.merge(ep, ll[:1])[1]["code"] == "max_new_tokens"
    sub, r = cwp.merge(ep, [ll[0], parts[2]])
    assert sub is None and (r["status"], r["code"]) == ("invalid_output", "no_valid_answers")


def test_pseudobulk_maps_hgnc_to_ensembl_and_counts_coverage(tmp_path):
    pa, _ = _assets(tmp_path)
    pb = cwp.pseudobulk_from_asset(pa.get(HANDLE), _hgnc(tmp_path))
    assert len(pb.ensembl_ids) == 36 and pb.coverage["n_without_ensembl"] == 4
    assert pb.ensembl_ids[0] == "ENSG00000000001" and pb.values[0] == 0.0
    assert pb.coverage["n_asset_genes"] == N_GENES


def test_profile_handle_rules():
    assert cwp.profile_handle(_episode(2))[0] == HANDLE
    h, why = cwp.profile_handle(_episode(2, profile_sha=None))
    assert h is None and "no control profile" in why


# ------------------------------------------------------------------------------------------------ parser
def test_strict_parser_line_rules():
    ep = _episode(9)
    asked = [q.query_id for q in ep.queries]
    text = "\n".join([
        "Sure! Here are the answers:",   # prose: counted, ignored
        "q01: de",                       # label only
        "- q02: NOT_DE",                 # list marker + case-insensitive label
        "q03: de (0.8)",                 # stated probability
        "q04: not_de (p=0.3)",           # stated p < 0.5 contradicts the label: kept as stated, flagged
        "q05: maybe",                    # not an option -> dropped
        "q06: de", "q06: not_de",        # duplicate -> both dropped
        "**q07: de**",                   # wrapped
        "q08: de (1.7)",                 # probability out of range -> dropped
        "q99: de",                       # unknown query id
        "q09 - de",                      # wrong separator -> not an answer line
    ])
    sub, rep = cwp.parse(text, ep, asked)
    by = {a["query_id"]: a for a in sub["answers"]}
    assert set(by) == {"q01", "q02", "q03", "q04", "q07"}
    assert by["q01"]["label"] == "de" and "probabilities" not in by["q01"]
    assert by["q02"]["label"] == "not_de"
    assert by["q03"]["probabilities"] == {"de": 0.8, "not_de": pytest.approx(0.2)}
    assert by["q04"]["label"] == "not_de" and by["q04"]["probabilities"]["not_de"] == 0.3
    assert rep.label_only == ["q01", "q02", "q07"] and rep.stated_probability == ["q03", "q04"]
    assert rep.contradicts_label == ["q04"]
    assert rep.dropped == {"q05": "label_not_in_options", "q06": "duplicate_answer",
                           "q08": "probability_out_of_range"}
    assert rep.unknown_query_ids == ["q99"] and rep.n_other_lines == 2
    Submission.model_validate(sub)  # label-only answers are schema-valid (probabilities null)


def test_parser_no_valid_answers_is_invalid_output():
    ep = _episode(3)
    sub, rep = cwp.parse("All of them are de.", ep, ["q01", "q02", "q03"])
    assert sub is None and rep.status == "invalid_output" and rep.code == "no_valid_answers"


def test_loglik_submission_softmax():
    ep = _episode(2)
    items = cwp.loglik_items(ep)
    scores = [[{"logp_mean": -0.1, "n_tokens": 1, "prefix_ok": True}, {"logp_mean": -2.0, "n_tokens": 3,
                                                                       "prefix_ok": True}]] * 2
    sub, detail = cwp.loglik_submission(ep, items, scores)
    p = sub["answers"][0]["probabilities"]
    assert p["de"] == pytest.approx(1 / (1 + np.exp(-1.9))) and "label" not in sub["answers"][0]
    Submission.model_validate(sub)


# ------------------------------------------------------------------------------------------------ engine
def test_generate_ok_tm03_surfaced_z_cached_and_ledger_replay(rig):
    fw, url, tmp = rig
    eng, core = _make(tmp, fw, url)
    ep = _episode(8, profile_sha=_asset_sha(tmp))
    resp = core.handle(_req(ep, core))
    assert resp["status"] == "ok", resp
    paths = [c[0] for c in fw.calls]
    assert paths == ["/embed"] + ["/generate"] * 8  # one conversation per query
    gens = sorted((c[1] for c in fw.calls[1:]), key=lambda b: b["assistant_prefix"])
    for i, g in enumerate(gens, start=1):
        assert g["max_new_tokens"] == 1024 and g["z_b64"]
        assert g["assistant_prefix"] == f"q{i:02d}:"
        assert _query_lines(g["prompt"]) == [f"q{i:02d} G{i + 1} (HGNC:{i + 1})"]
    ans = {a["query_id"]: a for a in resp["submission"]["answers"]}
    assert [a["query_id"] for a in resp["submission"]["answers"]] == [f"q{i:02d}" for i in range(1, 9)]
    assert ans["q01"]["label"] == "de" and ans["q01"]["probabilities"] is None
    assert ans["q02"]["probabilities"] == {"not_de": 0.7, "de": pytest.approx(0.3)}
    assert ans["q03"]["label"] == "not_de" and ans["q08"]["probabilities"]["de"] == 0.9
    assert resp["usage"]["n_calls"] == 8 and resp["usage"]["generated_tokens"] == 8 * 77
    raw = json.loads((tmp / "run" / resp["native_output_ref"]).read_text())
    assert raw["schema"] == "pe-cw-raw-2" and raw["protocol"] == "pe-cw-protocol-3" and len(raw["conversations"]) == 8
    assert all(c["t_m03"]["projector_calls"] == 1 and c["t_m03"]["image_tokens_spliced"] == 8
               for c in raw["conversations"])
    tm = raw["t_m03_summary"]
    assert tm["n_conversations"] == 8 and tm["n_projector_called"] == 8 and tm["n_spliced_len_equal"] == 8
    assert raw["z"]["coverage"]["n_mapped_ensembl"] == 36 and raw["parse"]["label_only"]
    assert raw["parse"]["n_asked"] == 8 and raw["parse"]["n_answered"] == 8
    rep = [json.loads(x) for x in (tmp / "parse.jsonl").read_text().splitlines()]
    assert rep[-1]["t_m03_summary"]["projector_calls"] == [1] * 8 and rep[-1]["z_sha256"]
    assert len(rep[-1]["conversations"]) == 8
    # second episode on the same control asset: Z from the cache (no /embed)
    core.handle(_req(_episode(4, profile_sha=_asset_sha(tmp), eid="pe-test000002"), core))
    assert [c[0] for c in fw.calls].count("/embed") == 1
    assert len(list((tmp / "run" / "cellwhisperer" / "z").glob("*.json"))) == 1
    # ledger replay: no new worker call
    n = len(fw.calls)
    again = core.handle(_req(ep, core))
    assert again["served_from"] == "ledger_replay" and len(fw.calls) == n
    assert eng.deterministic is False  # declared max_batch > 1: cross-request batches


def test_z_cache_survives_a_new_engine(rig):
    fw, url, tmp = rig
    eng, core = _make(tmp, fw, url)
    ep = _episode(3, profile_sha=_asset_sha(tmp))
    core.handle(_req(ep, core))
    eng2, core2 = _make(tmp, fw, url, cfg_sha="e" * 64)
    core2.handle(_req(ep, core2))
    assert [c[0] for c in fw.calls].count("/embed") == 1


def test_overflow_is_length_limit_context_overflow(rig):
    fw, url, tmp = rig
    fw.mode = "overflow"
    _, core = _make(tmp, fw, url)
    resp = core.handle(_req(_episode(4, profile_sha=_asset_sha(tmp)), core))
    assert resp["status"] == "length_limit" and resp["failure"]["code"] == "context_overflow"


def test_cap_hit_is_length_limit_max_new_tokens(rig):
    fw, url, tmp = rig
    fw.mode = "length"
    _, core = _make(tmp, fw, url)
    resp = core.handle(_req(_episode(4, profile_sha=_asset_sha(tmp)), core))
    assert resp["status"] == "length_limit" and resp["failure"]["code"] == "max_new_tokens"
    assert resp["usage"]["truncated"] is True


def test_garbage_is_invalid_output(rig):
    fw, url, tmp = rig
    fw.mode = "garbage"
    _, core = _make(tmp, fw, url)
    resp = core.handle(_req(_episode(4, profile_sha=_asset_sha(tmp)), core))
    assert resp["status"] == "invalid_output" and resp["failure"]["code"] == "no_valid_answers"


def test_worker_5xx_and_transport_errors_are_infrastructure_not_ledgered(rig):
    fw, url, tmp = rig
    _, core = _make(tmp, fw, url)
    ep = _episode(4, profile_sha=_asset_sha(tmp))
    core.handle(_req(_episode(2, profile_sha=_asset_sha(tmp), eid="pe-test000009"), core))  # Z cached
    fw.mode = "crash"
    resp = core.handle(_req(ep, core))
    assert resp["status"] == "service_error" and resp["error_code"] == "engine_crashed"
    assert core.ledger.get(resp["request_id"]) is None
    rep = [json.loads(x) for x in (tmp / "parse.jsonl").read_text().splitlines()]
    assert rep[-1]["status"] == "service_error" and "HTTP 500" in rep[-1]["detail"]  # cause kept for diagnosis
    # worker gone
    eng, core2 = _make(tmp, fw, "http://127.0.0.1:9", cfg_sha="a" * 64)
    resp = core2.handle(_req(ep, core2))
    assert resp["status"] == "service_error"


def test_asset_hash_mismatch_is_infrastructure(rig):
    fw, url, tmp = rig
    _, core = _make(tmp, fw, url)
    resp = core.handle(_req(_episode(4, profile_sha="7" * 64), core))
    assert resp["status"] == "service_error" and "sha256" in resp["detail"]


def test_tm03_violations_are_infrastructure(rig):
    fw, url, tmp = rig
    _, core = _make(tmp, fw, url)
    fw.mode = "no_projector"
    resp = core.handle(_req(_episode(4, profile_sha=_asset_sha(tmp)), core))
    assert resp["status"] == "service_error" and "T-M03" in resp["detail"]
    fw.mode = "projector_on_noz"
    _, core2 = _make(tmp, fw, url, system="cellwhisperer_v1_noz", cfg_sha="b" * 64)
    resp = core2.handle(_req(_episode(4, profile_sha=_asset_sha(tmp)), core2, system="cellwhisperer_v1_noz"))
    assert resp["status"] == "service_error" and "T-M03" in resp["detail"]


def test_tm03_projector_rows_must_cover_the_batch(rig):
    fw, url, tmp = rig
    _, core = _make(tmp, fw, url)
    fw.mode = "rows_mismatch"
    resp = core.handle(_req(_episode(3, profile_sha=_asset_sha(tmp)), core))
    assert resp["status"] == "service_error" and "T-M03" in resp["detail"] and "rows" in resp["detail"]


def test_overflow_and_cap_are_per_conversation(rig):
    fw, url, tmp = rig
    _, core = _make(tmp, fw, url)
    fw.mode = "overflow_q02"
    resp = core.handle(_req(_episode(4, profile_sha=_asset_sha(tmp)), core))
    assert resp["status"] == "ok" and [a["query_id"] for a in resp["submission"]["answers"]] == ["q01", "q03", "q04"]
    raw = json.loads((tmp / "run" / resp["native_output_ref"]).read_text())
    assert raw["parse"]["dropped"] == {"q02": "context_overflow"}
    ov = [c for c in raw["conversations"] if c["query_id"] == "q02"][0]
    assert ov["status"] == "length_limit" and ov["overflow"]["limit"] == 2048 and "t_m03" not in ov
    assert raw["t_m03_summary"]["n_generated"] == 3
    fw.mode = "length_q01"
    resp = core.handle(_req(_episode(4, profile_sha=_asset_sha(tmp), eid="pe-test000003"), core))
    assert resp["status"] == "ok" and resp["usage"]["truncated"] is True
    raw = json.loads((tmp / "run" / resp["native_output_ref"]).read_text())
    assert raw["parse"]["dropped"] == {"q01": "max_new_tokens"} and raw["parse"]["n_answered"] == 3


def test_partial_garbage_and_foreign_lines(rig):
    fw, url, tmp = rig
    _, core = _make(tmp, fw, url)
    fw.mode = "garbage_even"
    resp = core.handle(_req(_episode(4, profile_sha=_asset_sha(tmp)), core))
    assert resp["status"] == "ok" and [a["query_id"] for a in resp["submission"]["answers"]] == ["q01", "q03"]
    raw = json.loads((tmp / "run" / resp["native_output_ref"]).read_text())
    assert raw["parse"]["dropped"] == {"q02": "label_not_in_options", "q04": "label_not_in_options"}
    fw.mode = "foreign"
    resp = core.handle(_req(_episode(3, profile_sha=_asset_sha(tmp), eid="pe-test000004"), core))
    raw = json.loads((tmp / "run" / resp["native_output_ref"]).read_text())
    assert resp["status"] == "ok" and len(resp["submission"]["answers"]) == 3  # own query only, no duplicates
    assert raw["parse"]["unknown_query_ids"] == ["q77"] * 3 and sorted(raw["parse"]["foreign_query_ids"]) == \
        ["q01", "q01", "q02"]


def test_conversations_share_a_bounded_inflight_pool(rig):
    fw, url, tmp = rig
    reg = registry()["systems"]["cellwhisperer_v1"]
    block = {**serving()["cw_tracks"]["generate"], "inflight_conversations": 2}
    assets, _ = _assets(tmp)
    client = CWClient(url, fw.key, timeout=30.0)
    zs = ZStore(tmp / "z", client, assets, _hgnc(tmp), fw.identity)
    eng = CWEngine("cellwhisperer_v1", reg, WORKER, block, client, zs, fw.identity)
    core = FrontEnd(FrontEndConfig(run_id="r1", system_id="cellwhisperer_v1", system_config_sha256="c" * 64,
                                   model_manifest_sha256="d" * 64, token="t", run_dir=tmp / "run", writer="w1"), eng)
    fw.mode = "slow"
    reqs = [_req(_episode(6, profile_sha=_asset_sha(tmp), eid=f"pe-test00010{i}"), core) for i in range(3)]
    ts = [threading.Thread(target=core.handle, args=(r,)) for r in reqs]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert fw.max_inflight == 2 and [c[0] for c in fw.calls].count("/generate") == 18


def test_parity_status_is_read_from_config_and_stamped(rig, tmp_path):
    fw, url, tmp = rig
    for s in ("cellwhisperer_v1", "cellwhisperer_v1_noz", "cellwhisperer_v1_loglik", "cellwhisperer_v1_loglik_noz"):
        assert cw_parity_status(s)["parity_status"] == "failed_primary_near_tie"
        assert cw_parity_status(s)["decision"] == "DR-020"
    from perturb_eval.models.manifest import ManifestError

    with pytest.raises(ManifestError):
        cw_parity_status("cellwhisperer_v2")
    # the stamped value comes from the config, not from code
    alt = tmp_path / "parity_alt.yaml"
    alt.write_text("cellwhisperer_v1_outcome:\n  parity_status: some_other_status\n"
                   "  systems: [cellwhisperer_v1]\n")
    reg = registry()["systems"]["cellwhisperer_v1"]
    assets, _ = _assets(tmp)
    client = CWClient(url, fw.key, timeout=30.0)
    zs = ZStore(tmp / "z", client, assets, _hgnc(tmp), fw.identity)
    eng = CWEngine("cellwhisperer_v1", reg, WORKER, serving()["cw_tracks"]["generate"], client, zs, fw.identity,
                   report_path=tmp / "parse_alt.jsonl", parity=cw_parity_status("cellwhisperer_v1", alt))
    core = FrontEnd(FrontEndConfig(run_id="r1", system_id="cellwhisperer_v1", system_config_sha256="c" * 64,
                                   model_manifest_sha256="d" * 64, token="t", run_dir=tmp / "run", writer="w1"), eng)
    resp = core.handle(_req(_episode(2, profile_sha=_asset_sha(tmp)), core))
    raw = json.loads((tmp / "run" / resp["native_output_ref"]).read_text())
    assert raw["parity_status"] == "some_other_status" and eng.capabilities()["parity_status"] == "some_other_status"
    rep = [json.loads(x) for x in (tmp / "parse_alt.jsonl").read_text().splitlines()]
    assert rep[-1]["parity_status"] == "some_other_status" and rep[-1]["protocol"] == "pe-cw-protocol-3"
    # default engines stamp the declared status on both tracks (loglik raw record too)
    _, core2 = _make(tmp, fw, url, system="cellwhisperer_v1_loglik", cfg_sha="4" * 64)
    resp = core2.handle(_req(_episode(2, profile_sha=_asset_sha(tmp)), core2, system="cellwhisperer_v1_loglik"))
    raw = json.loads((tmp / "run" / resp["native_output_ref"]).read_text())
    assert raw["parity_status"] == "failed_primary_near_tie"


def test_declared_generate_protocol_matches_code_and_enters_config_hash():
    reg = registry()["systems"]
    cfg = system_config("cellwhisperer_v1", engine_name(reg["cellwhisperer_v1"]))
    assert cfg["track"]["protocol"] == cwp.CW_PROTOCOL_VERSION
    assert cfg["track"]["max_new_tokens_per_conversation"] <= cfg["worker"]["max_new_tokens"]
    assert set(cfg["protocol_sha256"]) >= {"cw_prompting", "cw_engine"}  # source edits change the config hash
    # the parity outcome is provenance, not configuration: it is not part of the system config
    assert "failed_primary_near_tie" not in json.dumps(cfg)


def test_drop_embedding_never_sends_z_and_changes_config_hash(rig):
    fw, url, tmp = rig
    _, core = _make(tmp, fw, url, system="cellwhisperer_v1_noz", cfg_sha="b" * 64)
    resp = core.handle(_req(_episode(4, profile_sha=_asset_sha(tmp)), core, system="cellwhisperer_v1_noz"))
    assert resp["status"] == "ok"
    assert [c[0] for c in fw.calls] == ["/generate"] * 4 and all(c[1]["z_b64"] is None for c in fw.calls)
    raw = json.loads((tmp / "run" / resp["native_output_ref"]).read_text())
    assert raw["t_m03_summary"]["projector_calls"] == [0] * 4 and raw["t_m03_summary"]["n_projector_called"] == 0
    reg = registry()["systems"]
    shas = {s: system_config_sha256(s, engine_name(reg[s])) for s in
            ("cellwhisperer_v1", "cellwhisperer_v1_noz", "cellwhisperer_v1_loglik", "cellwhisperer_v1_loglik_noz")}
    assert len(set(shas.values())) == 4
    # the flag alone (same engine name) changes the hash
    import perturb_eval.models.manifest as mf

    real = mf.registry

    def flipped():
        r = copy.deepcopy(real())
        r["systems"]["cellwhisperer_v1"]["drop_embedding"] = True
        return r

    try:
        mf.registry = flipped
        assert system_config_sha256("cellwhisperer_v1", "cw-generate") != shas["cellwhisperer_v1"]
    finally:
        mf.registry = real


def test_metadata_only_view_is_unsupported_for_every_variant(rig):
    fw, url, tmp = rig
    for s, c in (("cellwhisperer_v1", "1"), ("cellwhisperer_v1_noz", "2"), ("cellwhisperer_v1_loglik", "3")):
        _, core = _make(tmp, fw, url, system=s, cfg_sha=c * 64)
        resp = core.handle(_req(_episode(4, profile_sha=None), core, system=s))
        assert resp["status"] == "unsupported_interface"
    assert fw.calls == []


def test_loglik_track_is_separate_and_deterministic(rig):
    fw, url, tmp = rig
    eng, core = _make(tmp, fw, url, system="cellwhisperer_v1_loglik", cfg_sha="4" * 64)
    assert eng.name == "cw-loglik" and eng.deterministic is True
    resp = core.handle(_req(_episode(3, profile_sha=_asset_sha(tmp)), core, system="cellwhisperer_v1_loglik"))
    assert resp["status"] == "ok"
    assert [c[0] for c in fw.calls] == ["/embed", "/score"]
    body = fw.calls[-1][1]
    assert [it["prefix"] for it in body["items"]] == ["q01:", "q02:", "q03:"]
    a = resp["submission"]["answers"][0]
    assert a["label"] is None and a["probabilities"]["de"] == pytest.approx(1 / (1 + np.exp(-0.5)))
    assert resp["usage"]["generated_tokens"] == 0 and resp["usage"]["prompt_tokens"] == 6 * 300


# ------------------------------------------------------------------------------------------------ served identity
def test_served_identity_matches_and_each_mismatch_is_reported():
    assert check_cw_served(_identity(), LOCK, WORKER) == []
    cases = [
        ("ckpt_sha256", "0" * 64),
        ("tokenizer_model_max_length", 4096),
        ("max_new_tokens", 2048),
        ("conv_mode", "llava_v1"),
        ("decoding", {"do_sample": True, "num_beams": 1, "repetition_penalty": 1.2}),
        ("snapshot", "/elsewhere"),
    ]
    for k, v in cases:
        h = _identity()
        h[k] = v
        assert any(p.startswith(k) for p in check_cw_served(h, LOCK, WORKER)), k
    h = _identity()
    h["files"]["chat/default/model-00001-of-00004.safetensors"]["blob"] = "9" * 64
    assert check_cw_served(h, LOCK, WORKER)
    h = _identity()
    h["code_sha256"]["worker"] = "0" * 64
    assert any("code_sha256.worker" in p for p in check_cw_served(h, LOCK, WORKER))
    h = _identity()
    h["batching"]["generate_max_batch"] = 1
    assert any("generate_max_batch" in p for p in check_cw_served(h, LOCK, WORKER))
    h = _identity()
    h["files"]["extra.bin"] = {"bytes": 1, "blob": None, "sha256": "1" * 64}
    assert any("files differ" in p for p in check_cw_served(h, LOCK, WORKER))


def test_run_predict_hard_stops_on_served_mismatch(rig, monkeypatch):
    from typer.testing import CliRunner

    import perturb_eval.models.manifest as mf
    from perturb_eval.cli import app

    fw, url, tmp = rig
    monkeypatch.setattr(mf, "serve_spec", lambda s: {"path": LOCK["snapshot"], "max_model_len": 2048, "kind": "cw"})
    monkeypatch.setattr(mf, "load_lock", lambda s: LOCK)
    monkeypatch.setattr(mf, "model_manifest_sha256", lambda s: "d" * 64)
    key = tmp / "key"
    key.write_text(fw.key)
    args = ["run", "predict", "--system", "cellwhisperer_v1", "--run-id", "x", "--family", "P01",
            "--base-url", url, "--api-key-file", str(key), "--served-model", "cellwhisperer_v1",
            "--root", str(tmp)]
    fw.identity = {**_identity(), "max_new_tokens": 2048}  # served cap != declared
    r = CliRunner().invoke(app, args)
    assert r.exit_code == 3, r.output
    fw.identity = {**_identity(), "status": "ok"}
    fw.identity["ckpt_sha256"] = "0" * 64
    assert CliRunner().invoke(app, args).exit_code == 3
    r = CliRunner().invoke(app, [("http://127.0.0.1:9" if a == url else a) for a in args])
    assert r.exit_code == 3  # an unreachable worker cannot be verified


# ------------------------------------------------------------------------------------------------ worker helpers
def test_split_generated_eos_and_cap():
    assert cw_worker.split_generated([5, 6, 2, 2], 2, 10) == ([5, 6], "stop", 3)
    assert cw_worker.split_generated([5, 6, 7, 8], 2, 3) == ([5, 6, 7], "length", 3)
    assert cw_worker.split_generated([5, 2], 2, 1) == ([5], "length", 1)


class _FakeRuntime:
    def __init__(self):
        self.batches: list[list[bool]] = []
        self.embeds = 0

    def generate_batch(self, jobs):
        self.batches.append([j["z"] is not None for j in jobs])
        return [{"text": "x", "n": len(jobs)} for _ in jobs]

    def embed(self, ids, vals):
        self.embeds += 1
        return np.zeros(2048, np.float32), {"n": len(ids)}


def test_scheduler_batches_across_requests_by_image_kind_and_caches_z():
    rt = _FakeRuntime()
    sch = cw_worker.Scheduler(rt, max_batch=4, wait_s=0.3)
    out = {}

    def go(i, image):
        out[i] = sch.submit(cw_worker._Job("generate", {"z": np.zeros(2) if image else None}, image), 10)

    ts = [threading.Thread(target=go, args=(i, i % 2 == 0)) for i in range(6)]
    for t in ts:
        t.start()
        time.sleep(0.01)
    for t in ts:
        t.join()
    assert len(out) == 6
    assert all(len(set(b)) == 1 for b in rt.batches)  # never mixes image and text-only prompts
    assert max(len(b) for b in rt.batches) <= 4 and len(rt.batches) < 6
    for _ in range(2):
        r = sch.submit(cw_worker._Job("embed", {"ensembl_ids": ["ENSG1"], "values": [1.0]}), 10)
    assert rt.embeds == 1 and r["z_sha256"]


def test_gpu_job_errors_are_internal_but_validation_errors_stay_4xx():
    class Boom(_FakeRuntime):
        def generate_batch(self, jobs):
            raise ValueError("shape mismatch inside generate")

        def embed(self, ids, vals):
            raise cw_worker.BadRequest("values must be finite and non-negative")

    sch = cw_worker.Scheduler(Boom(), max_batch=2, wait_s=0.01)
    with pytest.raises(cw_worker.JobFailed, match="ValueError: shape mismatch"):
        sch.submit(cw_worker._Job("generate", {"z": None}, False), 10)
    with pytest.raises(cw_worker.BadRequest):
        sch.submit(cw_worker._Job("embed", {"ensembl_ids": ["ENSG1"], "values": [-1.0]}), 10)


def test_client_retries_transient_connection_resets_only(monkeypatch):
    import urllib.error

    from perturb_eval.services import cw_engine
    from perturb_eval.services.engine import EngineUnavailable

    c = CWClient("http://127.0.0.1:9", "k" * 24, retries=2)
    state = {"n": 0, "fail": 2, "exc": ConnectionResetError(104, "Connection reset by peer")}

    class R:
        status = 200

        def read(self):
            return b'{"ok": true}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=None):
        state["n"] += 1
        if state["n"] <= state["fail"]:
            raise state["exc"]
        return R()

    monkeypatch.setattr(c._opener, "open", opener)
    monkeypatch.setattr(cw_engine.time, "sleep", lambda s: None)
    assert c.call("/generate", {}) == (200, {"ok": True}) and c.n_retries == 2
    state.update(n=0, fail=99)  # a reset that persists -> infrastructure
    with pytest.raises(EngineUnavailable):
        c.call("/generate", {})
    assert c.n_retries == 4
    state.update(n=0, fail=1, exc=urllib.error.URLError(TimeoutError("timed out")))  # not transient: no retry
    with pytest.raises(EngineUnavailable):
        c.call("/generate", {})
    assert c.n_retries == 4
    # the worker's listen backlog is deep enough for the in-flight conversation bound
    assert cw_worker.WorkerHTTPServer.request_queue_size >= 4 * serving()["cw_tracks"]["generate"][
        "inflight_conversations"]


def test_worker_module_imports_stdlib_only():
    import subprocess
    import sys

    code = ("import sys; import perturb_eval.engines.cw_worker as w; "
            "bad=[m for m in ('torch','transformers','numpy','pydantic') if m in sys.modules]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=str(Path(cw_worker.__file__).parents[2]))
    assert out.stdout.strip() == "[]"
