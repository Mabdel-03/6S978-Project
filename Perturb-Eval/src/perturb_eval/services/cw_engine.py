"""CellWhisperer engine (py3.12 side) for ``cellwhisperer_v1*`` behind the front-end (spec §11.5).

The model runs in a separate py3.10 worker (``engines/cw_worker.py``, env ``pe-cw``) on 127.0.0.1 with a bearer
token; this engine turns one public episode into worker calls and back (protocol: ``models/cw_prompting.py``):

* Z_CW: the episode's single public control profile -> (Ensembl ids, mean_tp10k) -> ``/embed`` (tokenised and
  embedded twice by the worker; the repeat must match). Cached on disk per (asset sha256, HGNC table, checkpoint,
  Geneformer dictionaries, CellWhisperer code) under ``<run>/cellwhisperer/z/``; single-flight per key. The asset's
  file hash must equal the episode's declared ``baseline_inputs[].sha256`` (else infrastructure error).
* track ``generate`` (PRIMARY; protocol 3, DR-020): ONE CONVERSATION PER ANSWERABLE QUERY. Each conversation is a
  ``/generate`` call with the shared header, exactly one query line, the format line and Z as the single ``<image>``;
  the assistant turn is prefilled with that query's id and a colon (parsed as prefix + continuation). The N calls of
  an episode run concurrently through a shared engine-side pool (``inflight_conversations``), so the worker batches
  them with other episodes' conversations. Greedy, cap min(``max_new_tokens_per_conversation``, worker cap, request
  budget) per conversation. The released 2,048-token limit is never lifted and is checked per conversation: a longer
  spliced prompt is refused by the worker (HTTP 422) and that query is dropped as ``context_overflow``; a capped
  generation drops that query as ``max_new_tokens``. The per-query answers are merged (``cw_prompting.merge``):
  ``ok`` if any query is answered; with none, ``length_limit`` when every conversation hit a length limit, else
  ``invalid_output`` / ``no_valid_answers``.
* track ``loglik`` (separate systems; never mixed with generated answers, T-M10): ``/score`` of every closed-class
  query's options -> softmax over per-token mean log-likelihoods -> probabilities.
* ``drop_embedding`` (T-M03 ablation): same weights, template and text; no Z is computed or sent.
* T-M03: every worker response carries projector/LM forward counters; per conversation, Z requests must show the
  projector ran on every row of the batch (8 spliced tokens, rows = batch size, spliced length = declared) and
  drop-embedding requests that it did not, else the whole request is an infrastructure error (never scored). The
  per-conversation counters and a summary are kept in the raw record and the parse report.
* Parity status: every raw record, parse-report line and the predict summary carry ``parity_status`` from
  ``configs/models/parity.yaml`` (block ``cellwhisperer_v1_outcome``, DR-020), never a hard-coded value.

Worker 5xx / 4xx other than 422 / transport errors are infrastructure (``EngineCrashed`` / ``EngineUnavailable`` ->
service_error, never a scored zero).
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from concurrent.futures import ThreadPoolExecutor

from ..hashing import sha256_obj
from ..models import cw_prompting as cwp
from ..models.prompting import PublicAssets
from ..schemas.service import ServiceRequest
from .engine import EngineCrashed, EngineOutput, EngineUnavailable

Z_CACHE_VERSION = "pe-cw-z-1"
BACKEND = "hf-transformers-llava"
WORKER_SRC = Path(__file__).resolve().parents[1] / "engines" / "cw_worker.py"
CW_FAMILIES = ["P01", "P02", "P03", "P05", "P06", "P07", "P08", "P09"]
PARITY_BLOCK = "cellwhisperer_v1_outcome"


def cw_parity_status(system_id: str, path: Path | None = None) -> dict[str, Any]:
    """The declared parity outcome every CellWhisperer result carries (parity.yaml ``cellwhisperer_v1_outcome``)."""
    import yaml

    from ..models.manifest import ManifestError
    from ..paths import CONFIG_DIR

    p = path or CONFIG_DIR / "models" / "parity.yaml"
    blk = (yaml.safe_load(Path(p).read_text()) or {}).get(PARITY_BLOCK) or {}
    if system_id not in (blk.get("systems") or []) or not isinstance(blk.get("parity_status"), str):
        raise ManifestError(f"{p} block {PARITY_BLOCK} declares no parity_status for {system_id}")
    return {"parity_status": blk["parity_status"], "decision": blk.get("decision"),
            "primary_receipt": blk.get("primary_receipt"), "exploratory_receipt": blk.get("exploratory_receipt")}


class CWClient:
    """Loopback HTTP client for the worker (no proxy, bearer token).

    A connection reset or refusal (the request never produced a response) is retried up to ``retries`` times with
    back-off; every retry is counted in ``n_retries`` (reported in the predict summary). Calls have no side effects
    other than the worker's in-memory Z cache, so a retry cannot change an answer beyond batch composition, which is
    already declared non-deterministic. Anything else, or a reset that persists, is ``EngineUnavailable``."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 1800.0, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries
        self.n_retries = 0
        self._nlock = threading.Lock()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, path: str, body: dict[str, Any] | None = None, timeout: float | None = None
             ) -> tuple[int, dict[str, Any] | str]:
        data = None if body is None else json.dumps(body).encode()
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(f"{self.base_url}{path}", data=data,
                                         method="GET" if body is None else "POST",
                                         headers={"content-type": "application/json",
                                                  "authorization": f"Bearer {self.api_key}"})
            try:
                with self._opener.open(req, timeout=timeout or self.timeout) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                txt = e.read().decode("utf-8", "replace")[:4000]
                try:
                    return e.code, json.loads(txt)
                except ValueError:
                    return e.code, txt
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                reason = getattr(e, "reason", e)
                transient = isinstance(reason, (ConnectionResetError, ConnectionRefusedError,
                                                http.client.RemoteDisconnected))
                if not transient or attempt == self.retries:
                    raise EngineUnavailable(f"{type(e).__name__}: {e}") from e
                with self._nlock:
                    self.n_retries += 1
                time.sleep(0.5 * 2 ** attempt)
        raise AssertionError("unreachable")

    def health(self) -> dict[str, Any]:
        code, j = self.call("/health", None, 120.0)
        if code != 200 or not isinstance(j, dict):
            raise EngineUnavailable(f"CellWhisperer worker /health HTTP {code}: {str(j)[:300]}")
        return j


def _err(j: Any) -> str:
    if isinstance(j, dict):
        e = j.get("error", j)
        return str(e.get("message") if isinstance(e, dict) else e)
    return str(j)


def _code(j: Any) -> str | None:
    if isinstance(j, dict) and isinstance(j.get("error"), dict):
        return j["error"].get("code")
    return None


# ------------------------------------------------------------------------------------------ served == declared
def check_cw_served(health: dict[str, Any], lock: dict[str, Any], worker: dict[str, Any]) -> list[str]:
    """Compare the worker's /health identity with the lock and the declared ``cw_worker`` block -> problems."""
    p: list[str] = []

    def eq(name: str, got: Any, want: Any) -> None:
        if got != want:
            p.append(f"{name}: served {got!r} != declared {want!r}")

    eq("status", health.get("status"), "ok")
    eq("worker_version", health.get("worker_version"), worker["worker_version"])
    eq("snapshot", health.get("snapshot"), lock["snapshot"])
    eq("ckpt_sha256", health.get("ckpt_sha256"), lock["revision"])
    files = health.get("files") or {}
    if set(files) != set(lock["files"]):
        p.append(f"snapshot files differ: served-only {sorted(set(files) - set(lock['files']))[:5]}, "
                 f"lock-only {sorted(set(lock['files']) - set(files))[:5]}")
    for rel, rec in sorted(lock["files"].items()):
        got = files.get(rel)
        if got is None:
            continue
        if got.get("bytes") != rec["bytes"]:
            p.append(f"{rel}: bytes {got.get('bytes')} != {rec['bytes']}")
        if rec.get("blob") and got.get("blob") != rec["blob"]:
            p.append(f"{rel}: blob {got.get('blob')} != {rec['blob']}")
        if got.get("sha256") is not None and rec.get("sha256") and got["sha256"] != rec["sha256"]:
            p.append(f"{rel}: sha256 {got['sha256']} != {rec['sha256']}")
        if rel.endswith(".pkl") or rel.endswith(".json") or rel == "cellwhisperer_clip_v1.ckpt":
            if got.get("sha256") is None:
                p.append(f"{rel}: served identity carries no sha256")
    gd = health.get("geneformer_dicts") or {}
    for k in ("token_dictionary.pkl", "gene_median_dictionary.pkl"):
        eq(f"geneformer_dicts.{k}", gd.get(k), lock["files"][f"geneformer/{k}"]["sha256"])
    eq("tokenizer_model_max_length", health.get("tokenizer_model_max_length"), lock["tokenizer_model_max_length"])
    eq("tokenizer_model_max_length(declared)", health.get("tokenizer_model_max_length"),
       worker["tokenizer_model_max_length"])
    eq("projector_type", health.get("projector_type"), lock["mm_projector_type"])
    eq("mm_hidden_size", health.get("mm_hidden_size"), lock["mm_hidden_size"])
    for k in ("max_new_tokens", "num_projector_tokens", "conv_mode", "image_layout", "decoding", "dtype",
              "clip_dtype", "geneformer_max_tokens", "tokenizer_class", "released_tokenizer_padding_side"):
        eq(k, health.get(k), worker[k])
    b = health.get("batching") or {}
    eq("batching.generate_max_batch", b.get("generate_max_batch"), worker["max_batch"])
    eq("batching.score_token_budget", b.get("score_token_budget"), worker["score_token_budget"])
    eq("batching.score_max_batch", b.get("score_max_batch"), worker["score_max_batch"])
    v = health.get("versions") or {}
    for k, want in (worker.get("versions") or {}).items():
        eq(f"versions.{k}", v.get(k), want)
    cs = health.get("code_sha256") or {}
    for k, want in (worker.get("code_sha256") or {}).items():
        eq(f"code_sha256.{k}", cs.get(k), want)
    eq("code_sha256.worker", cs.get("worker"), hashlib.sha256(WORKER_SRC.read_bytes()).hexdigest())
    return p


# ------------------------------------------------------------------------------------------ Z cache
class ZStore:
    """Z_CW per public control asset (content-addressed JSON under ``root``; single-flight per key)."""

    def __init__(self, root: Path, client: CWClient | None, assets: PublicAssets, hgnc, identity: dict[str, Any]):
        self.root = Path(root)
        self.client = client
        self.assets = assets
        self.hgnc = hgnc
        self.ident = {"ckpt_sha256": identity.get("ckpt_sha256"),
                      "geneformer": {k: (identity.get("geneformer_dicts") or {}).get(k)
                                     for k in ("token_dictionary.pkl", "gene_median_dictionary.pkl")},
                      "cellwhisperer_code": (identity.get("code_sha256") or {}).get("cellwhisperer"),
                      "geneformer_code": (identity.get("code_sha256") or {}).get("geneformer"),
                      "geneformer_max_tokens": identity.get("geneformer_max_tokens")}
        self._locks: dict[str, threading.Lock] = {}
        self._glock = threading.Lock()
        self._mem: dict[str, dict[str, Any]] = {}
        self._file_sha: dict[str, str] = {}

    def key(self, asset_sha256: str) -> str:
        return sha256_obj({"v": Z_CACHE_VERSION, "asset_sha256": asset_sha256, "hgnc_sha256": self.hgnc.sha256,
                           **self.ident})

    def _asset_file_sha(self, handle: str) -> str:
        with self._glock:
            hit = self._file_sha.get(handle)
        if hit is None:
            p = self.assets._idx.get(handle)  # noqa: SLF001 - the allowlist index of PublicAssets
            if p is None:
                raise EngineCrashed(f"public control asset {handle} is not in the allowlist")
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 22), b""):
                    h.update(b)
            hit = h.hexdigest()
            with self._glock:
                self._file_sha[handle] = hit
        return hit

    def get(self, handle: str, declared_sha256: str) -> dict[str, Any]:
        sha = self._asset_file_sha(handle)
        if sha != declared_sha256:
            raise EngineCrashed(f"control asset {handle} sha256 {sha} != episode-declared {declared_sha256}")
        key = self.key(sha)
        with self._glock:
            if key in self._mem:
                return self._mem[key]
            lk = self._locks.setdefault(key, threading.Lock())
        with lk:
            with self._glock:
                if key in self._mem:
                    return self._mem[key]
            path = self.root / f"{key}.json"
            if path.exists():
                rec = json.loads(path.read_text())
            else:
                if self.client is None:
                    raise EngineUnavailable("Z_CW not cached and no worker configured")
                asset = self.assets.get(handle)
                if asset is None:
                    raise EngineCrashed(f"public control asset {handle} unreadable")
                pb = cwp.pseudobulk_from_asset(asset, self.hgnc)
                code, j = self.client.call("/embed", {"ensembl_ids": pb.ensembl_ids, "values": pb.values})
                if code != 200 or not isinstance(j, dict) or "z_b64" not in j:
                    raise EngineCrashed(f"CellWhisperer /embed HTTP {code}: {_err(j)[:400]}")
                zb = base64.b64decode(j["z_b64"])
                if len(zb) != 2048 * 4 or hashlib.sha256(zb).hexdigest() != j.get("z_sha256"):
                    raise EngineCrashed("CellWhisperer /embed returned a malformed Z")
                qc = j.get("qc") or {}
                if not qc.get("tokenization_deterministic") or qc.get("embedding_repeat_max_abs_diff", 1) > 1e-5:
                    raise EngineCrashed(f"Z_CW repeat check failed: {qc}")
                rec = {"schema": Z_CACHE_VERSION, "key": key, "handle": handle, "asset_sha256": sha,
                       "hgnc_sha256": self.hgnc.sha256, "identity": self.ident, "z_b64": j["z_b64"],
                       "z_sha256": j["z_sha256"], "qc": qc, "coverage": pb.coverage,
                       "worker_input_sha256": j.get("input_sha256")}
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text(json.dumps(rec, sort_keys=True))
                os.replace(tmp, path)
            if rec.get("key") != key:
                raise EngineCrashed(f"Z cache record {path} names another key")
            with self._glock:
                self._mem[key] = rec
            return rec


# ------------------------------------------------------------------------------------------ engine
class CWEngine:
    def __init__(self, system_id: str, reg: dict[str, Any], worker: dict[str, Any], track_block: dict[str, Any],
                 client: CWClient, zstore: ZStore | None, identity: dict[str, Any],
                 report_path: Path | None = None, hardware: str | None = None, parity: dict[str, Any] | None = None):
        self.system_id = system_id
        self.track = reg["track"]
        self.drop = bool(reg["drop_embedding"])
        if self.track not in ("generate", "loglik"):
            raise ValueError(f"unknown CellWhisperer track {self.track}")
        if not self.drop and zstore is None:
            raise ValueError("a Z system needs a Z store")
        self.name = engine_name(reg)
        self.worker = worker
        self.block = track_block
        self.client = client
        self.z = zstore
        self.identity = identity
        self.report_path = Path(report_path) if report_path else None
        self.hardware = hardware
        self._rlock = threading.Lock()
        self.parity = parity or cw_parity_status(system_id)
        self.parity_status = self.parity["parity_status"]
        self._pool = None
        if self.track == "generate":
            self.conv_cap = int(track_block["max_new_tokens_per_conversation"])
            if not 1 <= self.conv_cap <= int(worker["max_new_tokens"]):
                raise ValueError("max_new_tokens_per_conversation must be in [1, cw_worker.max_new_tokens]")
            self._pool = ThreadPoolExecutor(max_workers=int(track_block["inflight_conversations"]),
                                            thread_name_prefix="cw-conv")
        # greedy batch-of-one generation and fixed-composition scoring are bit-reproducible; cross-request batches
        # (generate, max_batch > 1) are not
        self.deterministic = self.track == "loglik" or int(worker["max_batch"]) == 1

    def capabilities(self) -> dict[str, Any]:
        return {"engine": self.name, "deterministic": self.deterministic, "track": self.track,
                "drop_embedding": self.drop, "protocol": cwp.CW_PROTOCOL_VERSION, "families": CW_FAMILIES,
                "conversations": "one per answerable query" if self.track == "generate" else "one /score per episode",
                "parity_status": self.parity_status,
                "max_new_tokens": self.worker["max_new_tokens"],
                "tokenizer_model_max_length": self.worker["tokenizer_model_max_length"],
                "conv_mode": self.worker["conv_mode"], "decoding": self.worker["decoding"],
                "unsupported": ["metadata_only views (no control transcriptome)", "episodes with >1 control profile",
                                "claims", "numeric_delta / signed_rank / program_activation queries"],
                "worker": {k: self.identity.get(k) for k in ("worker_version", "ckpt_sha256", "snapshot",
                                                              "versions", "device")}}

    def _report(self, rec: dict[str, Any]) -> None:
        if self.report_path is None:
            return
        rec = {**rec, "parity_status": self.parity_status, "protocol": cwp.CW_PROTOCOL_VERSION}
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        with self._rlock, open(self.report_path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    def _usage(self) -> dict[str, Any]:
        return {"prompt_tokens": None, "generated_tokens": None, "reasoning_tokens": 0, "n_calls": 0,
                "native_profile_draws": None, "wall_time_s": None, "peak_memory_mb": None,
                "hardware": self.hardware, "backend": BACKEND, "truncated": False}

    def _unsupported(self, req: ServiceRequest, why: str) -> EngineOutput:
        self._report({"request_id": req.request_id, "episode_id": req.episode.episode_id,
                      "status": "unsupported_interface", "detail": why})
        return EngineOutput("unsupported_interface", None, None, self._usage(), None,
                            sha256_obj({"protocol": cwp.CW_PROTOCOL_VERSION, "engine": self.name}),
                            failure_detail=f"{self.system_id}: {why}")

    def _check_tm03(self, t: dict[str, Any] | None, expected_rows: int | None = None) -> None:
        if not isinstance(t, dict):
            raise EngineCrashed("worker response lacks the T-M03 record")
        n_tok = int(self.worker["num_projector_tokens"])
        if expected_rows is not None and (t.get("spliced_len") is None
                                          or t.get("spliced_len") != t.get("expected_spliced_len")):
            raise EngineCrashed(f"T-M03: first-forward length {t.get('spliced_len')} != expected spliced length "
                                f"{t.get('expected_spliced_len')}")
        if self.drop:
            if t.get("image") or t.get("projector_calls", 0) != 0 or t.get("image_tokens_spliced", 0) != 0:
                raise EngineCrashed(f"T-M03: drop-embedding request reached the projector: {t}")
            return
        if not t.get("image") or int(t.get("projector_calls") or 0) < 1 or t.get("image_tokens_spliced") != n_tok:
            raise EngineCrashed(f"T-M03: Z did not enter the forward pass: {t}")
        shape = t.get("projector_out_shape") or []
        if len(shape) != 3 or shape[1] != n_tok:
            raise EngineCrashed(f"T-M03: projector output shape {shape}")
        bs = t.get("batch_size")
        if bs is not None and (shape[0] != bs or t.get("projector_rows") != bs):
            raise EngineCrashed(f"T-M03: projector saw {t.get('projector_rows')} rows (shape {shape}) for a batch of "
                                f"{bs}")
        zn = t.get("z_input_norm")
        if zn is None or abs(float(zn) - 1.0) > 1e-2:
            raise EngineCrashed(f"T-M03: projector input norm {zn} (Z_CW is L2-normalised)")

    # ------------------------------------------------------------------ predict
    def predict(self, req: ServiceRequest) -> EngineOutput:
        try:
            return self._predict(req)
        except Exception as e:  # infrastructure: the front-end answers service_error; keep the cause for diagnosis
            self._report({"request_id": req.request_id, "episode_id": req.episode.episode_id,
                          "status": "service_error", "detail": f"{type(e).__name__}: {e}"[:2000]})
            raise

    def _predict(self, req: ServiceRequest) -> EngineOutput:
        ep = req.episode
        if ep.output_contract.claims_required:
            return self._unsupported(req, "claims are required; CellWhisperer answers queries only")
        handle, why = cwp.profile_handle(ep)
        if handle is None:
            return self._unsupported(req, why or "no control profile")
        zrec = None
        if not self.drop:
            b = next(b for b in ep.baseline_inputs if b.kind == "profile" and b.handle == handle)
            zrec = self.z.get(handle, b.sha256)  # type: ignore[union-attr]
        if self.track == "generate":
            return self._generate(req, zrec)
        return self._loglik(req, zrec)

    def _zinfo(self, zrec: dict[str, Any] | None) -> dict[str, Any] | None:
        if zrec is None:
            return None
        return {"key": zrec["key"], "z_sha256": zrec["z_sha256"], "handle": zrec["handle"],
                "asset_sha256": zrec["asset_sha256"], "qc": zrec["qc"], "coverage": zrec["coverage"]}

    def _conversation(self, ep, conv: dict[str, Any], zrec: dict[str, Any] | None, cap: int) -> dict[str, Any]:
        """One protocol-3 conversation -> {"query_id", "status", "code", "answers", "report", "record"}."""
        prefix = conv["prefix"]
        body = {"prompt": conv["prompt"], "z_b64": zrec["z_b64"] if zrec else None, "max_new_tokens": cap,
                "assistant_prefix": prefix}
        code, j = self.client.call("/generate", body)
        rec: dict[str, Any] = {"query_id": conv["query_id"], "assistant_prefix": prefix,
                               "prompt_sha256": hashlib.sha256(conv["prompt"].encode()).hexdigest()}
        if code == 422 and _code(j) == "context_overflow":
            e = j["error"] if isinstance(j, dict) else {}
            rec.update(status="length_limit", code="context_overflow", overflow=e, prompt_tokens=e.get("spliced_len"),
                       generated_tokens=0)
            return {"query_id": conv["query_id"], "status": "length_limit", "code": "context_overflow",
                    "answers": [], "report": None, "record": rec}
        if code != 200 or not isinstance(j, dict) or "text" not in j:
            raise EngineCrashed(f"CellWhisperer /generate HTTP {code}: {_err(j)[:500]}")
        if j.get("assistant_prefix") != prefix:
            raise EngineCrashed(f"worker used assistant prefix {j.get('assistant_prefix')!r}, sent {prefix!r}")
        t = j.get("t_m03")
        self._check_tm03(t, expected_rows=1)
        rec.update(text=j["text"], finish_reason=j.get("finish_reason"), t_m03=t,
                   prompt_tokens=j.get("prompt_tokens"), generated_tokens=j.get("generated_tokens"),
                   templated_prompt_sha256=j.get("templated_prompt_sha256"),
                   input_ids_sha256=j.get("input_ids_sha256"), output_ids_sha256=j.get("output_ids_sha256"))
        if j.get("finish_reason") == "length":
            rec.update(status="length_limit", code="max_new_tokens")
            return {"query_id": conv["query_id"], "status": "length_limit", "code": "max_new_tokens",
                    "answers": [], "report": None, "record": rec}
        sub, rep = cwp.parse(prefix + j["text"], ep, [conv["query_id"]])  # reply = prefix + continuation
        rec.update(status=rep.status, code=rep.code, parse=rep.as_dict())
        return {"query_id": conv["query_id"], "status": rep.status, "code": rep.code,
                "answers": sub["answers"] if sub else [], "report": rep, "record": rec}

    def _tm03_summary(self, recs: list[dict[str, Any]]) -> dict[str, Any]:
        ts = [r["t_m03"] for r in recs if r.get("t_m03")]
        bs: dict[str, int] = {}
        for t in ts:
            bs[str(t.get("batch_size"))] = bs.get(str(t.get("batch_size")), 0) + 1
        return {"image": not self.drop, "n_conversations": len(recs), "n_generated": len(ts),
                "projector_calls": [t.get("projector_calls") for t in ts],
                "n_projector_called": sum(1 for t in ts if int(t.get("projector_calls") or 0) >= 1),
                "n_spliced_len_equal": sum(1 for t in ts if t.get("spliced_len") == t.get("expected_spliced_len")),
                "batch_sizes": bs}

    def _generate(self, req: ServiceRequest, zrec: dict[str, Any] | None) -> EngineOutput:
        ep = req.episode
        convs = cwp.conversations(ep, "generate")
        if not convs:
            return self._unsupported(req, "no query kind CellWhisperer can answer")
        cap = min(self.conv_cap, int(self.worker["max_new_tokens"]), int(req.budget.max_generated_tokens))
        xform = sha256_obj({"protocol": cwp.CW_PROTOCOL_VERSION, "endpoint": "/generate",
                            "conversations": [[c["prompt"], c["prefix"]] for c in convs],
                            "z_sha256": zrec["z_sha256"] if zrec else None, "max_new_tokens": cap,
                            "engine": self.name})
        usage = self._usage()
        t0 = time.monotonic()
        futs = [self._pool.submit(self._conversation, ep, c, zrec, cap) for c in convs]  # type: ignore[union-attr]
        try:
            parts = [f.result() for f in futs]
        except BaseException:
            for f in futs:
                f.cancel()
            raise
        recs = [p["record"] for p in parts]
        usage.update(wall_time_s=round(time.monotonic() - t0, 3), n_calls=len(convs),
                     prompt_tokens=int(sum(int(r.get("prompt_tokens") or 0) for r in recs)),
                     generated_tokens=int(sum(int(r.get("generated_tokens") or 0) for r in recs)),
                     truncated=any(p["code"] == "max_new_tokens" for p in parts))
        sub, rep = cwp.merge(ep, parts)
        tm = self._tm03_summary(recs)
        fins = sorted({str(r.get("finish_reason") or r.get("code")) for r in recs})
        finish = fins[0] if len(fins) == 1 else "mixed:" + ",".join(fins)
        raw = json.dumps({"schema": "pe-cw-raw-2", "track": "generate", "engine": self.name,
                          "protocol": cwp.CW_PROTOCOL_VERSION, "parity_status": self.parity_status,
                          "z": self._zinfo(zrec), "max_new_tokens": cap, "conversations": recs, "parse": rep,
                          "t_m03_summary": tm}, sort_keys=True)
        self._report({"request_id": req.request_id, "episode_id": ep.episode_id, "track": "generate",
                      "z_sha256": zrec["z_sha256"] if zrec else None, "prompt_tokens": usage["prompt_tokens"],
                      "generated_tokens": usage["generated_tokens"], "t_m03_summary": tm,
                      "conversations": [{k: r.get(k) for k in ("query_id", "status", "code", "finish_reason",
                                                               "generated_tokens", "t_m03")} for r in recs], **rep})
        if sub is not None:
            return EngineOutput("ok", sub, raw, usage, finish, xform)
        detail = json.dumps({"conversation_status": rep["conversation_status"], "n_other_lines": rep["n_other_lines"],
                             "dropped": dict(list(rep["dropped"].items())[:20])})[:2000]
        return EngineOutput(rep["status"], None, raw, usage, finish, xform, failure_code=rep["code"],
                            failure_detail=detail)

    def _loglik(self, req: ServiceRequest, zrec: dict[str, Any] | None) -> EngineOutput:
        ep = req.episode
        items = cwp.loglik_items(ep)
        if not items:
            return self._unsupported(req, "no closed-class query for the log-likelihood track")
        body = {"items": [{k: it[k] for k in ("prompt", "prefix", "continuations")} for it in items],
                "z_b64": zrec["z_b64"] if zrec else None}
        xform = sha256_obj({"protocol": cwp.CW_PROTOCOL_VERSION, "endpoint": "/score", "items": body["items"],
                            "z_sha256": zrec["z_sha256"] if zrec else None, "length_norm": self.block["length_norm"],
                            "engine": self.name})
        usage = self._usage()
        t0 = time.monotonic()
        code, j = self.client.call("/score", body)
        usage.update(wall_time_s=round(time.monotonic() - t0, 3), n_calls=1, generated_tokens=0)
        base_raw = {"schema": "pe-cw-raw-1", "track": "loglik", "engine": self.name,
                    "protocol": cwp.CW_PROTOCOL_VERSION, "parity_status": self.parity_status, "z": self._zinfo(zrec),
                    "items": [{"query_id": it["query_id"], "prompt_sha256": hashlib.sha256(it["prompt"].encode())
                               .hexdigest(), "prefix": it["prefix"], "continuations": it["continuations"]}
                              for it in items]}
        if code == 422 and _code(j) == "context_overflow":
            e = j["error"] if isinstance(j, dict) else {}
            raw = json.dumps({**base_raw, "overflow": e}, sort_keys=True)
            self._report({"request_id": req.request_id, "episode_id": ep.episode_id, "status": "length_limit",
                          "code": "context_overflow", "spliced_len": e.get("spliced_len")})
            return EngineOutput("length_limit", None, raw, usage, "context_overflow", xform,
                                failure_code="context_overflow",
                                failure_detail=f"scored prompt {e.get('spliced_len')} tokens > released "
                                               f"tokenizer_model_max_length {e.get('limit')} (never truncated)")
        if code != 200 or not isinstance(j, dict) or not isinstance(j.get("scores"), list) \
                or len(j["scores"]) != len(items) \
                or any(len(s) != len(it["continuations"]) for s, it in zip(j["scores"], items)):
            raise EngineCrashed(f"CellWhisperer /score HTTP {code}: {_err(j)[:500]}")
        t = j.get("t_m03")
        self._check_tm03(t)
        usage["prompt_tokens"] = int(sum(int(s["spliced_len"]) for row in j["scores"] for s in row))
        sub, detail = cwp.loglik_submission(ep, items, j["scores"])
        raw = json.dumps({**base_raw, "scores": j["scores"], "t_m03": t}, sort_keys=True)
        n_prefix_bad = sum(1 for row in j["scores"] for s in row if not s.get("prefix_ok"))
        self._report({"request_id": req.request_id, "episode_id": ep.episode_id, "status": "ok" if sub else
                      "invalid_output", "n_items": len(items), "n_answered": len(sub["answers"]) if sub else 0,
                      "n_prefix_merge": n_prefix_bad, "t_m03": t,
                      "z_sha256": zrec["z_sha256"] if zrec else None})
        if sub is None:
            return EngineOutput("invalid_output", None, raw, usage, "stop", xform, failure_code="no_valid_answers",
                                failure_detail="no finite option log-likelihoods")
        return EngineOutput("ok", sub, raw, usage, "stop", xform)


def engine_name(reg: dict[str, Any]) -> str:
    return f"cw-{reg['track']}" + ("-noz" if reg.get("drop_embedding") else "")
