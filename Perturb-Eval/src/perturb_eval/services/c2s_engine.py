"""C2S engine: public episode -> tutorial-10 perturbed cell sentences -> rank-model profiles -> answers.

Systems c2s_original_410m, c2s_scale_2b, c2s_scale_27b (frozen; DR-006 exploratory). Same readout as CellGemma
(``ProfileEngine``): Δ̂ per condition over the control asset's gene universe, values for contrasts/interactions,
closed classes through the train-only calibrator (or the fixed uncalibrated map, pilot only), P04 as
``delta_profile`` on the C2S rank-model scale plus ``ranked_genes``. A generation is keyed by (weights, exact prompt,
decoding, budget rule) and stored content-addressed under ``<run>/<system>/profiles/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..hashing import sha256_obj
from ..models import c2s
from ..models.calibration import Calibrator
from ..models.prompting import PublicAssets
from .cellgemma_engine import Profile, ProfileEngine, ProfileSpec, _utc
from .engine import EngineUnavailable

READOUT_VERSION = "pe-c2s-readout-1"


class C2SRuntime:
    def __init__(self, system_id: str, assets_root: Path, cache_dir: Path, manifest_sha256: str,
                 max_model_len: int, base_url: str | None = None, api_key: str | None = None,
                 served_model: str | None = None, decoding: dict[str, Any] | None = None,
                 top_genes: int = c2s.TOP_GENES, timeout_s: float = 1800.0):
        self.system_id = system_id
        self.assets = PublicAssets(assets_root)
        self.asset_index = json.loads((Path(assets_root) / "controls" / "index.json").read_text())
        self.cache_dir = Path(cache_dir)
        self.manifest = manifest_sha256
        self.max_model_len = int(max_model_len)
        self.base_url = base_url.rstrip("/") if base_url else None
        self.api_key = api_key
        self.served_model = served_model
        self.decoding = dict(decoding or c2s.DECODING)
        self.top_genes = int(top_genes)
        self.timeout = timeout_s
        self._ctrl: dict[str, tuple[list[str], c2s.Universe, c2s.RankModel]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._glock = threading.Lock()

    def control(self, handle: str) -> tuple[list[str], c2s.Universe, c2s.RankModel]:
        with self._glock:
            hit = self._ctrl.get(handle)
        if hit is not None:
            return hit
        a = self.assets.get(handle)
        if a is None:
            raise EngineUnavailable(f"control asset {handle} not in the public allowlist")
        syms = [str(s) for s in a["symbols"].tolist()]
        vals = c2s.log1p_values(a["mean_tp10k"])
        seen, genes = set(), []
        for s in syms:
            u = s.upper() if s else ""
            if u and u not in seen:
                seen.add(u)
                genes.append(u)
        rec = (c2s.control_sentence(syms, vals, self.top_genes), c2s.Universe(genes), c2s.fit_rank_model(vals))
        with self._glock:
            self._ctrl[handle] = rec
        return rec

    def spec(self, interventions, handle: str, symbol_of: dict[str, str]) -> ProfileSpec | None:
        text, notes = c2s.perturbation_phrase(interventions, symbol_of)
        if notes["unsupported"] or not text:
            return None
        sentence, _, model = self.control(handle)
        prompt = c2s.build_prompt(text, sentence)
        notes = {**notes, "rank_model": model.to_dict(), "n_control_genes": len(sentence)}
        key = sha256_obj({"v": "pe-c2s-profile-1", "system": self.system_id, "manifest": self.manifest,
                          "asset": handle, "asset_sha256": self.asset_index[handle]["sha256"],
                          "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "decoding": self.decoding,
                          "budget": [c2s.TOKENS_PER_GENE_LIMIT, c2s.EXTRA_TOKENS, self.max_model_len]})
        return ProfileSpec(key, "c2s_rank_model", handle, text, notes)

    def prompt(self, spec: ProfileSpec) -> str:
        return c2s.build_prompt(spec.text, self.control(spec.handle)[0])

    def _path(self, key: str, draw: int, audit: bool) -> Path:
        return self.cache_dir / ("audit" if audit else "profiles") / key[:2] / f"{key}.d{draw}.json"

    def _post(self, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", data=json.dumps(body).encode(), method="POST",
                                     headers={"content-type": "application/json",
                                              "authorization": f"Bearer {self.api_key}"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=self.timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")[:4000]
            try:
                return e.code, json.loads(txt)
            except ValueError:
                return e.code, txt
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            raise EngineUnavailable(f"{type(e).__name__}: {e}") from e

    def generation(self, spec: ProfileSpec, draw: int, audit: bool = False) -> tuple[dict[str, Any], bool]:
        p = self._path(spec.key, draw, audit)
        if p.exists():
            return json.loads(p.read_text()), False
        with self._glock:
            lk = self._locks.setdefault(f"{spec.key}|{draw}|{audit}", threading.Lock())
        with lk:
            if p.exists():
                return json.loads(p.read_text()), False
            if not self.base_url:
                raise EngineUnavailable("profile not in the cache and no C2S server configured")
            prompt = self.prompt(spec)
            n_genes = len(self.control(spec.handle)[0])
            code, tok = self._post("/tokenize", {"model": self.served_model, "prompt": prompt})
            if code != 200 or not isinstance(tok, dict):
                raise EngineUnavailable(f"C2S /tokenize HTTP {code}: {str(tok)[:300]}")
            n_prompt = int(tok["count"])
            budget = c2s.max_new_tokens(n_genes, n_prompt, self.max_model_len)
            seed = int(sha256_obj({"profile": spec.key, "draw": draw, "audit": audit})[:8], 16) % (2 ** 31)
            rec = {"schema": "pe-c2s-generation-1", "key": spec.key, "draw": draw, "audit": audit, "seed": seed,
                   "handle": spec.handle, "text_in": spec.text, "notes": spec.notes,
                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "prompt_tokens": n_prompt,
                   "max_tokens": budget, "created_utc": _utc()}
            if budget < c2s.MIN_NEW_TOKENS:
                rec.update(finish_reason="prompt_too_long", text="", completion_tokens=0, wall_s=0.0)
            else:
                body = {"model": self.served_model, "prompt": prompt, "max_tokens": budget, "n": 1, "seed": seed,
                        **self.decoding}
                t0 = time.monotonic()
                code, j = self._post("/v1/completions", body)
                if code != 200 or not isinstance(j, dict) or not j.get("choices"):
                    raise EngineUnavailable(f"C2S server HTTP {code}: {str(j)[:300]}")
                ch, u = j["choices"][0], j.get("usage") or {}
                rec.update(finish_reason=ch.get("finish_reason"), text=ch.get("text") or "",
                           completion_tokens=u.get("completion_tokens"), wall_s=round(time.monotonic() - t0, 3))
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(rec, sort_keys=True))
            os.replace(tmp, p)
            return rec, True

    def profile(self, spec: ProfileSpec, draw: int, audit: bool = False) -> tuple[Profile, bool]:
        gen, now = self.generation(spec, draw, audit)
        sentence, uni, model = self.control(spec.handle)
        parsed = c2s.parse_sentence(gen["text"], uni)
        delta = c2s.readout(parsed, sentence, uni, model)
        listed = {g: (r, s) for r, (g, s) in enumerate(parsed.ranked)}
        return Profile(spec, draw, gen, delta, parsed, listed, uni), now


class C2SEngine(ProfileEngine):
    def __init__(self, runtime: C2SRuntime, calibrator: Calibrator | None = None, report_path: Path | None = None,
                 hardware: str | None = None):
        super().__init__(runtime, calibrator, report_path, hardware, name=f"{runtime.system_id}-profile",
                         scale="c2s_rank_model_log1p_delta", label=runtime.system_id,
                         readout_version=READOUT_VERSION)


__all__ = ["C2SRuntime", "C2SEngine", "READOUT_VERSION"]
