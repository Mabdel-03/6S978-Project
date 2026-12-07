"""CellWhisperer worker (py3.10, ``$PE/envs/pe-cw``): Z_CW embedding, transcriptome-conditioned generation and
candidate log-likelihood scoring over local HTTP (spec §11.5; systems ``cellwhisperer_v1*``).

Native path (nothing here is a text-only Mistral call):

* **Z_CW**: a pseudobulk (Ensembl ids + values) -> CellWhisperer's released ``GeneformerTranscriptomeProcessor``
  (counts / n_counts x 1e4 / Geneformer gene median, rank descending, truncated at 2,048 tokens) -> the transcriptome
  tower of ``cellwhisperer_clip_v1.ckpt`` (``get_transcriptome_features``), L2-normalised 2,048-d. Tokenised twice and
  embedded twice per request (the repeat must be identical; otherwise the request fails as infrastructure).
* **Chat**: ``LlavaLlamaForCausalLM`` (the checkpoint's own config.json architecture, bf16) with the released
  ``mlp2x_8t_gelu`` projector (Z_CW -> 8 prompt tokens), CellWhisperer's ``mistral_instruct`` conversation template and
  its "question\\n<image>" layout, slow (sentencepiece) tokenizer as in LLaVA training. The released
  ``tokenizer_model_max_length`` (2,048) is NOT lifted: LLaVA would silently truncate a longer spliced prompt, so a
  prompt whose spliced length (text tokens - 1 + 8) exceeds it is refused (HTTP 422 ``context_overflow``).
  Generation is greedy (``do_sample=False``, the checkpoint generation_config sets no sampling), capped at 1,024 new
  tokens (the official worker's cap).
* **Score**: teacher-forced log P(continuation | prompt, assistant prefix) per candidate, summed and per-token mean
  (cw_bench ``Scorer.encode_choice`` layout: context = prompt + " " + prefix, full = context + " " + continuation; only
  the continuation's tokens are scored; prompt-boundary merges are detected and recorded as ``prefix_ok=False``).
* **T-M03**: a forward hook on ``mm_projector`` counts calls and rows (and the L2 norm of each Z row it received) and
  a forward pre-hook on the language model records the spliced input length of the first forward of every batch; each
  response carries these counters so the caller can prove Z entered (or, for the drop-embedding ablation, did not).

Endpoints (127.0.0.1 only, ``Authorization: Bearer <key>`` on every endpoint; the key is read from the file named by
``PE_CW_API_KEY_FILE``, mode 600, written by slurm/pe_cw.sbatch):

  GET  /health    identity: snapshot path, sha256 of the checkpoint and of every snapshot file <= 64 MiB, blob names
                  of the others, tokenizer limits, cap, projector, template, decoding, batching, versions, code digests
  POST /embed     {"ensembl_ids": [...], "values": [...]} -> {"z_b64", "z_sha256", "qc"}
  POST /generate  {"prompt", "z_b64"|null, "max_new_tokens", "assistant_prefix"?} -> {"text" (continuation after the
                  prefix), "finish_reason", "prompt_tokens",
                  "generated_tokens", "t_m03", ...}; 422 {"error": {"code": "context_overflow", ...}}
  POST /score     {"items": [{"prompt", "prefix", "continuations": [...]}], "z_b64"|null} -> per-continuation logps

Generation requests are batched ACROSS concurrent requests (same image/no-image kind, up to ``--max-batch``, left
padding); a batch of one is bit-reproducible, larger batches are not (declared: engine ``deterministic`` is False when
``max_batch > 1``). Scoring batches only the items of one request (fixed composition per request).

This module must import under py3.10 with stdlib only at import time; torch/transformers/cellwhisperer/llava are
imported by ``Runtime`` after the environment (offline HF cache inside the snapshot, CellWhisperer project root) is set.

Ported pieces (provenance): ``_drop_cache_position`` and the scoring layout from bio_reasoning
``src/bioreason/systems/cellwhisperer/runtime.py`` (itself adapted from bio-mirage ``llava_scoring.py``
@467d7d08, MIT); the generation call follows CellWhisperer's LLaVA fork ``llava/serve/model_worker.py`` @59a00c2
(``tokenizer_image_token``, ``pad_token_id=eos``) without its sampling/repetition-penalty web defaults.

    PE_CW_API_KEY_FILE=... python -m perturb_eval.engines.cw_worker --snapshot <locked snapshot> --port P
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

WORKER_VERSION = "pe-cw-worker-1"
IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
CONV_MODE = "mistral_instruct"
IMAGE_LAYOUT = "question_newline_image"
GENEFORMER_MAX_TOKENS = 2048
SMALL_FILE_BYTES = 64 * 1024 * 1024
DEFAULT_CAP = 1024
PROJECTOR_RE = re.compile(r"^mlp(\d+)x_(\d+)t_gelu$")


class ContextOverflow(ValueError):
    def __init__(self, spliced_len: int, limit: int):
        super().__init__(f"spliced prompt length {spliced_len} exceeds the released tokenizer_model_max_length {limit}")
        self.spliced_len, self.limit = spliced_len, limit


class BadRequest(ValueError):
    pass


class JobFailed(RuntimeError):
    """A GPU job raised; always an internal (500) error, whatever the original exception type."""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def z_to_b64(z) -> str:
    import numpy as np

    return base64.b64encode(np.ascontiguousarray(z, dtype="<f4").tobytes()).decode()


def z_from_b64(s: str):
    import numpy as np

    z = np.frombuffer(base64.b64decode(s), dtype="<f4")
    if z.shape != (2048,) or not np.all(np.isfinite(z)):
        raise BadRequest(f"z must be 2,048 finite float32 values, got shape {z.shape}")
    return z


def split_generated(tokens: list[int], eos_id: int, cap: int) -> tuple[list[int], str, int]:
    """New tokens of one row -> (tokens to decode, finish_reason, generated token count incl. EOS).

    Rows of a batch that finished early are padded with EOS (``pad_token_id = eos``), so the first EOS marks the end;
    a row without EOS within its own cap hit the cap (greedy decoding is causal, so cutting a longer batch row at the
    row's cap equals generating it with that cap)."""
    toks = tokens[:cap]
    if eos_id in toks:
        e = toks.index(eos_id)
        return toks[:e], "stop", e + 1
    return toks, "length", len(toks)


def code_digest(pkg_dir: Path) -> str:
    """sha256 over the sorted (relative path, bytes) of every .py file of an installed package."""
    h = hashlib.sha256()
    for p in sorted(pkg_dir.rglob("*.py")):
        h.update(str(p.relative_to(pkg_dir)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def prepare_env(snapshot: Path) -> None:
    """Offline, telemetry-free, and the HF hub cache is the snapshot's (BioBERT for the CLIP text tower). Must run
    before torch/transformers/huggingface_hub are imported (they read these at import)."""
    os.environ["HF_HUB_CACHE"] = str(snapshot / "hf_hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _drop_cache_position(cls) -> None:
    """transformers >= 4.38 passes ``cache_position`` to ``forward`` during generation; LLaVA's
    LlavaLlamaForCausalLM.forward does not accept it. Llama recomputes it when absent, so it is dropped.
    (Ported verbatim from bio_reasoning src/bioreason/systems/cellwhisperer/runtime.py.)"""
    import functools

    if getattr(cls, "_cw_drops_cache_position", False):
        return
    original = cls.forward

    @functools.wraps(original)  # transformers validates generate kwargs against the signature
    def forward(self, *args, cache_position=None, **kwargs):
        return original(self, *args, **kwargs)

    cls.forward = forward
    cls._cw_drops_cache_position = True


class Runtime:
    """The locked CellWhisperer release in one process (one GPU). Not thread-safe: the server's GPU thread owns it."""

    def __init__(self, snapshot: Path, max_new_tokens_cap: int = DEFAULT_CAP, device: str = "cuda",
                 load_chat: bool = True, hash_files: bool = True):
        self.snap = Path(snapshot).resolve()
        self.cap = int(max_new_tokens_cap)
        self.device = device
        prepare_env(self.snap)
        self.project_root = self._project_root()
        os.chdir(self.project_root)  # CellWhisperer reads ./config.yaml at import (PROJECT_ROOT = its resolved parent)
        import numpy as np
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.np, self.torch = np, torch
        t0 = time.time()
        from cellwhisperer import config as cw_config
        from cellwhisperer.utils.model_io import load_cellwhisperer_model

        if Path(cw_config.config["PROJECT_ROOT"]).resolve() != self.project_root.resolve():
            raise RuntimeError(f"CellWhisperer PROJECT_ROOT {cw_config.config['PROJECT_ROOT']} != {self.project_root}")
        if not cw_config.get_path(["paths", "ensembl_gene_symbol_map"]).exists():  # else BioMart (network)
            raise RuntimeError("resources/ensembl_gene_symbol_map.csv not visible under PROJECT_ROOT")
        pl_model, _tok, processor = load_cellwhisperer_model(str(self.snap / "cellwhisperer_clip_v1.ckpt"))
        self.clip = pl_model.model
        self.processor = getattr(processor, "transcriptome_processor", processor)
        self._check_geneformer_dicts()
        self.load_s = {"clip": round(time.time() - t0, 1)}
        self.model = None
        if load_chat:
            t1 = time.time()
            self._load_chat()
            self.load_s["chat"] = round(time.time() - t1, 1)
        self.files = self._snapshot_files(hash_files)
        self._tm03: dict[str, Any] = {}

    def _project_root(self) -> Path:
        """A private CellWhisperer project root: a REAL copy of the locked config.yaml (CellWhisperer derives
        PROJECT_ROOT from the resolved config path, which for the content-addressed snapshot would be the blob store)
        plus a symlink to the locked, read-only ``resources``. Anything CellWhisperer writes (e.g. its frozen-model
        cache under results/) lands here, never in the snapshot; a fresh root per process means no output is ever
        served from a stale cache."""
        import shutil
        import tempfile

        src = self.snap / "cw_root"
        work = Path(tempfile.mkdtemp(prefix="pe-cw-root-", dir=os.environ.get("TMPDIR") or None))
        shutil.copyfile(src / "config.yaml", work / "config.yaml")
        (work / "resources").symlink_to(src / "resources", target_is_directory=True)
        if sha256_file(work / "config.yaml") != sha256_file(src / "config.yaml"):
            raise RuntimeError("config.yaml copy differs from the locked file")
        # CellWhisperer's FrozenCachedModel (locked towers) reads a pickle cache from CELLWHISPERER_CACHE at init;
        # point it at this empty private root so no output can come from a cache written elsewhere
        os.environ["CELLWHISPERER_CACHE"] = str(work / "results" / "cache")
        return work

    # ------------------------------------------------------------------ identity
    def _check_geneformer_dicts(self) -> None:
        import pickle

        import geneformer.tokenizer as gt

        tk = self.processor.tokenizer
        with open(self.snap / "geneformer" / "token_dictionary.pkl", "rb") as f:
            tok_locked = pickle.load(f)
        with open(self.snap / "geneformer" / "gene_median_dictionary.pkl", "rb") as f:
            med_locked = pickle.load(f)
        if tk.gene_token_dict != tok_locked or tk.gene_median_dict != med_locked:
            raise RuntimeError("Geneformer dictionaries loaded by the processor differ from the locked snapshot copies")
        self.geneformer_dicts = {"token_dictionary.pkl": sha256_file(Path(gt.TOKEN_DICTIONARY_FILE)),
                                 "gene_median_dictionary.pkl": sha256_file(Path(gt.GENE_MEDIAN_FILE)),
                                 "loaded_from": str(Path(gt.TOKEN_DICTIONARY_FILE).parent)}

    def _snapshot_files(self, hash_files: bool) -> dict[str, dict[str, Any]]:
        out = {}
        for p in sorted(self.snap.rglob("*")):
            if p.is_dir():
                continue
            real = p.resolve()
            n = real.stat().st_size
            rel = str(p.relative_to(self.snap))
            rec = {"bytes": n, "blob": real.name if p.is_symlink() else None, "sha256": None}
            if hash_files and (n <= SMALL_FILE_BYTES or rel == "cellwhisperer_clip_v1.ckpt"):
                rec["sha256"] = sha256_file(real)
            out[rel] = rec
        return out

    def _load_chat(self) -> None:
        torch = self.torch
        from llava import conversation as conversation_lib
        from llava.mm_utils import tokenizer_image_token
        from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
        from transformers import AutoTokenizer

        chat = self.snap / "chat" / "default"
        cfg = json.loads((chat / "config.json").read_text())
        if cfg["architectures"][0] != "LlavaLlamaForCausalLM":
            raise RuntimeError(f"unexpected chat architecture {cfg['architectures']}")
        conversation_lib.default_conversation = conversation_lib.conv_templates[CONV_MODE]  # as cw_bench / LLaVA eval
        self.conversation_lib, self.tokenizer_image_token = conversation_lib, tokenizer_image_token
        self.tokenizer = AutoTokenizer.from_pretrained(str(chat), use_fast=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.unk_token
        self.model = LlavaLlamaForCausalLM.from_pretrained(str(chat), torch_dtype=torch.bfloat16,
                                                           low_cpu_mem_usage=True).to(self.device).eval()
        c = self.model.config
        m = PROJECTOR_RE.match(str(c.mm_projector_type))
        if not m:
            raise RuntimeError(f"unexpected projector {c.mm_projector_type}")
        self.num_projector_tokens = int(m.group(2))
        if c.mm_hidden_size != 2048 or getattr(c, "mm_use_im_start_end", False):
            raise RuntimeError("unexpected multimodal config (mm_hidden_size / mm_use_im_start_end)")
        self.limit = c.tokenizer_model_max_length  # released 2,048; never lifted
        if not isinstance(self.limit, int) or self.limit <= 0:
            raise RuntimeError(f"released tokenizer_model_max_length missing: {self.limit!r}")
        self.released_padding_side = getattr(c, "tokenizer_padding_side", "right")
        _drop_cache_position(type(self.model))
        self.model.get_model().mm_projector.register_forward_hook(self._projector_hook)
        self.model.get_model().register_forward_pre_hook(self._lm_prehook, with_kwargs=True)

    # ------------------------------------------------------------------ T-M03 hooks
    def _tm03_reset(self) -> None:
        self._tm03 = {"projector_calls": 0, "projector_rows": 0, "projector_out_shape": None, "z_input_norms": [],
                      "lm_forward_calls": 0, "first_forward_seq_len": None, "first_forward_row_lens": None}

    def _projector_hook(self, module, inputs, output) -> None:
        x = inputs[0]
        t = self._tm03
        t["projector_calls"] = t.get("projector_calls", 0) + 1
        t["projector_rows"] = t.get("projector_rows", 0) + int(x.shape[0])
        t["projector_out_shape"] = [int(s) for s in output.shape]
        t.setdefault("z_input_norms", []).extend(float(v) for v in x.float().norm(dim=-1).tolist())

    def _lm_prehook(self, module, args, kwargs) -> None:
        t = self._tm03
        t["lm_forward_calls"] = t.get("lm_forward_calls", 0) + 1
        if t.get("first_forward_seq_len") is not None:
            return
        emb = kwargs.get("inputs_embeds")
        ids = kwargs.get("input_ids", args[0] if args else None)
        ref = emb if emb is not None else ids
        if ref is None:
            return
        t["first_forward_seq_len"] = int(ref.shape[1])
        am = kwargs.get("attention_mask")
        t["first_forward_row_lens"] = ([int(v) for v in am.sum(dim=1).tolist()] if am is not None
                                       else [int(ref.shape[1])] * int(ref.shape[0]))

    # ------------------------------------------------------------------ Z_CW
    def tokenize_adata(self, adata):
        out = self.processor(adata.copy(), return_tensors="pt", padding=True)
        toks, lens = out["expression_tokens"], out["expression_token_lengths"]
        return [toks[i, : int(lens[i])].cpu().numpy().astype("int64") for i in range(toks.shape[0])]

    def embed_tokens(self, token_arrays, batch_size: int = 32):
        np, torch = self.np, self.torch
        from cellwhisperer.jointemb.geneformer_model import PAD_TOKEN_ID

        out = []
        dev = next(self.clip.parameters()).device
        with torch.no_grad():
            for i in range(0, len(token_arrays), batch_size):
                batch = token_arrays[i: i + batch_size]
                lens = [max(1, len(t)) for t in batch]
                mat = np.full((len(batch), max(lens)), PAD_TOKEN_ID, dtype=np.int64)
                for r, t in enumerate(batch):
                    mat[r, : len(t)] = t
                et = torch.as_tensor(mat, dtype=torch.long, device=dev)
                el = torch.as_tensor(lens, dtype=torch.long, device=dev)
                _, z = self.clip.get_transcriptome_features(expression_tokens=et, expression_token_lengths=el)
                z = z / z.norm(dim=-1, keepdim=True)
                out.append(z.float().cpu().numpy())
        return np.concatenate(out, 0)

    def pseudobulk_adata(self, ensembl_ids: list[str], values: list[float]):
        import anndata
        import pandas as pd
        import scipy.sparse as sp

        np = self.np
        if len(ensembl_ids) != len(values) or not ensembl_ids:
            raise BadRequest("ensembl_ids and values must be non-empty and aligned")
        if len(set(ensembl_ids)) != len(ensembl_ids):
            raise BadRequest("duplicate ensembl ids (the caller deduplicates)")
        x = np.asarray(values, dtype=np.float32)
        if not np.all(np.isfinite(x)) or (x < 0).any():
            raise BadRequest("values must be finite and non-negative")
        var = pd.DataFrame(index=pd.Index([str(e) for e in ensembl_ids], name=None))
        var["ensembl_id"] = [str(e) for e in ensembl_ids]
        return anndata.AnnData(X=sp.csr_matrix(x[None, :]), obs=pd.DataFrame(index=["pseudobulk"]), var=var)

    def embed(self, ensembl_ids: list[str], values: list[float]) -> tuple[Any, dict[str, Any]]:
        np = self.np
        ad = self.pseudobulk_adata(ensembl_ids, values)
        t1 = self.tokenize_adata(ad)[0]
        t2 = self.tokenize_adata(ad)[0]
        if not np.array_equal(t1, t2):
            raise RuntimeError("Geneformer tokenization is not deterministic for this input")
        z1 = self.embed_tokens([t1])[0]
        z2 = self.embed_tokens([t2])[0]
        rep = float(np.abs(z1 - z2).max())
        if rep > 1e-5:
            raise RuntimeError(f"Z_CW repeat differs by {rep}")
        tk = self.processor.tokenizer
        vals = np.asarray(values, dtype=np.float64)
        in_vocab = np.array([bool(tk.genelist_dict.get(e, False)) for e in ensembl_ids])
        nz_vocab = int(((vals > 0) & in_vocab).sum())
        qc = {"n_input_genes": len(ensembl_ids), "n_in_geneformer_vocab": int(in_vocab.sum()),
              "n_nonzero_in_vocab": nz_vocab, "n_tokens": int(len(t1)),
              "truncated_at_2048": bool(nz_vocab > GENEFORMER_MAX_TOKENS),
              "tokens_sha256": hashlib.sha256(np.ascontiguousarray(t1, dtype="<i8").tobytes()).hexdigest(),
              "tokenization_deterministic": True, "embedding_repeat_max_abs_diff": rep,
              "z_norm": float(np.linalg.norm(z1))}
        return z1.astype(np.float32), qc

    # ------------------------------------------------------------------ chat prompt
    def prompt_text(self, user: str, image: bool) -> str:
        conv = self.conversation_lib.conv_templates[CONV_MODE].copy()
        conv.append_message(conv.roles[0], f"{user}\n<image>" if image else user)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    def encode_prompt(self, user: str, image: bool, prefix: str = "") -> tuple[list[int], int, str]:
        """Templated prompt ids; an optional assistant prefix starts the assistant turn (layout as cw_bench
        ``encode_choice``: prompt.rstrip() + " " + prefix) and generation continues after it."""
        if "<image>" in user or "<image>" in prefix:
            raise BadRequest("the prompt may not contain the <image> placeholder")
        if len(prefix) > 64 or "\n" in prefix:
            raise BadRequest("assistant prefix must be one short line")
        text = self.prompt_text(user, image)
        if prefix.strip():
            text = text.rstrip() + " " + prefix.strip()
        ids = self.tokenizer_image_token(text, self.tokenizer, IMAGE_TOKEN_INDEX)
        n_img = sum(1 for t in ids if t == IMAGE_TOKEN_INDEX)
        if n_img != (1 if image else 0):
            raise RuntimeError(f"{n_img} image placeholders in the tokenized prompt")
        spliced = len(ids) + (self.num_projector_tokens - 1 if image else 0)
        if spliced > self.limit:
            raise ContextOverflow(spliced, self.limit)
        return ids, spliced, text

    def encode_choice(self, user: str, prefix: str, continuation: str, image: bool) -> dict[str, Any]:
        torch = self.torch
        if "<image>" in user:
            raise BadRequest("the user prompt may not contain the <image> placeholder")
        ctx = self.prompt_text(user, image).rstrip() + " " + prefix.strip()
        full = ctx + " " + continuation.strip()
        ctx_ids = self.tokenizer_image_token(ctx, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        ids = self.tokenizer_image_token(full, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        k = len(ctx_ids)
        prefix_ok = len(ids) > k and bool(torch.equal(ids[:k], ctx_ids))
        if not prefix_ok:  # tokenization merged across the boundary: score from the first change
            k = int(next(i for i in range(min(len(ids), len(ctx_ids))) if ids[i] != ctx_ids[i]))
        labels = torch.full_like(ids, IGNORE_INDEX)
        labels[k:] = ids[k:]
        n_img = int((ids == IMAGE_TOKEN_INDEX).sum())
        if n_img != (1 if image else 0):
            raise RuntimeError(f"{n_img} image placeholders in the tokenized choice")
        spliced = len(ids) + (self.num_projector_tokens - 1 if image else 0)
        if spliced > self.limit:
            raise ContextOverflow(spliced, self.limit)
        return {"input_ids": ids, "labels": labels, "n_answer_tokens": int(len(ids) - k), "prefix_ok": prefix_ok,
                "prompt_token_count": int(k), "spliced_len": int(spliced)}

    # ------------------------------------------------------------------ generate
    def generate_batch(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """jobs: {"ids", "spliced", "z" (np|None), "cap"}; all with or all without z."""
        torch, np = self.torch, self.np
        image = jobs[0]["z"] is not None
        if any((j["z"] is not None) != image for j in jobs):
            raise RuntimeError("a generation batch mixes image and text-only prompts")
        B = len(jobs)
        L = max(len(j["ids"]) for j in jobs)
        pad = self.tokenizer.pad_token_id
        input_ids = torch.full((B, L), pad, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)
        for r, j in enumerate(jobs):  # left padding (no padding at all for a batch of one)
            input_ids[r, L - len(j["ids"]):] = torch.tensor(j["ids"], dtype=torch.long)
            attn[r, L - len(j["ids"]):] = 1
        input_ids, attn = input_ids.to(self.device), attn.to(self.device)
        imgs = None
        if image:
            imgs = torch.from_numpy(np.stack([j["z"] for j in jobs]).astype(np.float32)).to(
                self.device, dtype=self.model.dtype)
        cap = max(int(j["cap"]) for j in jobs)
        self._tm03_reset()
        self.model.config.tokenizer_padding_side = "left" if B > 1 else self.released_padding_side
        try:
            with torch.inference_mode():
                out = self.model.generate(input_ids, images=imgs, attention_mask=attn, do_sample=False, num_beams=1,
                                          max_new_tokens=cap, use_cache=True,
                                          pad_token_id=self.tokenizer.eos_token_id)
        finally:
            self.model.config.tokenizer_padding_side = self.released_padding_side
        tm = dict(self._tm03)
        eos = self.tokenizer.eos_token_id
        res = []
        for r, j in enumerate(jobs):
            toks, finish, n_gen = split_generated(out[r].tolist(), eos, int(j["cap"]))
            text = self.tokenizer.decode(toks, skip_special_tokens=True)
            row_len = (tm.get("first_forward_row_lens") or [None] * B)[r]
            t_m03 = {"image": image, "batch_size": B, "projector_calls": tm.get("projector_calls", 0),
                     "projector_rows": tm.get("projector_rows", 0), "projector_out_shape": tm.get("projector_out_shape"),
                     "image_tokens_spliced": self.num_projector_tokens if image else 0,
                     "z_input_norm": (tm.get("z_input_norms") or [None] * B)[r] if image else None,
                     "spliced_len": row_len, "expected_spliced_len": j["spliced"],
                     "lm_forward_calls": tm.get("lm_forward_calls", 0)}
            res.append({"text": text, "finish_reason": finish, "generated_tokens": n_gen,
                        "prompt_tokens": j["spliced"], "t_m03": t_m03,
                        "output_ids_sha256": hashlib.sha256(json.dumps(toks).encode()).hexdigest()})
        return res

    # ------------------------------------------------------------------ score
    def score_items(self, items: list[dict[str, Any]], z, token_budget: int = 24000,
                    max_batch: int = 64) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Teacher-forced answer log-likelihoods; batches only these items (fixed composition), right padding."""
        torch, np = self.torch, self.np
        image = z is not None
        order = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]))
        out: list[dict[str, Any] | None] = [None] * len(items)
        self._tm03_reset()
        img_row = None
        if image:
            img_row = torch.from_numpy(np.asarray(z, dtype=np.float32)[None]).to(self.device, dtype=self.model.dtype)
        k = 0
        n_batches = 0
        while k < len(order):
            b = 1
            while (k + b < len(order) and b < max_batch
                   and (b + 1) * (len(items[order[k + b]]["input_ids"]) + self.num_projector_tokens) <= token_budget):
                b += 1
            batch = order[k: k + b]
            with torch.inference_mode():
                res = self._score_forward([items[i] for i in batch], img_row)
            for i, r in zip(batch, res):
                out[i] = r
            k += b
            n_batches += 1
        tm = dict(self._tm03)
        t_m03 = {"image": image, "projector_calls": tm.get("projector_calls", 0),
                 "projector_rows": tm.get("projector_rows", 0), "projector_out_shape": tm.get("projector_out_shape"),
                 "image_tokens_spliced": self.num_projector_tokens if image else 0,
                 "z_input_norm": (tm.get("z_input_norms") or [None])[0] if image else None,
                 "n_items": len(items), "n_forward_batches": n_batches, "lm_forward_calls": tm.get("lm_forward_calls", 0)}
        return out, t_m03  # type: ignore[return-value]

    def _score_forward(self, batch: list[dict[str, Any]], img_row) -> list[dict[str, Any]]:
        torch = self.torch
        from transformers import LlamaForCausalLM

        pad = self.tokenizer.pad_token_id
        maxlen = max(len(it["input_ids"]) for it in batch)
        B = len(batch)
        ids = torch.full((B, maxlen), pad, dtype=torch.long)
        labels = torch.full((B, maxlen), IGNORE_INDEX, dtype=torch.long)
        attn = torch.zeros((B, maxlen), dtype=torch.long)
        for r, it in enumerate(batch):
            x = it["input_ids"]
            ids[r, : len(x)] = x
            labels[r, : len(x)] = it["labels"]
            attn[r, : len(x)] = 1
        ids, labels, attn = ids.to(self.device), labels.to(self.device), attn.to(self.device)
        self.model.config.tokenizer_padding_side = "right"
        try:
            if img_row is not None:
                img = img_row.expand(B, -1)
                (_, position_ids, attn2, _, inputs_embeds, labels2) = \
                    self.model.prepare_inputs_labels_for_multimodal(ids, None, attn, None, labels, img)
                outp = LlamaForCausalLM.forward(self.model, inputs_embeds=inputs_embeds, attention_mask=attn2,
                                                position_ids=position_ids, use_cache=False, return_dict=True)
                logits, lab = outp.logits, labels2
            else:
                outp = LlamaForCausalLM.forward(self.model, input_ids=ids, attention_mask=attn, use_cache=False,
                                                return_dict=True)
                logits, lab = outp.logits, labels
        finally:
            self.model.config.tokenizer_padding_side = self.released_padding_side
        tgt = lab[:, 1:]
        valid = tgt != IGNORE_INDEX
        res = []
        for r in range(B):
            pos = torch.nonzero(valid[r], as_tuple=False).flatten()
            lg = logits[r, pos, :].float()
            lp = torch.log_softmax(lg, dim=-1).gather(1, tgt[r, pos].unsqueeze(1)).squeeze(1)
            if len(pos) != batch[r]["n_answer_tokens"]:
                raise RuntimeError("answer-token count mismatch after splicing")
            res.append({"logp_sum": float(lp.sum()), "logp_mean": float(lp.mean()), "n_tokens": int(len(pos)),
                        "prefix_ok": bool(batch[r]["prefix_ok"]), "spliced_len": int(batch[r]["spliced_len"])})
        return res

    # ------------------------------------------------------------------ identity
    def identity(self, max_batch: int, score_budget: int, score_max_batch: int) -> dict[str, Any]:
        import importlib.metadata as md

        import geneformer
        import llava
        import torch
        import transformers

        import cellwhisperer

        mir = {}
        for name, mod in (("geneformer", geneformer), ("UCE", sys.modules.get("UCE"))):
            if mod is None:
                continue
            root = Path(mod.__file__).resolve().parents[1]
            pin = root / ".pe_mirror"
            mir[name] = {"path": str(root), "pin": pin.read_text().strip() if pin.exists() else None}
        c = self.model.config if self.model is not None else None
        return {
            "status": "ok", "worker_version": WORKER_VERSION, "snapshot": str(self.snap),
            "project_root": str(self.project_root),
            "files": self.files, "ckpt_sha256": self.files["cellwhisperer_clip_v1.ckpt"]["sha256"],
            "geneformer_dicts": self.geneformer_dicts,
            "tokenizer_model_max_length": c.tokenizer_model_max_length if c else None,
            "tokenizer_max_length": getattr(self.tokenizer, "model_max_length", None) if c else None,
            "max_position_embeddings": c.max_position_embeddings if c else None,
            "max_new_tokens": self.cap, "projector_type": c.mm_projector_type if c else None,
            "num_projector_tokens": self.num_projector_tokens if c else None,
            "mm_hidden_size": c.mm_hidden_size if c else None, "conv_mode": CONV_MODE, "image_layout": IMAGE_LAYOUT,
            "decoding": {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0},
            "dtype": str(self.model.dtype) if c else None,
            "clip_dtype": str(next(self.clip.parameters()).dtype), "geneformer_max_tokens": GENEFORMER_MAX_TOKENS,
            "tokenizer_class": type(self.tokenizer).__name__ if c else None,
            "released_tokenizer_padding_side": self.released_padding_side if c else None,
            "batching": {"generate_max_batch": max_batch, "generate_padding": "left (batches > 1 only)",
                         "score_token_budget": score_budget, "score_max_batch": score_max_batch,
                         "score_padding": "right, items of one request only"},
            "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
                         "transformers": transformers.__version__, "llava": md.version("llava"),
                         "cellwhisperer": md.version("cellwhisperer")},
            "code_sha256": {"cellwhisperer": code_digest(Path(cellwhisperer.__file__).parent),
                            "llava": code_digest(Path(llava.__file__).parent),
                            "geneformer": code_digest(Path(geneformer.__file__).parent),
                            "worker": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
            "mirrors": mir, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "load_s": self.load_s}


# ---------------------------------------------------------------------------------------------- server
class _Job:
    __slots__ = ("kind", "payload", "image", "done", "result", "error")

    def __init__(self, kind: str, payload: dict[str, Any], image: bool = False):
        self.kind, self.payload, self.image = kind, payload, image
        self.done = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None


class Scheduler:
    """One GPU thread; generation jobs of the same kind are batched across concurrent requests."""

    def __init__(self, rt: Runtime | Any, max_batch: int, wait_s: float = 0.05, score_budget: int = 24000,
                 score_max_batch: int = 64):
        self.rt, self.max_batch, self.wait_s = rt, max(1, int(max_batch)), wait_s
        self.score_budget, self.score_max_batch = score_budget, score_max_batch
        self.pending: deque[_Job] = deque()
        self.cond = threading.Condition()
        self.z_cache: dict[str, tuple[Any, dict[str, Any]]] = {}
        threading.Thread(target=self._loop, daemon=True, name="cw-gpu").start()

    def submit(self, job: _Job, timeout: float) -> Any:
        with self.cond:
            self.pending.append(job)
            self.cond.notify_all()
        if not job.done.wait(timeout):
            raise TimeoutError("worker timeout")
        if isinstance(job.error, (BadRequest, ContextOverflow)):
            raise job.error
        if job.error is not None:  # anything else raised on the GPU thread is internal, never a 4xx
            raise JobFailed(f"{job.kind} job failed: {type(job.error).__name__}: {job.error}") from job.error
        return job.result

    def _take_batch(self) -> list[_Job]:
        with self.cond:
            while not self.pending:
                self.cond.wait()
            first = self.pending.popleft()
            batch = [first]
            if first.kind != "generate" or self.max_batch == 1:
                return batch
            deadline = time.monotonic() + self.wait_s
            while len(batch) < self.max_batch:
                for j in list(self.pending):
                    if j.kind == "generate" and j.image == first.image:
                        self.pending.remove(j)
                        batch.append(j)
                        if len(batch) >= self.max_batch:
                            break
                rem = deadline - time.monotonic()
                if len(batch) >= self.max_batch or rem <= 0:
                    break
                self.cond.wait(rem)
            return batch

    def _loop(self) -> None:
        while True:
            batch = self._take_batch()
            try:
                self._run(batch)
            except BaseException as e:  # noqa: BLE001 - every job gets an answer
                print(f"[cw-worker] {batch[0].kind} batch of {len(batch)} failed: {type(e).__name__}: {e}\n"
                      f"{traceback.format_exc(limit=12)}", file=sys.stderr, flush=True)
                for j in batch:
                    if not j.done.is_set():
                        j.error = e
                        j.done.set()

    def _run(self, batch: list[_Job]) -> None:
        kind = batch[0].kind
        if kind == "embed":
            j = batch[0]
            p = j.payload
            key = hashlib.sha256(json.dumps([p["ensembl_ids"], p["values"]]).encode()).hexdigest()
            if key not in self.z_cache:
                self.z_cache[key] = self.rt.embed(p["ensembl_ids"], p["values"])
            z, qc = self.z_cache[key]
            j.result = {"z_b64": z_to_b64(z), "z_sha256": hashlib.sha256(z.astype("<f4").tobytes()).hexdigest(),
                        "qc": qc, "input_sha256": key}
            j.done.set()
            return
        if kind == "score":
            j = batch[0]
            j.result = self.rt.score_items(j.payload["items"], j.payload["z"], self.score_budget, self.score_max_batch)
            j.done.set()
            return
        try:
            res = self.rt.generate_batch([j.payload for j in batch])
        except Exception as e:  # noqa: BLE001 - an OOM in a large batch retries one by one
            if len(batch) == 1 or "out of memory" not in str(e).lower():
                raise
            self.rt.torch.cuda.empty_cache()
            res = [self.rt.generate_batch([j.payload])[0] for j in batch]
        for j, r in zip(batch, res):
            j.result = r
            j.done.set()


class WorkerHTTPServer(ThreadingHTTPServer):
    """Loopback server with a deep listen backlog: protocol 3 opens many concurrent /generate connections, and the
    default backlog (5) overflowed on a compute node, where the kernel reset the excess connections
    (smoke-cw-protocol3-20261207 attempts 1-2: ConnectionResetError, no worker-side error)."""

    request_queue_size = 512
    daemon_threads = True


def make_handler(sched: Scheduler, token: bytes, identity: dict[str, Any], timeout_s: float):
    rt = sched.rt
    enc_lock = threading.Lock()  # prompt tokenization runs on request threads

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # noqa: D401 - quiet
            pass

        def _send(self, code: int, obj: Any) -> None:
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _auth(self) -> bool:
            h = self.headers.get("authorization", "")
            ok = h.startswith("Bearer ") and hmac.compare_digest(h[7:].encode(), token)
            if not ok:
                self._send(401, {"error": {"code": "unauthorized", "message": "bad or missing bearer token"}})
            return ok

        def do_GET(self):  # noqa: N802
            if not self._auth():
                return
            if self.path == "/health":
                return self._send(200, identity)
            return self._send(404, {"error": {"code": "not_found", "message": self.path}})

        def do_POST(self):  # noqa: N802
            if not self._auth():
                return
            try:
                n = int(self.headers.get("content-length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/embed":
                    res = sched.submit(_Job("embed", {"ensembl_ids": list(body["ensembl_ids"]),
                                                      "values": [float(v) for v in body["values"]]}), timeout_s)
                    return self._send(200, res)
                if self.path == "/generate":
                    z = z_from_b64(body["z_b64"]) if body.get("z_b64") else None
                    prefix = str(body.get("assistant_prefix") or "")
                    with enc_lock:
                        ids, spliced, text = rt.encode_prompt(str(body["prompt"]), z is not None, prefix)
                    cap = int(body.get("max_new_tokens") or rt.cap)
                    if not 1 <= cap <= rt.cap:
                        raise BadRequest(f"max_new_tokens must be in [1, {rt.cap}]")
                    res = sched.submit(_Job("generate", {"ids": ids, "spliced": spliced, "z": z, "cap": cap},
                                            z is not None), timeout_s)
                    res = {**res, "templated_prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                           "input_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                           "max_new_tokens": cap, "limit": rt.limit, "assistant_prefix": prefix.strip()}
                    return self._send(200, res)
                if self.path == "/score":
                    z = z_from_b64(body["z_b64"]) if body.get("z_b64") else None
                    enc, index = [], []
                    with enc_lock:
                        for qi, it in enumerate(body["items"]):
                            for ci, c in enumerate(it["continuations"]):
                                enc.append(rt.encode_choice(str(it["prompt"]), str(it["prefix"]), str(c),
                                                            z is not None))
                                index.append((qi, ci))
                    scores, t_m03 = sched.submit(_Job("score", {"items": enc, "z": z}), timeout_s)
                    out = [[None] * len(it["continuations"]) for it in body["items"]]
                    for (qi, ci), s in zip(index, scores):
                        out[qi][ci] = s
                    return self._send(200, {"scores": out, "t_m03": t_m03, "limit": rt.limit})
                return self._send(404, {"error": {"code": "not_found", "message": self.path}})
            except ContextOverflow as e:
                return self._send(422, {"error": {"code": "context_overflow", "message": str(e),
                                                  "spliced_len": e.spliced_len, "limit": e.limit}})
            except (BadRequest, KeyError, TypeError, ValueError) as e:
                print(f"[cw-worker] 400 {self.path} {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                return self._send(400, {"error": {"code": "bad_request", "message": f"{type(e).__name__}: {e}"}})
            except TimeoutError as e:
                print(f"[cw-worker] 504 {self.path} {e}", file=sys.stderr, flush=True)
                return self._send(504, {"error": {"code": "timeout", "message": str(e)}})
            except Exception as e:  # noqa: BLE001 - infrastructure; the caller never scores it
                tb = traceback.format_exc(limit=5)
                print(f"[cw-worker] 500 {type(e).__name__}: {e}\n{tb}", file=sys.stderr, flush=True)
                return self._send(500, {"error": {"code": "internal", "message": f"{type(e).__name__}: {e}"}})

    return H


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_CAP)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--batch-wait-s", type=float, default=0.05)
    ap.add_argument("--score-token-budget", type=int, default=24000)
    ap.add_argument("--score-max-batch", type=int, default=64)
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    a = ap.parse_args(argv)
    key_file = os.environ.get("PE_CW_API_KEY_FILE")
    if not key_file:
        raise SystemExit("PE_CW_API_KEY_FILE is not set")
    kp = Path(key_file)
    if kp.stat().st_mode & 0o077:
        raise SystemExit(f"{kp} must not be readable by group/others")
    token = kp.read_text().strip().encode()
    if len(token) < 16:
        raise SystemExit("API key too short")
    t0 = time.time()
    rt = Runtime(Path(a.snapshot), a.max_new_tokens)
    ident = rt.identity(a.max_batch, a.score_token_budget, a.score_max_batch)
    sched = Scheduler(rt, a.max_batch, a.batch_wait_s, a.score_token_budget, a.score_max_batch)
    srv = WorkerHTTPServer(("127.0.0.1", a.port), make_handler(sched, token, ident, a.timeout_s))
    print(f"[cw-worker] {WORKER_VERSION} ready on 127.0.0.1:{a.port} after {time.time() - t0:.0f}s "
          f"(cap {rt.cap}, limit {rt.limit}, projector {ident['projector_type']}, batch {a.max_batch})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
