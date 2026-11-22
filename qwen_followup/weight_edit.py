"""One frozen, label-free Qwen input-embedding ablation and its matched control.

This module never loads a checkpoint, reads benchmark files, or runs a forward.
Callers supply the original model/tokenizer and *original dev question strings*.
Only the input lookup is replaced; the original, potentially tied output weight
is retained. Do not call ``tie_weights`` or resize/train the model in a context.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import torch
from torch import nn


MODEL_ID = "Qwen/Qwen3-1.7B-Base"
GENES = ("MET", "NRAS", "PRNP", "PSAP", "RET", "VHL")
CONTROL_SEED = 0
VARIANTS = ("original", "gene_ablation", "random_sign")
_FORMAT = "qwen-input-gene-ablation-v1"
_GENE_PATTERN = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(GENES) + r")(?![A-Za-z0-9_])")
_PAYLOAD_KEYS = ("token_ids", "original_rows", "ablation_delta", "random_sign_delta")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    """Hash stored bits, dtype and shape, bounding host copies to 4M elements."""
    digest = hashlib.sha256(_json_bytes({"dtype": str(value.dtype), "shape": list(value.shape)}))
    flat = value.detach().contiguous().view(-1)
    for start in range(0, flat.numel(), 4 * 1024 * 1024):
        block = flat[start:start + 4 * 1024 * 1024].cpu().contiguous()
        digest.update(block.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _weight_modules(model: nn.Module):
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if not isinstance(embedding, nn.Embedding) or head is None:
        raise TypeError("Expected an ordinary input nn.Embedding and an output head.")
    if embedding.max_norm is not None:
        raise ValueError("In-place max_norm renormalization is unsupported.")
    for name, weight in (("input", embedding.weight), ("output", head.weight)):
        if weight.device.type == "meta" or weight.ndim != 2 or not weight.is_floating_point():
            raise ValueError(f"The {name} weight must be a materialized floating-point matrix.")
    return embedding, head


def _same_storage(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (left.device == right.device and
            left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr())


def _storage_signature(value: torch.Tensor):
    return (value.device, value.untyped_storage().data_ptr(), value.storage_offset(), tuple(value.stride()))


def _observed_hashes(embedding: nn.Embedding, head: nn.Module):
    input_hash = _tensor_sha256(embedding.weight)
    output_hash = input_hash if head.weight is embedding.weight else _tensor_sha256(head.weight)
    return input_hash, output_hash


@dataclass(frozen=True)
class FrozenEditProposal:
    """Sparse CPU payload; tensor and manifest mutation is detected on every use."""

    manifest: Mapping[str, Any]
    token_ids: torch.Tensor
    original_rows: torch.Tensor
    ablation_delta: torch.Tensor
    random_sign_delta: torch.Tensor

    @property
    def proposal_sha256(self) -> str:
        return self.manifest["proposal_sha256"]

    def payload(self):
        return {key: getattr(self, key) for key in _PAYLOAD_KEYS}

    def validate(self) -> None:
        manifest = dict(self.manifest)
        expected_hash = manifest.pop("proposal_sha256", None)
        if hashlib.sha256(_json_bytes(manifest)).hexdigest() != expected_hash:
            raise ValueError("Frozen proposal manifest was changed.")
        if (manifest["format"] != _FORMAT or manifest["source_partition"] != "dev" or
                manifest["expected_checkpoint"] != MODEL_ID or
                manifest["fixed_gene_names"] != list(GENES) or
                manifest["control_seed"] != CONTROL_SEED or manifest["label_fitted"] is not False):
            raise ValueError("Proposal differs from the predeclared experiment.")
        for key, value in self.payload().items():
            if value.device.type != "cpu" or _tensor_sha256(value) != manifest["tensor_sha256"][key]:
                raise ValueError(f"Frozen sparse tensor differs: {key}.")
        ids = self.token_ids.tolist()
        if (self.token_ids.dtype != torch.int64 or self.token_ids.ndim != 1 or
                not ids or ids != sorted(set(ids)) or ids != manifest["token_ids"] or
                ids[0] < 0 or ids[-1] >= manifest["embedding_shape"][0]):
            raise ValueError("Invalid frozen token support.")
        shape = (len(ids), manifest["embedding_shape"][1])
        if tuple(self.original_rows.shape) != shape or str(self.original_rows.dtype) != manifest["stored_dtype"]:
            raise ValueError("Original sparse rows have the wrong shape or stored dtype.")
        original = self.original_rows.double()
        if not torch.isfinite(original).all():
            raise ValueError("Nonfinite original embedding rows.")
        if self.ablation_delta.dtype != torch.float64 or self.random_sign_delta.dtype != torch.float64:
            raise ValueError("Sparse deltas must preserve float64 stored differences.")
        if not torch.equal(self.ablation_delta, -original):
            raise ValueError("The ablation must zero the original selected rows exactly.")
        if (self.random_sign_delta.shape != self.ablation_delta.shape or
                not torch.equal(self.random_sign_delta.abs(), self.ablation_delta.abs()) or
                not torch.equal(self.random_sign_delta != 0, self.ablation_delta != 0)):
            raise ValueError("Control support or coordinate magnitudes differ from the ablation.")
        for delta in (self.ablation_delta, self.random_sign_delta):
            target = (original + delta).to(self.original_rows.dtype)
            if not torch.isfinite(target).all() or not torch.equal(target.double() - original, delta):
                raise ValueError("Delta is not exact after casting to the original stored dtype.")


def prepare_proposal(model: nn.Module, tokenizer: Any, dev_questions: Sequence[str], *,
                     source_partition: str = "dev") -> FrozenEditProposal:
    """Freeze observed gene-token rows, an exact zero ablation and seed-0 signs.

    Questions must be the original dev question strings, before prompt wrapping;
    no labels, row dictionaries, DNA strings or held-out data are consumed here.
    Every fixed gene must appear at least once. Token IDs are the union of tokens
    overlapping whole gene mentions in their actual dev-question contexts.
    """
    if source_partition != "dev":
        raise ValueError("Only the dev population may prepare an edit.")
    if isinstance(dev_questions, (str, bytes)) or not isinstance(dev_questions, Sequence):
        raise TypeError("Pass a sequence of original dev question strings.")
    questions = tuple(dev_questions)
    if not questions or any(not isinstance(question, str) or not question.strip() for question in questions):
        raise ValueError("Dev questions must be nonempty strings, without row metadata or labels.")
    embedding, head = _weight_modules(model)
    per_gene = {gene: set() for gene in GENES}
    question_hashes, tokenization_hashes = [], []
    question_token_sets = []
    for question in questions:
        encoded = tokenizer(question, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        if len(ids) != len(offsets) or any(not isinstance(token_id, int) for token_id in ids):
            raise ValueError("Expected unbatched fast-tokenizer IDs and character offsets.")
        for match in _GENE_PATTERN.finditer(question):
            selected = {token_id for token_id, (start, end) in zip(ids, offsets)
                        if start < match.end() and end > match.start()}
            if not selected:
                raise ValueError("A gene mention has no overlapping tokenizer tokens.")
            per_gene[match.group()].update(selected)
        question_hashes.append(_sha_text(question))
        tokenization_hashes.append(hashlib.sha256(_json_bytes(list(ids))).hexdigest())
        question_token_sets.append(set(ids))
    if any(not values for values in per_gene.values()):
        missing = [gene for gene, values in per_gene.items() if not values]
        raise ValueError(f"The dev question set is missing fixed genes: {missing}.")
    selected_ids = sorted(set().union(*per_gene.values()))
    if selected_ids[0] < 0 or selected_ids[-1] >= embedding.num_embeddings:
        raise ValueError("Tokenizer IDs fall outside the original embedding.")
    token_ids = torch.tensor(selected_ids, dtype=torch.int64)
    original_rows = embedding.weight.detach().index_select(0, token_ids.to(embedding.weight.device)).cpu().clone()
    if not torch.isfinite(original_rows).all():
        raise ValueError("Selected original embedding rows contain nonfinite values.")
    ablation_delta = -original_rows.double()
    generator = torch.Generator(device="cpu").manual_seed(CONTROL_SEED)
    # Draw once, in sorted-token-ID / embedding-coordinate order, only on the
    # ablation's nonzero support. No rejection, fitting, strength or seed search.
    support = ablation_delta != 0
    count = int(support.sum())
    if not count:
        raise ValueError("The fixed gene-token rows have no nonzero editable values.")
    signs = torch.randint(0, 2, (count,), generator=generator, dtype=torch.int64) * 2 - 1
    random_sign_delta = torch.zeros_like(ablation_delta)
    random_sign_delta[support] = ablation_delta[support].abs() * signs.double()
    input_hash, output_hash = _observed_hashes(embedding, head)
    payload = dict(token_ids=token_ids, original_rows=original_rows,
                   ablation_delta=ablation_delta, random_sign_delta=random_sign_delta)
    source = getattr(getattr(model, "config", None), "_name_or_path", None)
    manifest = {
        "format": _FORMAT, "expected_checkpoint": MODEL_ID, "observed_config_source": source,
        "torch_version": str(torch.__version__), "control_rng": "torch.Generator(device='cpu')",
        "tokenizer_source": str(getattr(tokenizer, "name_or_path", "")),
        "source_partition": "dev", "label_fitted": False, "fixed_gene_names": list(GENES),
        "control_seed": CONTROL_SEED, "control_draw_order": "sorted token IDs, row-major nonzero coordinates",
        "question_count": len(questions), "unique_question_count": len(set(questions)),
        "original_question_sha256": question_hashes, "question_token_ids_sha256": tokenization_hashes,
        "gene_token_ids": {gene: sorted(values) for gene, values in per_gene.items()},
        "token_ids": selected_ids, "token_text": {str(i): tokenizer.decode([i]) for i in selected_ids},
        "dev_question_fraction_with_selected_tokens": sum(bool(values.intersection(selected_ids))
                                                          for values in question_token_sets) / len(questions),
        "embedding_shape": list(embedding.weight.shape), "stored_dtype": str(embedding.weight.dtype),
        "original_input_embedding_sha256": input_hash, "original_output_head_sha256": output_hash,
        "original_input_output_share_storage": _same_storage(embedding.weight, head.weight),
        "changed_input_weight_values": count, "total_input_weight_values": embedding.weight.numel(),
        "percentage_input_weight_values_changed": 100.0 * count / embedding.weight.numel(),
        "delta_frobenius_norm": float(ablation_delta[support].norm()),
        "matched_stored_support": True, "matched_stored_coordinate_magnitudes": True,
        "derivation": "Zero fixed dev gene-name token input rows; one seed-0 random-sign delta with identical stored support and coordinatewise absolute values.",
        "tensor_sha256": {key: _tensor_sha256(value) for key, value in payload.items()},
    }
    manifest["proposal_sha256"] = hashlib.sha256(_json_bytes(manifest)).hexdigest()
    proposal = FrozenEditProposal(manifest=manifest, **payload)
    proposal.validate()
    return proposal


def save_proposal(proposal: FrozenEditProposal, directory: str | Path) -> dict[str, str]:
    """Write sparse tensors and an auditable manifest, refusing replacement."""
    proposal.validate()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensor_path, manifest_path = directory / "sparse_delta.pt", directory / "proposal.json"
    if tensor_path.exists() or manifest_path.exists():
        raise FileExistsError("A frozen proposal artifact already exists; refusing replacement.")
    with tensor_path.open("xb") as stream:
        torch.save(proposal.payload(), stream)
    document = {"manifest": dict(proposal.manifest), "tensor_file": tensor_path.name,
                "tensor_file_sha256": _file_sha256(tensor_path)}
    with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return {"manifest": str(manifest_path), "tensors": str(tensor_path),
            "proposal_sha256": proposal.proposal_sha256}


def load_proposal(directory: str | Path) -> FrozenEditProposal:
    """Load the single frozen artifact with safe tensor loading and hash checks."""
    directory = Path(directory)
    document = json.loads((directory / "proposal.json").read_text(encoding="utf-8"))
    if document["tensor_file"] != "sparse_delta.pt":
        raise ValueError("Unexpected sparse tensor filename.")
    tensor_path = directory / "sparse_delta.pt"
    if _file_sha256(tensor_path) != document["tensor_file_sha256"]:
        raise ValueError("Frozen sparse tensor file hash differs.")
    payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or set(payload) != set(_PAYLOAD_KEYS):
        raise ValueError("Unexpected frozen sparse payload.")
    proposal = FrozenEditProposal(manifest=document["manifest"], **payload)
    proposal.validate()
    return proposal


class InstalledInputVariant:
    """One-use context; ``report`` includes enter and exit preservation checks."""

    def __init__(self, model: nn.Module, proposal: FrozenEditProposal, variant: str):
        if variant not in VARIANTS:
            raise ValueError(f"Variant must be one of {VARIANTS}.")
        self.model, self.proposal, self.variant = model, proposal, variant
        self.report: dict[str, Any] = {}
        self._entered = False
        self._replacement = None

    def __enter__(self):
        if self._entered:
            raise RuntimeError("An input edit context may be entered only once.")
        self.proposal.validate()
        embedding, head = _weight_modules(self.model)
        input_hash, output_hash = _observed_hashes(embedding, head)
        manifest = self.proposal.manifest
        if (input_hash != manifest["original_input_embedding_sha256"] or
                output_hash != manifest["original_output_head_sha256"] or
                _same_storage(embedding.weight, head.weight) != manifest["original_input_output_share_storage"]):
            raise ValueError("Every arm must start from the independent, unedited original model weights.")
        self._original_input, self._head = embedding, head
        self._original_weight, self._head_weight = embedding.weight, head.weight
        self._input_storage = _storage_signature(embedding.weight)
        self._head_storage = _storage_signature(head.weight)
        # Clone on the current device. The old input Parameter remains attached
        # to lm_head when the published checkpoint has tied embeddings.
        replacement = nn.Embedding.from_pretrained(
            embedding.weight.detach().clone(), freeze=True, padding_idx=embedding.padding_idx,
            norm_type=embedding.norm_type, scale_grad_by_freq=embedding.scale_grad_by_freq,
            sparse=embedding.sparse)
        replacement.train(embedding.training)
        if (_same_storage(replacement.weight, embedding.weight) or
                _same_storage(replacement.weight, head.weight) or
                not torch.equal(replacement.weight, embedding.weight)):
            raise RuntimeError("The separate input embedding failed exact-copy isolation.")
        if self.variant != "original":
            delta = (self.proposal.ablation_delta if self.variant == "gene_ablation"
                     else self.proposal.random_sign_delta)
            target = (self.proposal.original_rows.double() + delta).to(
                device=replacement.weight.device, dtype=replacement.weight.dtype)
            ids = self.proposal.token_ids.to(replacement.weight.device)
            with torch.no_grad():
                replacement.weight.index_copy_(0, ids, target)
        self._replacement = replacement
        self._entered = True
        try:
            self.model.set_input_embeddings(replacement)
            if (self.model.get_input_embeddings() is not replacement or
                    self.model.get_output_embeddings() is not head or head.weight is not self._head_weight):
                raise RuntimeError("Installing an input embedding unexpectedly changed the output head.")
        except BaseException:
            self.model.set_input_embeddings(embedding)
            self._replacement = None
            raise
        self.report.update({"variant": self.variant, "proposal_sha256": self.proposal.proposal_sha256,
                            "separate_input_copy_exact_before_edit": True,
                            "input_output_storage_independent": True,
                            "output_head_object_unchanged_on_install": True,
                            "input_baseline_sha256": input_hash, "output_head_baseline_sha256": output_hash})
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        embedding, head = self._original_input, self._head
        active_input_was_expected = self.model.get_input_embeddings() is self._replacement
        try:
            self.model.set_input_embeddings(embedding)
        finally:
            self._replacement = None
        current_head = self.model.get_output_embeddings()
        input_hash, head_hash = _observed_hashes(embedding, current_head)
        checks = {
            "active_input_was_expected": active_input_was_expected,
            "original_input_module_restored": self.model.get_input_embeddings() is embedding,
            "original_input_weight_object_unchanged": embedding.weight is self._original_weight,
            "original_input_storage_unchanged": _storage_signature(embedding.weight) == self._input_storage,
            "original_input_weights_unchanged": input_hash == self.proposal.manifest["original_input_embedding_sha256"],
            "output_head_module_unchanged": current_head is head,
            "output_head_weight_object_unchanged": current_head.weight is self._head_weight,
            "output_head_storage_unchanged": _storage_signature(current_head.weight) == self._head_storage,
            "output_head_weights_unchanged": head_hash == self.proposal.manifest["original_output_head_sha256"],
        }
        self.report.update({"exit_checks": checks, "restored_input_sha256": input_hash,
                            "exit_output_head_sha256": head_hash})
        if not all(checks.values()):
            raise RuntimeError(f"Input edit preservation check failed: {checks}")
        return False


def install_variant(model: nn.Module, proposal: FrozenEditProposal, variant: str) -> InstalledInputVariant:
    """Return ``with install_variant(...) as edit:``; installation starts on enter.

    Supported variants are ``original``, ``gene_ablation`` and ``random_sign``.
    Each context clones the unchanged baseline input weight independently and
    restores its original module on exit, including exceptions. ``edit.report``
    is JSON serializable after exit. No output-head setter or tying is invoked.
    """
    return InstalledInputVariant(model, proposal, variant)
