"""Build the released DNA prompt with cached, pre-projection Evo2 tensors."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/bio-posttrain/BioReason"))
from bioreason.models.dl.chat_template_dl import CHAT_TEMPLATE


class InputBuilder:
    def __init__(self, checkpoint=None, projection=None, device="cuda"):
        self.checkpoint = Path(checkpoint or ROOT / "checkpoints/runtime")
        self.device = device
        self.dtype = torch.bfloat16
        self.metadata = json.loads((self.checkpoint / "dna_model_config.json").read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self.tokenizer.chat_template = CHAT_TEMPLATE
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.pad_id = self.tokenizer.convert_tokens_to_ids("<|dna_pad|>")
        if self.pad_id != 151670:
            raise RuntimeError("Checkpoint DNA pad token does not match the released runner.")
        matrix = None
        for shard in sorted(self.checkpoint.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as stream:
                if "model.embed_tokens.weight" in stream.keys():
                    matrix = stream.get_tensor("model.embed_tokens.weight")
                    break
        if matrix is None:
            raise RuntimeError("Text embedding matrix not found.")
        self.embedding = torch.nn.Embedding.from_pretrained(matrix.to(device=device, dtype=self.dtype), freeze=True)
        self.projection = torch.nn.Linear(self.metadata["dna_hidden_size"], self.metadata["text_hidden_size"])
        state = torch.load(projection or self.checkpoint / "dna_projection.pt", map_location="cpu", weights_only=True)
        self.projection.load_state_dict(state, strict=True)
        self.projection.to(device=device, dtype=self.dtype).eval()
        self.projection.requires_grad_(False)
        self.manifest = json.loads((ROOT / "data/private/cache_manifest.json").read_text())
        self.cache = OrderedDict()

    def raw(self, key):
        if key not in self.cache:
            record = torch.load(ROOT / f"cache/evo2_raw/{key}.pt", map_location="cpu", weights_only=True)
            if record["sequence_sha256"] != key or record["layer"] != self.metadata["dna_embedding_layer"]:
                raise RuntimeError("Cache provenance mismatch.")
            self.cache[key] = record["embedding"].to(device=self.device, dtype=self.dtype)
        self.cache.move_to_end(key)
        while len(self.cache) > 8:
            self.cache.popitem(last=False)
        return self.cache[key]

    @torch.inference_mode()
    def build(self, row, condition="intact", text_row=None):
        source_condition = "intact" if condition == "conflict" else condition
        keys = self.manifest["references"][row["example_id"]][source_condition]
        raw = [self.raw(key) for key in keys]
        lengths = [len(tensor) for tensor in raw]
        content = [{"type": "dna", "text": None}, {"type": "dna", "text": None},
                   {"type": "text", "text": (text_row or row)["question"].strip()}]
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=True)
        for length in lengths:
            if "<|dna_pad|>" not in text:
                raise RuntimeError("Missing DNA placeholder.")
            text = text.replace("<|dna_pad|>", "<|placeholder|>" * length, 1)
        text = text.replace("<|placeholder|>", "<|dna_pad|>")
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(self.device)
        if len(ids) >= 1280 + 2 * self.metadata["max_length_dna"]:
            raise RuntimeError("Prompt exceeds the paper runner's untruncated text limit.")
        mask = ids == self.pad_id
        if int(mask.sum()) != sum(lengths):
            raise RuntimeError("DNA placeholder count differs from cached token count.")
        embeds = self.embedding(ids)
        projected = [self.projection(tensor) for tensor in raw]
        dna = torch.cat(projected, dim=0)
        embeds[mask] = dna
        meta = {"n_prompt_tokens": len(ids), "n_dna_tokens": sum(lengths),
                "dna_sequence_sha256": keys,
                "text_token_sha256": hashlib.sha256(ids[~mask].cpu().numpy().tobytes()).hexdigest(),
                "dna_tensor_sha256": hashlib.sha256(dna.contiguous().view(torch.uint16).cpu().numpy().tobytes()).hexdigest()}
        return ids, embeds, mask, projected, meta
