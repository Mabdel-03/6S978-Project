"""Rank Astra's layer-23 gain edits against a thinking-stop logit proxy."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

from safetensors import safe_open
import torch
from transformers import AutoTokenizer


def analyze(root):
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
    stop_ids = tokenizer.encode("</think>", add_special_tokens=False)
    if len(stop_ids) != 1:
        raise ValueError(f"Expected one thinking-stop token, got {stop_ids}")
    stop_id = stop_ids[0]
    continuations = Counter()
    for source in (2, 4):
        rows = json.loads((root / f"dev-{source:03}.json").read_text(encoding="utf-8"))
        for row in rows:
            if not row["hit_limit"]:
                raise ValueError("The requested source includes a completed response")
            continuations.update(row["ids"][-32:])

    layer = 23
    delta = torch.stack([torch.load(root / f"trace-{i:03}.pt", weights_only=True)[layer] for i in (5, 6, 7)])
    with ExitStack() as stack:
        files = {key: file for path in (root / "model").glob("*.safetensors")
                 for file in [stack.enter_context(safe_open(path, framework="pt", device="cpu"))]
                 for key in file.keys()}
        wd = next(name for name in files if name.endswith(f".layers.{layer}.mlp.down_proj.weight"))
        stored = files[wd].get_tensor(wd)
        unembedding = "lm_head.weight" if "lm_head.weight" in files else next(
            name for name in files if name.endswith("language_model.embed_tokens.weight"))
        rows = files[unembedding].get_slice(unembedding)
        mean = sum(rows[token].float() * count for token, count in continuations.items()) / continuations.total()
        direction = rows[stop_id].float() - mean

    weight = stored.float()
    norms = (delta @ weight.T).norm(dim=1)
    coefficient = (direction @ weight) * delta[:2]
    result = []
    for gain in (0.5, 1.5):
        agreement = (coefficient * (gain - 1)).min(dim=0).values
        for size in (4, 16, 64):
            values, columns = agreement.topk(size)
            if torch.any(values <= 0):
                continue
            base = weight[:, columns]
            difference = (base * gain).to(stored.dtype).float() - base
            output_change = delta[:, columns] @ difference.T
            result.append({"recipe": {"kind": "gain", "layer": layer, "columns": columns.tolist(), "scale": gain},
                           "margin_change": (output_change @ direction).tolist(),
                           "relative_disturbance": (output_change.norm(dim=1) / norms).tolist(),
                           "changed_values": int(difference.count_nonzero())})
    return {"stop_token_id": stop_id, "continuation_tokens": continuations.total(),
            "candidates": sorted(result, key=lambda item: min(item["margin_change"][:2]), reverse=True)}


if __name__ == "__main__":
    result = analyze(Path.cwd())
    Path("stop_diagnostic.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("stop_token_id", result["stop_token_id"], "continuation_tokens", result["continuation_tokens"])
    for item in result["candidates"]:
        recipe = item["recipe"]
        print(len(recipe["columns"]), recipe["scale"], item["changed_values"],
              [round(x, 5) for x in item["margin_change"]], [round(x, 5) for x in item["relative_disturbance"]])
