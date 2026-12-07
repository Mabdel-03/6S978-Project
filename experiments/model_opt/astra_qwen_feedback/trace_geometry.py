"""Compare two saved activation contrasts and their MLP output directions."""
import json
from pathlib import Path
import sys

from safetensors import safe_open
import torch


def summarize(root, left_pass, right_pass):
    torch.set_num_threads(1)
    traces = [torch.load(root / f"trace-{i:03}.pt", weights_only=True) for i in (left_pass, right_pass)]
    summary = {}
    for path in sorted((root / "model").glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            for name in checkpoint.keys():
                if ".layers." not in name or not name.endswith(".mlp.down_proj.weight"):
                    continue
                layer = int(name.split(".layers.")[1].split(".")[0])
                weight = checkpoint.get_tensor(name).float()
                activation = torch.stack([trace[layer] for trace in traces])
                projected = activation @ weight.T
                norms = projected.norm(dim=1)
                direction = projected / norms[:, None]
                contributions = (direction @ weight) * activation
                columns = contributions.abs().topk(128, dim=1).indices
                ordered = contributions.gather(1, columns)
                summary[layer] = {
                    "input_norm": activation.norm(dim=1).tolist(),
                    "input_cosine": float(torch.nn.functional.cosine_similarity(*activation, dim=0)),
                    "output_norm": norms.tolist(),
                    "output_cosine": float(torch.nn.functional.cosine_similarity(*projected, dim=0)),
                    "top_signed_fractions": [
                        (ordered[:, :count].sum(dim=1) / norms).tolist() for count in (32, 64, 128)
                    ],
                }
    return summary


if __name__ == "__main__":
    first, second = map(int, sys.argv[1:])
    data = summarize(Path.cwd(), first, second)
    Path(f"geometry-{first:03}-{second:03}.json").write_text(json.dumps(data, indent=2) + "\n")
    print("Layer | inputs/norms, cosine | outputs/norms, cosine | fractions (each trace), x100")
    for layer, record in sorted(data.items()):
        fractions = [round(100 * x) for group in zip(*record["top_signed_fractions"]) for x in group]
        norms = [*record["input_norm"], record["input_cosine"], *record["output_norm"], record["output_cosine"]]
        print(layer, " ".join(f"{x:.2f}" for x in norms), "|", *fractions)
