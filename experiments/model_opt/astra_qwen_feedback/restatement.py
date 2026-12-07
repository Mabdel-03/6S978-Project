"""Combine local development restatement contrasts for Astra's projection probe."""
import json
from pathlib import Path

from safetensors import safe_open
import torch


def analyze(run):
    torch.set_num_threads(1)
    traces = {i: torch.load(run / f"trace-{i:03}.pt", weights_only=True)
              for i in (5, 33, 34, 35, 36)}
    closures = []
    for i in (11, 12):
        x = torch.load(run / f"closure-{i:03}.pt", weights_only=True)["activation"].float()
        closures.append(x[32:-1].mean(0) - x[:32].mean(0))
    combined, metrics = {}, {}
    cosine = torch.nn.functional.cosine_similarity
    for path in sorted((run / "model").glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as file:
            for name in file.keys():
                if ".layers." not in name or not name.endswith(".mlp.down_proj.weight"):
                    continue
                layer = int(name.split(".layers.")[1].split(".")[0])
                stored = file.get_tensor(name)
                weight = stored.float()
                rows = torch.stack((traces[34][layer] - traces[33][layer],
                                    traces[36][layer] - traces[35][layer]))
                projected = rows @ weight.T
                lengths = projected.norm(dim=1)
                if lengths.min() < 1e-6:
                    continue
                joint = (rows / lengths[:, None]).mean(0)
                combined[layer] = joint
                output = weight @ joint
                direction = output / output.norm()
                columns = ((direction @ weight) * joint).abs().topk(64).indices
                effects = []
                for count in (32, 64):
                    support = columns[:count]
                    original = weight[:, support]
                    proposal = original - .5 * direction[:, None] * (direction @ original)[None, :]
                    change = proposal.to(stored.dtype).float() - original
                    downstream = rows[:, support] @ change.T
                    removed = -(downstream * projected).sum(dim=1) / lengths.square()
                    relative = downstream.norm(dim=1) / lengths
                    effects.append([*removed.tolist(), *relative.tolist()])
                data = {"input_norms": rows.norm(dim=1).tolist(),
                        "input_cosine": float(cosine(*rows, dim=0)),
                        "output_norms": lengths.tolist(),
                        "output_cosine": float(cosine(*projected, dim=0)),
                        "trace5_cosine": float(cosine(output, weight @ traces[5][layer], dim=0)),
                        "effects": effects}
                if layer == 23:
                    data["closure_cosines"] = [float(cosine(output, weight @ x, dim=0)) for x in closures]
                metrics[layer] = data
    torch.save(combined, run / "trace-100.pt")
    (run / "restatement_geometry.json").write_text(json.dumps(metrics, indent=2) + "\n")
    for layer, x in sorted(metrics.items()):
        summary = [*x["input_norms"], x["input_cosine"], *x["output_norms"],
                   x["output_cosine"], x["trace5_cosine"]]
        effects = [round(100 * y) for group in x["effects"] for y in group]
        print(layer, *(round(y, 2) for y in summary), "|", *effects)
    print("Closure cosines in layer 23", metrics[23]["closure_cosines"])


if __name__ == "__main__":
    analyze(Path.cwd())
