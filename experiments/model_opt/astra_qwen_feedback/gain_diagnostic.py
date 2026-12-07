"""Measure Astra's proposed gain edits using saved development activations."""
import json
from pathlib import Path

from safetensors import safe_open
import torch


def analyze(root):
    torch.set_num_threads(1)
    traces = [torch.load(root / f"trace-{i:03}.pt", weights_only=True) for i in (5, 6, 7)]
    candidates = []
    for path in sorted((root / "model").glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            for name in checkpoint.keys():
                if ".layers." not in name or not name.endswith(".mlp.down_proj.weight"):
                    continue
                layer = int(name.split(".layers.")[1].split(".")[0])
                stored_weight = checkpoint.get_tensor(name)
                weight = stored_weight.float()
                delta = torch.stack([trace[layer] for trace in traces])
                output = delta @ weight.T
                norm = output.norm(dim=1)
                unit = output / norm[:, None]
                timeout = torch.nn.functional.normalize(unit[:2].mean(0), dim=0)
                residual = unit[2] - (unit[2] @ timeout) * timeout
                residual_norm = residual.norm()
                direction = residual / residual_norm
                coefficient = (direction @ weight) * delta[:2]
                for gain in (0.75, 1.25):
                    agreement = (coefficient * (gain - 1)).min(dim=0).values
                    for count in (4, 16):
                        values, columns = agreement.topk(count)
                        if torch.any(values <= 0):
                            continue
                        original = weight[:, columns]
                        change = (original * gain).to(stored_weight.dtype).float() - original
                        output_change = delta[:, columns] @ change.T
                        motion = (output_change[:2] @ direction) / norm[:2]
                        disturbance = output_change[2].norm() / norm[2]
                        candidates.append({
                            "recipe": {"kind": "gain", "layer": layer, "columns": columns.tolist(), "scale": gain},
                            "completion_residual_norm": float(residual_norm),
                            "timeout_movement": motion.tolist(),
                            "completion_disturbance": float(disturbance),
                            "changed_values": int(change.count_nonzero()),
                            "rank_score": float(motion.min() - disturbance),
                        })
    return sorted(candidates, key=lambda candidate: candidate["rank_score"], reverse=True)


if __name__ == "__main__":
    result = analyze(Path.cwd())
    Path("gain_diagnostic.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for i, item in enumerate(result[:6], start=1):
        values = [item["completion_residual_norm"], *item["timeout_movement"], item["completion_disturbance"]]
        print(i, item["recipe"], "changed", item["changed_values"], "metrics", [round(x, 5) for x in values])
