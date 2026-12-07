"""Estimate combined column edits against the saved closing-token margins."""
from argparse import ArgumentParser
import json
from pathlib import Path

from safetensors import safe_open
import torch


def recompute(run, trace_ids, columns, gain):
    torch.set_num_threads(1)
    config = json.loads((run / "model" / "config.json").read_text())
    epsilon = config["text_config"]["rms_norm_eps"]
    layer = config["text_config"]["num_hidden_layers"] - 1
    wanted = {
        "projection": f"language_model.layers.{layer}.mlp.down_proj.weight",
        "norm": "language_model.norm.weight",
    }
    weights = {}
    for path in (run / "model").glob("*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as file:
            for key in file.keys():
                for name, suffix in wanted.items():
                    if key.endswith(suffix):
                        weights[name] = file.get_tensor(key)
    original = weights["projection"][:, columns]
    delta = (original.float() * gain).to(original.dtype).float() - original.float()

    def norm(state):
        values = state.float()
        values = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + epsilon)
        return (values * (1 + weights["norm"].float())).to(state.dtype).float()

    for trace in trace_ids:
        data = torch.load(run / f"closure-{trace:03}.pt", weights_only=True)
        state = data["residual"]
        edit = data["activation"].float()[:, columns] @ delta.T
        before = (norm(state) * data["directions"]).sum(dim=-1)
        after = (norm((state.float() + edit).to(state.dtype)) * data["directions"]).sum(dim=-1)
        difference = after - before
        error = (before - data["base_margins"]).abs().max()
        print(trace, "early", round(float(difference[:32].mean()), 5),
              "late", round(float(difference[32:-1].mean()), 5),
              "last", round(float(difference[-1]), 5), "base_recompute_error", round(float(error), 6))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trace", nargs="+", type=int, required=True)
    parser.add_argument("--columns", nargs="+", type=int, required=True)
    parser.add_argument("--gain", type=float, required=True)
    args = parser.parse_args()
    recompute(Path.cwd(), args.trace, args.columns, args.gain)
