"""Compare the frozen Astra attention edits on the raw-DNA development benchmark."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if sys.platform == "win32":
    sys.path.insert(0, str(ROOT / "cache/qwen_cuda"))

import torch

from astra_attention_edits import OUTPUT, SPECS, load_update, read_json
from eval import accuracy, bootstrap_intervals, metrics
from qwen_followup.benchmark import ALL_CONDITIONS, MAX_NEW_TOKENS, Dataset, sha_file
from qwen_followup.run import atomic_json, load_model, run_condition
from wsp.edits import add_update

ARMS = {"original": None}
ARMS.update({f"{experiment}_{variant}": (experiment, variant)
             for experiment in SPECS for variant in ("edit", "control")})
RUNS = ROOT / "runs/astra_attention/raw_dna"
ATTENTION_BACKEND = "astra_chunked_sdpa"
QUERY_CHUNK = 128


def chunked_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                      is_causal=None, **kwargs):
    """Bound the attention matrix by slicing queries while retaining all keys."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    query_count, key_count = query.shape[-2], key.shape[-2]
    if query_count <= QUERY_CHUNK:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout, scaling,
                                      is_causal, **kwargs)
    causal = getattr(module, "is_causal", True) if is_causal is None else is_causal
    outputs = []
    for start in range(0, query_count, QUERY_CHUNK):
        stop = min(start + QUERY_CHUNK, query_count)
        if attention_mask is None and causal:
            keys = torch.arange(key_count, device=query.device)
            queries = torch.arange(start, stop, device=query.device)
            mask = keys <= queries[:, None]
        elif attention_mask is not None and attention_mask.shape[-2] != 1:
            mask = attention_mask[..., start:stop, :key_count]
        else:
            mask = attention_mask
        output, _ = sdpa_attention_forward(module, query[..., start:stop, :], key, value, mask,
                                           dropout, scaling, False, **kwargs)
        outputs.append(output)
    return torch.cat(outputs, dim=1), None


@contextmanager
def install_arm(model, arm):
    if arm is None:
        yield
        return
    spec, original, update = load_update(*arm)
    parameter = model.get_parameter(spec["tensor"])
    start, stop = spec["columns"]
    baseline = original.to(dtype=parameter.dtype)
    if not torch.equal(parameter.detach().cpu(), baseline):
        raise RuntimeError("Runtime weight differs from the expected baseline.")
    edited = add_update(original[:, start:stop], update[:, start:stop]).to(dtype=parameter.dtype)
    columns = parameter[:, start:stop]
    with torch.no_grad():
        columns.copy_(edited)
    try:
        if not torch.equal(columns.detach().cpu(), edited):
            raise RuntimeError("Runtime edit differs from the frozen update.")
        yield
    finally:
        with torch.no_grad():
            columns.copy_(baseline[:, start:stop])


def predictions_for(records, conditions, expected_ids):
    by_condition = {}
    for condition in conditions:
        selected = [record for record in records if record["condition"] == condition]
        predictions = {record["example_id"]: record["raw"] for record in selected}
        if len(selected) != len(expected_ids) or set(predictions) != expected_ids:
            raise RuntimeError(f"Incomplete or duplicate prediction coverage for {condition}.")
        by_condition[condition] = predictions
    return by_condition


def main():
    import transformers
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run the first four development queries.")
    parser.add_argument("--batch-size", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    torch.set_num_threads(2)
    free, total = torch.cuda.mem_get_info()
    if free < 4.65 * 2**30:
        raise RuntimeError(f"Only {free / 2**30:.2f} GiB of GPU memory is available.")
    torch.cuda.set_per_process_memory_fraction(min(0.80, (free - 512 * 2**20) / total))
    torch.backends.cuda.matmul.allow_tf32 = False
    dataset = Dataset()
    rows = dataset.populations["dev"]
    if len(rows) != 96:
        raise RuntimeError("Expected the frozen 96-query development split.")
    if args.smoke:
        rows = rows[:4]
    conditions = ("intact",) if args.smoke else ALL_CONDITIONS
    population = "smoke" if args.smoke else "dev"
    destination = RUNS / f"{population}_chunked_batch{args.batch_size}"
    destination.mkdir(parents=True, exist_ok=True)
    run = {
        "interface": "raw DNA text", "queries": len(rows), "conditions": conditions,
        "proposal_sha256": sha_file(OUTPUT / "proposal.json"),
        "delta_sha256": {name: sha_file(OUTPUT / arm[0] / f"{arm[1]}.pt") for name, arm in ARMS.items() if arm},
        "split_sha256": sha_file(ROOT / "data/split_manifest.json"),
        "inputs_sha256": sha_file(ROOT / "qwen_followup/benchmark.py"),
        "sequence_manifest_sha256": sha_file(ROOT / "data/private/cache_manifest.json"),
        "scorer_sha256": sha_file(ROOT / "eval.py"),
        "runner_sha256": sha_file(Path(__file__)),
        "generation_sha256": sha_file(ROOT / "qwen_followup/run.py"),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(), "dtype": "bfloat16",
        "batch_size": args.batch_size, "max_new_tokens": MAX_NEW_TOKENS,
        "attention": ATTENTION_BACKEND, "attention_query_chunk": QUERY_CHUNK,
    }
    model, tokenizer, source = load_model("bio17", "cuda")
    ALL_ATTENTION_FUNCTIONS.register(ATTENTION_BACKEND, chunked_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(ATTENTION_BACKEND, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.set_attn_implementation(ATTENTION_BACKEND)
    if source != read_json(OUTPUT / "proposal.json")["base"]:
        raise RuntimeError("Runtime checkpoint revision differs from the proposal.")
    run["base"] = source
    run["conditions"] = list(conditions)
    run_path = destination / "run.json"
    if run_path.exists() and read_json(run_path) != run:
        raise RuntimeError("The saved run uses different settings.")
    atomic_json(run_path, run)
    baseline = None
    results = {}
    expected_ids = {row["example_id"] for row in rows}
    for name, arm in ARMS.items():
        folder = destination / name
        folder.mkdir(exist_ok=True)
        print(f"{name}: starting", flush=True)
        with install_arm(model, arm):
            records = [record for condition in conditions
                       for record in run_condition(model, tokenizer, dataset, rows, condition, folder,
                                                   batch_size=args.batch_size)]
        predictions = predictions_for(records, conditions, expected_ids)
        results[name] = {"queries": len(rows)}
        if not args.smoke:
            if arm is None:
                baseline = predictions
            results[name].update({
                "overall": metrics(rows, predictions, dataset.labels),
                "question_only_accuracy": accuracy(rows, predictions["question_only"], dataset.labels),
                "bootstrap_95": bootstrap_intervals(
                    rows, predictions, dataset.labels, None if arm is None else baseline),
            })
        atomic_json(folder / "metrics.json", results[name])
        print(f"{name}: complete ({len(records)} predictions)", flush=True)
    atomic_json(destination / "summary.json", results)


if __name__ == "__main__":
    main()
