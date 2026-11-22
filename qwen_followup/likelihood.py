"""Score candidate disease-name continuations as an answer-format diagnostic."""
import argparse
import json

from eval import accuracy, correct_vector, read_predictions
from .analyze import directory, paired_interval
from .benchmark import MODELS, Dataset, sha_text
from .run import atomic_json, input_device, input_groups, load_model


def rank(model, tokenizer, texts, labels):
    import torch

    encoded = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
    device = input_device(model)
    inputs = {key: value.to(device) for key, value in encoded.items()}
    batch, width = inputs["input_ids"].shape
    mask = inputs["attention_mask"]
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    tails = [tokenizer.encode(" " + label, add_special_tokens=False) for label in labels]
    # Check that scoring an appended disease name uses the same prefix tokenization.
    prefix = tokenizer.encode(texts[0], add_special_tokens=False)
    if any(tokenizer.encode(texts[0] + " " + label, add_special_tokens=False) != prefix + tail
           for label, tail in zip(labels, tails, strict=True)):
        raise RuntimeError("The diagnostic label suffix changes the prompt tokenization.")
    with torch.inference_mode():
        prefill = model(**inputs, position_ids=positions, use_cache=True, logits_to_keep=1)
        first = prefill.logits[:, -1].float().log_softmax(-1)
        cache = prefill.past_key_values
        scores = []
        for tail in tails:
            score = first[:, tail[0]]
            if len(tail) > 1:
                offset = torch.arange(len(tail) - 1, device=device)
                ids = torch.tensor(tail[:-1], device=device).expand(batch, -1)
                extended_mask = torch.cat((mask, torch.ones_like(ids)), dim=-1)
                continuation = model(input_ids=ids, attention_mask=extended_mask,
                                     position_ids=mask.sum(-1, keepdim=True) + offset,
                                     cache_position=width + offset, past_key_values=cache, use_cache=True)
                log_probs = continuation.logits.float().log_softmax(-1)
                suffix_targets = torch.tensor(tail[1:], device=device).view(1, -1, 1).expand(batch, -1, 1)
                score = score + log_probs.gather(-1, suffix_targets).squeeze(-1).sum(-1)
                cache.crop(width)
            scores.append(score / len(tail))
        values = torch.stack(scores, -1)
        return values.argmax(-1).tolist(), values.max(-1).values.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(MODELS))
    args = parser.parse_args()
    dev = directory(args.model, "unedited", "dev")
    generation = json.loads((dev / "metrics.json").read_text(encoding="utf-8"))["overall"]
    # This is a diagnostic for frequent mapping failures on the main condition.
    if generation["unmapped_intact_n"] / generation["n"] < .25:
        print("Fewer than 25% of intact answers failed to map. The likelihood diagnostic is unnecessary.")
        return
    destination = dev / "label_likelihood"
    destination.mkdir(exist_ok=True)
    if (destination / "metrics.json").exists():
        print(f"Likelihood diagnostic complete: {args.model}")
        return
    dataset = Dataset()
    rows = dataset.populations["dev"]
    model, tokenizer, source = load_model(args.model, "auto" if args.model == "base4" else "cuda")
    batch_size = 4 if args.model == "base4" else 2
    predictions = {}
    for condition in ("question_only", "intact"):
        groups = input_groups(dataset, rows, condition)
        path = destination / f"{condition}.json"
        completed_records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        completed = len({x["prompt_sha256"] for x in completed_records})
        progress = completed_records
        for start in range(completed, len(groups), batch_size):
            batch = groups[start:start + batch_size]
            best, scores = rank(model, tokenizer, [prompt for prompt, _ in batch], dataset.labels)
            for (prompt, ids), label_index, value in zip(batch, best, scores, strict=True):
                for example_id in ids:
                    progress.append({"example_id": example_id, "prompt_sha256": sha_text(prompt),
                                     "label": dataset.labels[label_index], "mean_log_likelihood": value})
            atomic_json(path, progress)
            if (start + len(batch)) % 16 == 0 or start + len(batch) == len(groups):
                print(f"Likelihood {condition}: {start + len(batch)}/{len(groups)} unique prompts", flush=True)
        predictions[condition] = {r["example_id"]: "Answer: " + r["label"] for r in progress}
    minority = [r for r in rows if r["minority_label"]]
    difference = (correct_vector(rows, predictions["intact"], dataset.labels) -
                  correct_vector(rows, predictions["question_only"], dataset.labels))
    results = {"model": source, "n": len(rows), "minority_n": len(minority), "batch_size": batch_size,
               "method": "Highest mean conditional log likelihood over all continuation tokens of each canonical disease name",
               "question_only": accuracy(rows, predictions["question_only"], dataset.labels),
               "intact": accuracy(rows, predictions["intact"], dataset.labels),
               "minority_question_only": accuracy(minority, predictions["question_only"], dataset.labels),
               "minority_intact": accuracy(minority, predictions["intact"], dataset.labels),
               "intact_minus_question_only_ci95": paired_interval(rows, difference)}
    atomic_json(destination / "metrics.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
