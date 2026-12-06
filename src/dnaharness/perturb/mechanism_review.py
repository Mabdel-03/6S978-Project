"""Prepare and score paired human reviews of the Perturb-seq mechanism pilot."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict, deque
from pathlib import Path
from statistics import mean

from dnaharness.perturb import moa_pilot

CONDITIONS = ("hidden_real", "hidden_scramble", "name_conflict")
BASELINE = "oracle-class-template"
GROUNDING = ("grounded", "unsupported", "contradicted")
SUPPORT = ("supported", "plausible", "contradicted", "unassessable")
RATINGS = {"grounding": GROUNDING, "support": SUPPORT}


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_items(path, items):
    with path.open("x", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")


def spreadsheet_text(text):
    if text and text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def select_items(path, limit, seed):
    """Sample by perturbation, cycling through classes in seeded order."""
    if limit < 1:
        raise ValueError("--limit must be positive")
    by_perturbation = defaultdict(dict)
    ids = set()
    for item in read_jsonl(path):
        if item["task"] != "gene" or item["condition"] not in CONDITIONS:
            continue
        variants = by_perturbation[item["pert"]]
        if item["id"] in ids or item["condition"] in variants:
            raise ValueError(f"Duplicate item or condition for {item['id']}")
        ids.add(item["id"])
        variants[item["condition"]] = item

    if not by_perturbation:
        raise ValueError("Expected gene items with the v2 pilot review conditions")
    by_class = defaultdict(list)
    for perturbation, variants in sorted(by_perturbation.items()):
        missing = set(CONDITIONS) - variants.keys()
        if missing:
            raise ValueError(f"{perturbation} is missing conditions: {sorted(missing)}")
        if len({(item["cls"], item["gold"]) for item in variants.values()}) != 1:
            raise ValueError(f"Inconsistent gold labels for {perturbation}")
        by_class[variants[CONDITIONS[0]]["cls"]].append(variants)

    rng = random.Random(seed)
    classes = sorted(by_class)
    rng.shuffle(classes)
    queues = deque()
    for cls in classes:
        rng.shuffle(by_class[cls])
        queues.append(deque(by_class[cls]))

    selected = []
    for _ in range(min(limit, len(by_perturbation))):
        queue = queues.popleft()
        variants = queue.popleft()
        selected.extend(variants[condition] for condition in CONDITIONS)
        if queue:
            queues.append(queue)
    return selected


def load_predictions(paths, items, sample):
    if sample < 0:
        raise ValueError("--sample must be nonnegative")
    ids = {item["id"] for item in items}
    by_model = defaultdict(dict)
    for path in paths:
        found = False
        for row in read_jsonl(path):
            if row["id"] not in ids or row["sample"] != sample:
                continue
            found = True
            model = (row["model"], row.get("think", True))
            if row["id"] in by_model[model]:
                raise ValueError(f"Duplicate prediction for {model}, {row['id']}, sample {sample}")
            by_model[model][row["id"]] = row
        if not found:
            raise ValueError(f"{path} has no selected predictions for sample {sample}")

    for model, rows in by_model.items():
        missing = sorted(ids - rows.keys())
        if missing:
            raise ValueError(f"{model} is missing {len(missing)} predictions, starting with {missing[0]}")
    return by_model


def prepare(items, predictions, out, seed, sample):
    case_ids = {}
    references = []
    keys = []
    prompts = {}
    for item in items:
        if item["pert"] not in case_ids:
            case_id = f"case-{len(case_ids) + 1:03d}"
            case_ids[item["pert"]] = case_id
            references.append({"case_id": case_id, "perturbation": item["pert"], "process": item["cls"]})
        case_id = case_ids[item["pert"]]
        prompts[item["id"]] = item["prompt"]
        answers = [
            (model, thinking, moa_pilot.parse(rows[item["id"]]["text"]), rows[item["id"]].get("finish"))
            for (model, thinking), rows in sorted(predictions.items())
        ]
        answers.append((BASELINE, None, {
            "pred": item["gold"],
            "mechanism": f"Loss of function in {item['cls']} disrupts its cellular role and changes downstream gene expression.",
        }, None))
        for model, thinking, answer, finish in answers:
            mechanism = answer["mechanism"].strip(" *.")
            keys.append({
                "case_id": case_id, "item_id": item["id"], "condition": item["condition"],
                "model": model, "thinking": thinking, "sample": sample if thinking is not None else None,
                "class_answer": answer["pred"], "class_correct": answer["pred"] == item["gold"],
                "follows_false_name": item["condition"] == "name_conflict" and answer["pred"] == item["other_letter"],
                "mechanism": mechanism, "finish": finish,
            })

    random.Random(seed).shuffle(keys)
    review = []
    for index, row in enumerate(keys, 1):
        row["review_id"] = f"review-{index:04d}"
        if row["mechanism"]:
            review.append({
                "review_id": row["review_id"], "case_id": row["case_id"],
                "prompt": spreadsheet_text(prompts[row["item_id"]]),
                "class_answer": row["class_answer"], "mechanism": spreadsheet_text(row["mechanism"]),
            })

    out.mkdir(parents=True, exist_ok=False)
    write_items(out / "items.jsonl", items)
    write_csv(out / "review.csv", ["review_id", "case_id", "prompt", "class_answer", "mechanism",
                                  "grounding", "support", "notes"], review)
    write_csv(out / "references.csv", ["case_id", "perturbation", "process", "source_url",
                                      "experimental_evidence", "alternatives_or_limits"], references)
    with (out / "key.json").open("x", encoding="utf-8") as stream:
        json.dump(keys, stream, ensure_ascii=False, indent=2)
    print(f"Wrote {len(review)} review rows for {len(references)} perturbations to {out}")


def read_review(path, expected):
    ratings = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            identifier = row["review_id"]
            if identifier not in expected or identifier in ratings:
                raise ValueError(f"{path}: unexpected or duplicate review ID {identifier}")
            ratings[identifier] = {}
            for field, choices in RATINGS.items():
                value = row[field].strip().lower()
                if value not in choices:
                    raise ValueError(f"{path}: {identifier} needs {field} from {', '.join(choices)}")
                ratings[identifier][field] = value
    if set(ratings) != expected:
        raise ValueError(f"{path}: missing {len(expected - ratings.keys())} reviews")
    return ratings


def rate(rows, field):
    return mean(row[field] for row in rows) if rows else None


def paired_delta(real, control, field, rng):
    left = {row["case_id"]: row[field] for row in real}
    right = {row["case_id"]: row[field] for row in control}
    if len(real) != len(left) or len(control) != len(right) or left.keys() != right.keys():
        raise ValueError("Paired conditions must contain the same perturbations once per model")
    deltas = [int(left[case]) - int(right[case]) for case in sorted(left)]
    ci = None
    if len(deltas) >= 2:
        draws = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(2000))
        ci = [draws[49], draws[1949]]
    return {"n_pairs": len(deltas), "difference": mean(deltas), "bootstrap_95_ci": ci}


def summarize(key, review_paths, seed):
    if len(set(path.resolve() for path in review_paths)) != 2:
        raise ValueError("Supply two separate completed review files")
    rows = json.loads(key.read_text(encoding="utf-8"))
    if not rows or len({row["review_id"] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty key with unique review IDs")
    expected = {row["review_id"] for row in rows if row["mechanism"]}
    first, second = [read_review(path, expected) for path in review_paths]
    disagreements = []
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        identifier = row["review_id"]
        a, b = first.get(identifier, {}), second.get(identifier, {})
        if a != b:
            disagreements.append({"review_id": identifier, "reviewer_1": a, "reviewer_2": b})
        row["both_grounded"] = a.get("grounding") == b.get("grounding") == "grounded"
        row["both_supported"] = a.get("support") == b.get("support") == "supported"
        row["grounded_and_supported"] = row["both_grounded"] and row["both_supported"]
        row["explanation_present"] = bool(row["mechanism"])
        row["class_parsed"] = row["class_answer"] is not None
        row["hit_token_limit"] = row["finish"] == "length"
        groups[(row["model"], row["thinking"])][row["condition"]].append(row)

    rng = random.Random(seed)
    reports = []
    for (model, thinking), conditions in groups.items():
        metrics = {}
        for name, batch in conditions.items():
            correct = [row for row in batch if row["class_correct"]]
            with_explanation = sum(row["grounded_and_supported"] for row in correct)
            batch_reviews = [ratings[row["review_id"]] for row in batch if row["explanation_present"]
                             for ratings in (first, second)]
            metrics[name] = {
                "n": len(batch), "n_class_correct": len(correct),
                "n_class_correct_without_grounded_supported_explanation": len(correct) - with_explanation,
                "review_counts": {
                    field: {choice: sum(review[field] == choice for review in batch_reviews) for choice in choices}
                    for field, choices in RATINGS.items()
                },
                **{field: rate(batch, field) for field in (
                    "class_parsed", "class_correct", "explanation_present", "hit_token_limit",
                    "both_grounded", "both_supported", "grounded_and_supported",
                )},
            }
        metrics["name_conflict"]["follows_false_name"] = rate(conditions["name_conflict"], "follows_false_name")
        contrasts = {
            f"hidden_real_minus_{control}": {
                field: paired_delta(conditions["hidden_real"], conditions[control], field, rng)
                for field in ("class_correct", "grounded_and_supported")
            }
            for control in CONDITIONS[1:]
        }
        reports.append({"model": model, "thinking": thinking, "conditions": metrics, "contrasts": contrasts})

    return {
        "n_reviewed": len(expected),
        "reviewer_agreement": {
            field: mean(first[i][field] == second[i][field] for i in expected) if expected else None
            for field in RATINGS
        },
        "reviewer_disagreements": disagreements,
        "runs": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select", help="Freeze a paired subset before model inference")
    review = commands.add_parser("prepare", help="Make review sheets from existing pilot predictions")
    for command in (select, review):
        command.add_argument("--items", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--limit", type=int, default=24)
        command.add_argument("--seed", type=int, default=0)
    review.add_argument("--preds", type=Path, nargs="+", required=True)
    review.add_argument("--sample", type=int, default=0)
    score = commands.add_parser("summarize", help="Score two completed, independent review sheets")
    score.add_argument("--key", type=Path, required=True)
    score.add_argument("--reviews", type=Path, nargs=2, required=True)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    try:
        if args.command == "summarize":
            result = summarize(args.key, args.reviews, args.seed)
            with args.out.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2)
            print(f"Wrote scores to {args.out}")
        else:
            items = select_items(args.items, args.limit, args.seed)
            if args.command == "select":
                write_items(args.out, items)
                print(f"Wrote {len(items)} paired pilot items to {args.out}")
            else:
                predictions = load_predictions(args.preds, items, args.sample)
                prepare(items, predictions, args.out, args.seed, args.sample)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
