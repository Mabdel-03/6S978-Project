"""Dev-only text lookup in the same five genome-grouped diagnostic folds."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from eval import load_rows, populations
from scripts.summarize_intact_only import summarize

rows = sorted(populations(load_rows())["dev"], key=lambda row: row["example_id"])
genomes = np.array(sorted({row["genome_id"] for row in rows}))
np.random.default_rng(0).shuffle(genomes)
fold_of = {genome: index % 5 for index, genome in enumerate(genomes)}
predictions = {}
for held in range(5):
    train = [row for row in rows if fold_of[row["genome_id"]] != held]
    fallback = Counter(row["answer"] for row in train).most_common(1)[0][0]
    counts = defaultdict(Counter)
    for row in train:
        counts[row["question"]][row["answer"]] += 1
    majority = {text: counter.most_common(1)[0][0] for text, counter in counts.items()}
    for row in rows:
        if fold_of[row["genome_id"]] == held:
            predictions[row["example_id"]] = "Answer: " + majority.get(row["question"], fallback)
labels = json.loads((ROOT / "data/labels.json").read_text())
result = {"label_fitted_diagnostic_only": True, "folds": 5, "seed": 0, "input": "Question text only; no DNA or neural forward.",
          "metrics": summarize(rows, predictions, labels)}
(ROOT / "runs/dev_majority_control.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
