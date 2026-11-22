"""Frozen raw-text inputs for the Qwen follow-up. Never prints prompt contents."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

from eval import CONDITIONS, canonical_gold, load_rows, populations

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "base17": "Qwen/Qwen3-1.7B-Base",
    "qwen17": "Qwen/Qwen3-1.7B",
    "bio17": "mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft",
    "base06": "Qwen/Qwen3-0.6B-Base",
    "base4": "Qwen/Qwen3-4B-Base",
}
BIO_REVISION = "0fc8d19d6a0fc3046cc3aa7b75e3627c4e2f225f"
ALL_CONDITIONS = ("question_only", *CONDITIONS, "conflict")
BATCH_SIZE = 4
MAX_NEW_TOKENS = 24


def sha_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_prompt(question, pair=None):
    parts = [f"Question: {question.strip()}"]
    if pair is not None:
        reference, variant = pair
        parts.extend([f"Reference DNA: {reference}", f"Variant DNA: {variant}"])
    parts.extend(["Give the disease name.", "Answer:"])
    return "\n".join(parts)


def read_labels():
    return json.loads((ROOT / "data/labels.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Prompt:
    example_id: str
    text: str


class Dataset:
    def __init__(self):
        self.rows = load_rows()
        self.populations = populations(self.rows)
        self.labels = read_labels()
        self.manifest = json.loads((ROOT / "data/private/cache_manifest.json").read_text(encoding="utf-8"))
        self.conflicts = self._conflict_donors()

    def _conflict_donors(self):
        background = [r for r in self.rows if not r["genome_dependent"] and r["genome_partition"] != "held_out"]
        rng = random.Random(20260812)
        donors = {}
        for row in sorted(self.rows, key=lambda r: r["example_id"]):
            pool = self.populations[row["genome_partition"]] if row["genome_dependent"] else background
            allowed = [r for r in pool if r["answer"] != row["answer"] and r["question"] != row["question"]]
            donors[row["example_id"]] = rng.choice(allowed)
        return donors

    def pair(self, row, condition):
        keys = self.manifest["references"][row["example_id"]][condition]
        return tuple(self.manifest["sequences"][key][:2048] for key in keys)

    def prompt(self, row, condition):
        example_id = row["example_id"]
        if condition == "question_only":
            return Prompt(example_id, build_prompt(row["question"]))
        if condition == "conflict":
            return Prompt(example_id, build_prompt(self.conflicts[example_id]["question"], self.pair(row, "intact")))
        return Prompt(example_id, build_prompt(row["question"], self.pair(row, condition)))

    def swaps(self, rows):
        groups = defaultdict(list)
        answers = {r["example_id"]: canonical_gold(r["answer"]) for r in rows}
        for row in rows:
            groups[row["question"]].append(row)
        for row in rows:
            example_id = row["example_id"]
            allowed = [r for r in groups[row["question"]]
                       if r["genome_id"] != row["genome_id"] and
                       answers[r["example_id"]] != answers[example_id] and
                       self.pair(r, "intact") != self.pair(row, "intact")]
            if not allowed:
                continue
            donor = min(allowed, key=lambda r: sha_text(f"0:{example_id}:{r['example_id']}"))
            if build_prompt(row["question"], self.pair(donor, "intact")) != self.prompt(donor, "intact").text:
                raise RuntimeError("Same-question swap would change the donor's intact prompt.")
            yield row, donor
