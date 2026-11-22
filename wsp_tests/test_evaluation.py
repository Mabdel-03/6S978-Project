import json
from pathlib import Path
import tempfile
import unittest

import eval as evaluation
from wsp.runtime import ForwardLog

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def test_answer_priority_and_longest_label(self):
        labels = ["disease", "rare disease", "other condition"]
        self.assertEqual(evaluation.label_of("Discuss rare disease. Answer: other condition", labels), "other condition")
        self.assertEqual(evaluation.label_of("Answer: RARE DISEASE!", labels), "rare disease")
        self.assertIsNone(evaluation.label_of("Answer: unclear", labels))

    def test_unmapped_is_wrong_and_minority_is_scored_separately(self):
        rows = [{"example_id": "a", "answer": "alpha", "minority_label": False},
                {"example_id": "b", "answer": "beta", "minority_label": True}]
        predictions = {condition: {"a": "alpha", "b": "unclear"} for condition in evaluation.CONDITIONS}
        predictions["intact"] = {"a": "alpha", "b": "beta"}
        result = evaluation.metrics(rows, predictions, ["alpha", "beta"])
        self.assertEqual(result["intact_accuracy"], 1)
        self.assertEqual(result["shuffled_accuracy_mean"], 0.5)
        self.assertEqual(result["intact_minus_shuffled"], 0.5)
        self.assertEqual(result["minority_accuracy"], 1)
        self.assertEqual(result["minority_shuffled_accuracy"], 0)
        with self.assertRaisesRegex(ValueError, "Missing"):
            evaluation.correct_vector(rows, {"a": "alpha"}, ["alpha", "beta"])


    def test_paired_gap_change_interval_uses_both_baseline_conditions(self):
        rows = [{"example_id": "a", "answer": "alpha", "genome_id": "g1", "minority_label": True},
                {"example_id": "b", "answer": "alpha", "genome_id": "g2", "minority_label": True}]
        original = {condition: {"a": "alpha", "b": "alpha"} for condition in evaluation.CONDITIONS}
        edited = {condition: {"a": "unclear", "b": "unclear"} for condition in evaluation.CONDITIONS}
        edited["intact"] = {"a": "alpha", "b": "alpha"}
        intervals = evaluation.bootstrap_intervals(rows, edited, ["alpha"], original, draws=100)
        self.assertEqual(intervals["intact_minus_shuffled_change_vs_baseline"], [1, 1])
        self.assertEqual(intervals["minority_shuffled_accuracy"], [0, 0])


class ForwardBudgetTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "runs").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "runs")
        self.root = Path(self.temporary.name)
        self.log = ForwardLog(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def test_guard_budget_is_separate_and_held_out_is_rejected(self):
        for _ in range(5):
            with self.log.run(phase="edit", population="guard", condition="intact", n_queries=1283, attempt=1):
                pass
        with self.assertRaisesRegex(ValueError, "five guard"):
            with self.log.run(phase="edit", population="guard", condition="intact", n_queries=1283, attempt=1):
                pass
        with self.log.run(phase="edit", population="dev", condition="intact", n_queries=96, attempt=1):
            pass
        with self.assertRaisesRegex(ValueError, "only dev or guard"):
            with self.log.run(phase="edit", population="held_out", condition="intact", n_queries=69, attempt=1):
                pass

    def test_failed_calls_consume_budget_and_attempts_are_independent(self):
        for _ in range(50):
            try:
                with self.log.run(phase="edit", population="dev", condition="intact", n_queries=96, attempt=1):
                    raise RuntimeError("Simulated failed run")
            except RuntimeError:
                pass
        with self.assertRaisesRegex(ValueError, "50 development"):
            with self.log.run(phase="edit", population="dev", condition="intact", n_queries=96, attempt=1):
                pass
        with self.log.run(phase="edit", population="dev", condition="intact", n_queries=96, attempt=2):
            pass

    def test_final_candidate_cannot_repeat_a_condition(self):
        (self.root / "frozen_candidates.json").write_text(json.dumps({"candidates": {"attempt1": {}}}))
        with self.log.run(phase="final", population="all", condition="intact", n_queries=1449, attempt=1, candidate="attempt1"):
            pass
        with self.assertRaisesRegex(ValueError, "already consumed"):
            with self.log.run(phase="final", population="all", condition="intact", n_queries=1449, attempt=1, candidate="attempt1"):
                pass


if __name__ == "__main__":
    unittest.main()
