"""Checks of cohort integrity and data-policy edge cases; no model runs."""
import collections
import json
from pathlib import Path
import unittest

from scripts.audit_data import majority_metadata, split_genomes

ROOT = Path(__file__).resolve().parents[1]


class DataPolicyTests(unittest.TestCase):
    def test_tied_maxima_are_not_minority(self):
        rows = [{"question": "same", "answer": a} for a in ("a", "a", "b", "b", "c")]
        majority_metadata(rows)
        self.assertEqual([r["minority_label"] for r in rows], [False, False, False, False, True])
        self.assertTrue(all(r["majority_tied"] for r in rows))

    def test_split_is_order_independent_and_grouped(self):
        rows = [{"gene": gene, "genome_id": f"{gene}_{i}"}
                for gene in ("gene1", "gene2") for i in range(5) for _ in range(3)]
        result = split_genomes(rows)
        self.assertEqual(result, split_genomes(list(reversed(rows))))
        self.assertEqual(len(result), 10)
        for gene in ("gene1", "gene2"):
            self.assertEqual({part for genome, part in result.items() if genome.startswith(gene)},
                             {"dev", "held_out"})

    def test_impossible_gene_coverage_fails(self):
        with self.assertRaisesRegex(RuntimeError, "both dev and held-out"):
            split_genomes([{"gene": "single", "genome_id": "one"}])

    def test_multi_gene_genome_needs_policy_decision(self):
        with self.assertRaisesRegex(RuntimeError, "multiple genes"):
            split_genomes([{"gene": gene, "genome_id": "same"} for gene in ("a", "b")])

    def test_saved_split_and_guard_have_no_genome_leakage(self):
        rows = json.loads((ROOT / "data/split_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 1449)
        self.assertEqual(len({r["example_id"] for r in rows}), 1449)
        by_genome = collections.defaultdict(set)
        for row in rows:
            by_genome[row["genome_id"]].add(row["genome_partition"])
        self.assertTrue(all(len(parts) == 1 for parts in by_genome.values()))
        dev = {r["genome_id"] for r in rows if r["genome_partition"] == "dev"}
        held = {r["genome_id"] for r in rows if r["genome_partition"] == "held_out"}
        self.assertFalse(dev & held)
        for row in rows:
            self.assertEqual(row["guard_eligible"],
                             not row["genome_dependent"] and row["genome_id"] not in held)
        subset = [r for r in rows if r["genome_dependent"]]
        self.assertEqual(len(subset), 165)
        for part in ("dev", "held_out"):
            self.assertEqual(len({r["gene"] for r in subset if r["genome_partition"] == part}), 6)


if __name__ == "__main__":
    unittest.main()
