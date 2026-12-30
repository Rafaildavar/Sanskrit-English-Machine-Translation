"""Card 03. Ties are sampled without replacement. Missing votes do not count as support."""

import unittest
import numpy as np

from sanskrit_mt.cpu.expert_cases import discrepancy, simulate, support
from sanskrit_mt.cpu.review import MAIN


class ReviewTests(unittest.TestCase):
    def test_partial_tie_and_exact_budget(self):
        sim = simulate([0, 1, 1, 1, 2], [1, 0, 1, 1, 1], 3, np.random.default_rng(42))
        self.assertEqual(sim["before"], 1)
        self.assertEqual(sim["ties"], 3)
        self.assertEqual(sim["take"], 2)
        self.assertEqual(sim["possible"], [2, 3])
        self.assertEqual(sum(sim["histogram"].values()), 10000)
        self.assertAlmostEqual(sim["exact"], 1 + 4 / 3)
        self.assertLess(abs(sim["mean"] - sim["exact"]), 0.02)
        whole = simulate([2, 2], [0, 1], 2, np.random.default_rng(42), 4)
        self.assertEqual(whole["histogram"], {"1": 4})

    def test_missing_votes_and_discrepancies(self):
        r = {"id": "test", "word": 1, "partial_error": False}
        main = {1: frozenset([2, 3])}
        data = {k: {"test": (d, 0.1)} for k, d in ((MAIN, main), ("a", None), ("b", main), ("c", {}))}
        row = support(r, data, ["a", "b", "c"])
        self.assertEqual((row["votes"], row["available"], row["fraction"]), (1, 2, 0.5))
        only_none = support(r, data, ["a"])
        self.assertEqual((only_none["votes"], only_none["fraction"]), (0, 0))
        choices = {"test": {"A": main, "B": {1: frozenset([2])}, "C": {1: frozenset()}}}
        case = discrepancy(r, data, choices)
        self.assertEqual(case["category"], "boundary")
        self.assertEqual(case["experts_overlap"], 2)
        choices["test"]["B"] = choices["test"]["C"]
        self.assertEqual(discrepancy({**r, "partial_error": True}, data, choices)["category"], "empty")
