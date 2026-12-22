import unittest

import numpy as np

from sanskrit_mt.cpu.reference_budget import costs, incomplete, paired_cost, unpack


class ReferenceBudgetTests(unittest.TestCase):
    def test_external_only(self):
        row = {
            "target": 1,
            "pair": 1,
            "foil": "a",
            "length": True,
            "no_address": False,
            "margins": {"a": 1000, "b": -2, "c": 1, "d": 5},
        }
        cases = unpack([row], {1: {"chapter": 3}})
        self.assertEqual(len(set(zip(cases["first"], cases["second"], cases["third"], strict=True))), 6)
        np.testing.assert_array_equal(sorted(cases["first"]), [-2, -2, 1, 1, 5, 5])
        self.assertTrue((cases["same"] == 1000).all())

    def test_editorial_placeholders(self):
        for text in (
            "No changes needed.",
            "There is no such translation for this shloka.",
            "No translation is available.",
            "This is not a sentence, so there is nothing to fix.",
        ):
            self.assertTrue(incomplete(text))
        self.assertFalse(incomplete("It is difficult to fix the mind on me."))

    def test_fair_cost(self):
        one = np.array([0, 1, 1, 0])
        two = np.array([1, 0, 1, 0])
        ask = np.array([0.0, 1, 0.5, 0.5])
        result = costs(one, two, ask)
        self.assertEqual(result["fixed"], 1)
        self.assertEqual(result["introduced"], 0)
        self.assertEqual(result["extra"], 0.5)
        self.assertEqual(result["random_rate"], 0.5)
        diff = paired_cost(one, two, ask, np.array([1, 1, 2, 2]))
        self.assertEqual(diff["delta"], result["rate"] - result["random_rate"])
        self.assertEqual(diff["clusters"], 2)
        self.assertEqual(paired_cost(one, two, np.ones(4), np.arange(4))["ci95"], [0, 0])
