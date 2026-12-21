"""Exhaustive small-scale comparisons with the streaming C3c implementation."""

from itertools import permutations
import unittest

import numpy as np
from sacrebleu.metrics import CHRF

from sanskrit_mt.cpu.orders import THRESHOLDS, corpus_scores, folds, select, totals
from sanskrit_mt.cpu.postprocess import cascade, collapse, repetition
from sanskrit_mt.cpu.routing import statistics


class OrderTests(unittest.TestCase):
    def test_exact_cost_and_quality_for_every_permutation(self):
        # Ties, empty groups, zero-length alternatives and full-budget fallbacks.
        files = [
            ["the king", "we go " * 7, "", "a " * 8, "one two three one two three four"],
            ["the king came", "a " * 9, "", "a " * 8, "one two three four"],
            ["", "we go " * 7, "x", "a " * 7, "one two three one two three"],
            ["xx", "they say " * 9, "", "a " * 9, "no"],
        ]
        refs = ["the king went", "and we go", "the man", "a boy", "one two three one"]
        risks = np.array([list(map(repetition, f)) for f in files])
        matrices = np.stack([statistics(list(map(collapse, f)), refs) for f in files])
        orders = np.array(list(permutations(range(4))))
        for p in THRESHOLDS:
            stats, calls = totals(risks, matrices, p, orders)
            scores = corpus_scores(stats)
            for i, order in enumerate(orders):
                answers = [cascade((files[j][r] for j in order), p) for r in range(len(refs))]
                expected = CHRF().corpus_score([x[0] for x in answers], [refs]).score
                self.assertAlmostEqual(expected, scores[i])
                self.assertEqual(sum(a[2] for a in answers), calls[i])
                np.testing.assert_array_equal(stats[i], statistics([x[0] for x in answers], refs).sum(0))

    def test_no_active_ngrams_or_partial_coverage(self):
        hypotheses = ["", "Z", "AB", "ABCDEF"]
        data = statistics(hypotheses, ["ABC"] * 4)
        scores = [CHRF().sentence_score(hyp, ["ABC"]).score for hyp in hypotheses]
        np.testing.assert_allclose(corpus_scores(data), scores)

    def test_cost_order_and_threshold_ties(self):
        scores = np.array([[1.0, 3.0, 3.0], [1.0, 4.0, 4.0]])
        costs = np.array([[6, 6, 5], [5, 9, 8]])
        chosen = select(scores, costs)
        self.assertEqual(chosen["fixed"], (1, 0))
        self.assertEqual(chosen["tune_threshold"], (1, 0))
        self.assertEqual(chosen["budgeted"], (0, 2))
        self.assertEqual(chosen["joint"], (1, 2))
        self.assertEqual(select(scores * 0, costs * 0)["joint"], (0, 0))

    def test_exclude_duplicate_inputs_regardless_of_work(self):
        rows = [dict(work=w, deva=text) for w, text in zip("AABBCC", "abcdaf", strict=True)]
        first = next(folds(rows))
        self.assertEqual(first, ("A", [0, 1], [0, 1, 4]))
        with self.assertRaises(ValueError):
            list(folds(rows[:2]))
