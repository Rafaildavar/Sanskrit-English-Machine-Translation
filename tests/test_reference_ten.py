"""Verify pre-decision information and denominators for C4m through C4o."""

import unittest
import numpy as np
from sacrebleu.metrics import CHRF

from sanskrit_mt.cpu.negation_source import cue, evaluate, summarize, vote
from sanskrit_mt.cpu.reference_choice import PANEL, gaps, rank, bootstrap, outcomes
from sanskrit_mt.cpu.reference_distance import Budget, separation, ranks


class ChoiceTests(unittest.TestCase):
    def test_outside_order_cannot_use_correct_candidate(self):
        rows = [dict(good="16", foil="18", margins={"18": -4, "19": -1, "20": 2, "21": 0})]
        x = gaps(rows)
        rows[0].update(good="18", foil="16")
        np.testing.assert_equal(gaps(rows), x)
        observed, picks = outcomes(x, np.arange(len(PANEL)))
        self.assertEqual(PANEL[picks[0]], "19")
        self.assertEqual(observed["first"][0], 1)
        self.assertEqual(observed["random"][0], 0.5)
        self.assertAlmostEqual(observed["random_two"][0], 1 / 3)

    def test_refit_and_test_clusters_are_separate(self):
        x = np.array([[1, 2, -1, np.nan, np.nan], [np.nan, np.nan, 2, -1, 1]] * 2)
        order, rates = rank(x)
        self.assertEqual(order.tolist(), [0, 1, 4, 2, 3])
        self.assertEqual(rates[2], 0.5)
        z = bootstrap(x, x, [0, 0, 1, 1], [9, 9, 10, 10], draws=25)
        self.assertEqual(z["draws"], 25)
        self.assertEqual(z["same_order"], 25)
        self.assertAlmostEqual(z["delta"], -1 / 3)


class DistanceTests(unittest.TestCase):
    def test_symmetric_and_zero_distance(self):
        m = CHRF()
        self.assertEqual(separation(m, "A", "A"), 0)
        self.assertEqual(separation(m, "A king", "The king"), separation(m, "The king", "A king"))
        x = ranks([1, 0, 2, 0], [1, 0, 10, 100])
        self.assertEqual(x["relative"].tolist(), [2, 3, 1, 0])
        with self.assertRaises(ValueError):
            ranks([1], [-1])

    def test_quota_spent_before_target_ties(self):
        items = [
            dict(i=i, chapter=i // 2, initial=a, double=b, target=t)
            for i, (a, b, t) in enumerate([(0, 2, 0), (1, -1, -1), (2, 2, 1), (3, -1, 1)])
        ]
        c = Budget(items, {0: 0, 1: 100, 2: 10, 3: 10})
        p = c.requests(np.ones(4))
        np.testing.assert_equal(p["raw"], [1, 0, 0, 0])
        np.testing.assert_equal(p["relative"], [0, 1, 0, 0])
        self.assertAlmostEqual(c.change(np.ones(4)), -1 / 3)
        p = c.requests(np.array([3, 0, 1, 0.0]))
        self.assertAlmostEqual(p["relative"].sum(), 1)
        self.assertEqual(p["relative"][2], 1)


class NegationTests(unittest.TestCase):
    def test_only_standalone_tokens_and_agreement(self):
        for text in ("न", "नैव।", "हि नहि\nयः"):
            self.assertEqual(cue(text), 1)
        for text in ("नरः", "नित्यः", "अर्जुन", "नैवाहम्"):
            self.assertEqual(cue(text), 0)
        self.assertIsNone(vote(0, 2)["joint"])
        self.assertIsNone(vote(1, 1)["joint"])
        self.assertEqual(vote(1, 2)["joint"], 1)
        self.assertEqual(vote(0, 0)["joint"], 0)

    def test_balanced_directions_do_not_depend_on_frequency(self):
        row = dict(verse=1, version="19", signals=0, errors={"two": 0.5})
        a = evaluate(dict(**row, direction="insert"), 0)
        b = evaluate(dict(**row, direction="delete"), 0)
        z = summarize([a, a, a, b])
        self.assertEqual(z["balanced"]["joint"], 0.5)
        self.assertEqual(z["insert"]["fixed"], 1.5)
        self.assertEqual(z["delete"]["introduced"], 0.5)
