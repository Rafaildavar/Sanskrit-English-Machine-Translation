"""Card 01. Use Sanskrit-only matching and apply all controls to the same contrasts."""

import unittest
from sanskrit_mt.cpu.verse_audit import candidates, closest, filter_rows, pair_average


class BoundaryTests(unittest.TestCase):
    def test_skip_numbers_and_detect_cross_verse_input(self):
        verses = {1: {"text": "मत्स्य। 1.1"}, 2: {"text": "धर्म। 1.2"}, 3: {"text": "अर्जुन। 1.3"}}
        pool = dict(candidates(verses))
        self.assertEqual(len(pool), 6)
        match = closest("धर्म अर्जुन", pool)
        self.assertEqual((match["dice"], match["first_id"], match["span"]), (1, 2, 2))
        self.assertGreater(match["margin"], 0)

    def test_filter_and_pair_weighting(self):
        good = dict(length=True, no_address=True, pair=1)
        scores = {1: dict(max_english=0.7, across_verses=0.79, any_formula=True)}
        rows = [good, {**good, "length": False}, {**good, "no_address": False}]
        self.assertEqual(filter_rows(rows, scores, 0.8), [good])
        self.assertEqual(filter_rows(rows, scores, 0.8, True), [])
        self.assertEqual(filter_rows(rows, scores, 0.79), [])

        def item(n, x):
            return dict(joint=dict(same=dict(rate=x, n=n), one=dict(rate=0, n=n), two=dict(rate=0, n=n)))

        average = pair_average([item(20, 1), item(1, 0), dict(joint=None)])
        self.assertEqual(average["same_minus_one"]["delta"], 0.5)
