"""Regression tests for CPU studies that do not require private data or model weights."""

from itertools import product
import unittest

import numpy as np

from sanskrit_mt.cpu.audit import PassageIndex, fair_alarms, grams, variants
from sanskrit_mt.cpu.duplicate_refs import max_similarity, switches
from sanskrit_mt.cpu.entities import bio_mentions, key_text, prf
from sanskrit_mt.cpu.genres import labels_for, work_folds
from sanskrit_mt.cpu.matching import concentration, controls, gold_sets, rank, token_report, top_indices
from sanskrit_mt.cpu.postprocess import cascade, choose
from sanskrit_mt.cpu.routing import paired_work_chrf, statistics


class PassageTests(unittest.TestCase):
    def test_jaccard_includes_grams_outside_query_vocabulary(self):
        index = PassageIndex([{"a", "b", "c"}, set()])
        a = {"a", "b", "c", "x", "y"}
        self.assertEqual(index.matches([a, set()]), [(0, 0, 0.6)])
        self.assertEqual(index.matches([a], threshold=0.61), [])
        self.assertEqual(index.matches([{"a", "b", "c"}], threshold=1), [(0, 0, 1.0)])

    def test_grams_keep_matras_and_ignore_spaces(self):
        self.assertFalse(grams("a" * 39))
        self.assertIn("रामरा", grams("राम " * 18))
        self.assertEqual(grams("रामा।" * 12), grams("रामा " * 12))

    def test_same_work_substitution(self):
        rows = [{"work": k, "en": k + text} for k in ("a", "b") for text in ("short", "short", "longer")]
        for row, altered in zip(rows, variants(rows), strict=True):
            for key in ("same_work", "close_length"):
                self.assertNotEqual(altered[key], row["en"])
                self.assertTrue(altered[key].startswith(row["work"]))
        with self.assertRaises(ValueError):
            list(variants(rows[:2]))

    def test_tied_controls_are_counted_fractionally(self):
        control = np.array([0, 1, 1, 1, 2])
        for budget in range(6):
            self.assertAlmostEqual(fair_alarms(control, control, budget).sum(), budget)
        np.testing.assert_allclose(fair_alarms(control, np.array([-1, 1, 3]), 2), [0, 1 / 3, 1])


class CorpusTests(unittest.TestCase):
    def test_reference_duplicates_and_paired_switches(self):
        self.assertEqual(max_similarity(["Test, example.", "test example!", "Unrelated."]), 1.0)
        row = {"foil": "a", "margins": {"a": 1, "b": -2, "c": 1, "d": 3}}
        self.assertEqual(switches([row]), {"n": 6, "resolved": 1, "introduced": 1})

    def test_mismatch_control(self):
        rows = [{"work": "a", "en": v} for v in ("one", "two", "third")]
        results = controls(rows, np.eye(3), np.eye(3), allowed=1)
        for stats in results.values():
            self.assertEqual(stats["auc"], 1.0)
            self.assertEqual(stats["recall"], 1.0)
            self.assertEqual(stats["paired_correct"], 1.0)

    def test_group_disjoint_and_all_classes_in_training(self):
        rows = [{"work": str(j), "period": j % 3} for j in range(12) for _ in range(4)]
        self.assertEqual(labels_for(rows + [{"work": "solo", "period": 9}], "period"), rows)
        works = np.array([x["work"] for x in rows])
        labels = np.array([x["period"] for x in rows])
        seen = []
        for train, test in work_folds(works, labels):
            self.assertFalse(set(works[train]) & set(works[test]))
            self.assertEqual(set(labels[train]), set(labels))
            seen.extend(test.tolist())
        self.assertEqual(sorted(seen), list(range(len(rows))))

    def test_bio_preserves_full_word_and_continuation(self):
        mentions = bio_mentions(
            "New York City!",
            [None, 0, 1, 1, 2, 3, None],
            [(0, 0), (0, 3), (4, 6), (6, 8), (9, 13), (13, 14), (0, 0)],
            ["O", "B-LOC", "I-LOC", "O", "I-LOC", "O", "O"],
        )
        self.assertEqual(mentions, [{"start": 0, "end": 13, "type": "LOC", "text": "New York City"}])
        self.assertEqual(key_text("Rāma", True), "rama")
        self.assertNotEqual(key_text("Rāma", False), "rama")
        self.assertIsNone(prf(set(), set())["f1"])
        self.assertAlmostEqual(prf({1, 2}, {2, 3})["f1"], 0.5)

    def test_alternative_gold_and_seeded_ties(self):
        rows = [
            {"deva": "A", "en": "one"},
            {"deva": "A", "en": "two"},
            {"deva": "B", "en": "two"},
            {"deva": "C", "en": "three"},
        ]
        gold = gold_sets(rows)
        self.assertEqual(gold, [[0, 1, 2], [0, 1, 2], [1, 2], [3]])
        scores = np.array([[0.2, 0.3, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0]])
        books = np.array(["a", "a", "b", "b"])
        pos = list(rank(scores, 0, gold, books, np.array([3, 2, 1, 0])))
        self.assertEqual(pos, [(2, 1), (2, 1)])
        self.assertEqual(top_indices(scores, np.array([3, 2, 1, 0])).tolist(), [3, 3])
        self.assertEqual(
            concentration([3, 3, 0, 3], books),
            {"distinct_targets": 2, "most_popular": 3, "ten_most_popular": 4, "other_work": 3},
        )

    def test_tokens_are_weighted_by_actual_words(self):
        x = token_report([np.array([3, 256]), np.array([2, 10]), np.array([1, 0])], [0, 1])
        self.assertAlmostEqual(x["pieces_per_word"], 259 / 12)
        self.assertEqual(x["over_254"], 1)

    def test_corpus_interval_is_paired_by_work(self):
        a = statistics(["a", "ab", "ex"], ["a", "cd", "exam"])
        same = paired_work_chrf(a, a, ["A", "A", "B"], draws=50)
        self.assertEqual(same, {"delta": 0, "ci95": [0, 0], "works": 2, "n": 3})
        self.assertIsNone(paired_work_chrf(a, a, ["A"] * 3)["ci95"])


class EarlyStoppingTests(unittest.TestCase):
    def test_exact_agrees_with_full_and_does_not_consume_unused_candidates(self):
        for batch in product(["", "he he he he", "one", "a b c", "the man the man the man"], repeat=3):
            self.assertEqual(cascade(iter(batch))[:2], choose(batch))

        def lazy():
            yield "no loops"
            raise AssertionError("unnecessary decoding")

        self.assertEqual(cascade(lazy()), ("no loops", 0, 1))

    def test_threshold_is_inclusive(self):
        # 22 words produce 20 trigrams with exactly one repetition.
        boundary = " ".join(map(str, list(range(19)) + [0, 1, 2]))
        self.assertEqual(cascade([boundary, "other"], 0.05)[2], 1)
        self.assertEqual(cascade([boundary, "other"], 0.04)[2], 2)
        with self.assertRaises(ValueError):
            cascade(["good"], 1)
        with self.assertRaises(ValueError):
            cascade([])
