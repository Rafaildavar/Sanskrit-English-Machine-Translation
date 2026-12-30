"""Verify the role stress test, name matching and paired corpus resampling offline."""

from collections import Counter
import unittest

import numpy as np

from sanskrit_mt.cpu.content import corpus_draws, lexical_metrics, names_found, probes, role_scores


class ContentTests(unittest.TestCase):
    def test_matched_voice_perturbations(self):
        rows = list(probes())
        self.assertEqual(len(rows), 1440)
        self.assertEqual(len({r["id"] for r in rows}), 720)
        for r in rows:
            self.assertNotEqual(r["correct"], r["reversed"])
            self.assertEqual(Counter(r["correct"].casefold()), Counter(r["reversed"].casefold()))
        self.assertEqual(rows[1]["reference"], "Rama sees Krishna.")
        self.assertEqual(rows[1]["correct"], "Krishna is seen by Rama.")
        self.assertEqual(rows[1]["reversed"], "Rama is seen by Krishna.")
        control = list(probes(plain=True))
        for r, c in zip(rows, control, strict=True):
            self.assertEqual(r["id"], c["id"])
            for key in ("correct", "reversed", "reference"):
                self.assertEqual(r[key].rstrip(".").lower(), c[key])
                self.assertNotEqual(c["correct"], c["reversed"])
        vectors = {r[k]: np.array([1.0, 0.0]) for r in rows[:8] for k in ("reference", "correct", "reversed")}
        stats, _ = role_scores(rows[:8], vectors)
        self.assertEqual(stats["e5"]["active"]["ties"], 4)
        self.assertEqual(stats["e5"]["passive"]["correct"], 0)

    def test_bootstrap_pools_counts_in_each_draw(self):
        refs = ["The king saw the lion.", "He left the palace.", "Where did he go?"]
        hyps = ["The king saw the lion.", "", "Where are the monkeys?"]
        works = ["A", "B", "B"]
        draws = np.array([[0, 1], [1, 1], [0, 0]])
        for metric in lexical_metrics().values():
            score, scores = corpus_draws(metric, hyps, refs, works, draws)
            self.assertAlmostEqual(score, scores[0])
            # BLEU smoothing at zero matches depends on the number of copies.
            self.assertAlmostEqual(scores[1], metric.corpus_score(hyps[1:] * 2, [refs[1:] * 2]).score)
            self.assertAlmostEqual(scores[2], 100.0)

    def test_exact_name_boundaries(self):
        self.assertEqual(names_found("Rāma met Nala.", ["rama", "nal", "nala", "rama met"]), [1, 0, 1, 1])
        self.assertEqual(names_found("Rāmāyaṇa", ["rama"]), [0])
