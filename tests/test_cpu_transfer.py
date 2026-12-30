"""B0 can be evaluated without Kaggle, E2 retains a separate archive control."""

import unittest

from sanskrit_mt.cpu.transfer import summarize


def observation(text):
    return dict(prediction=text, capped=False, truncated=False, generated=10, batch_seconds_per_row=0.1)


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                id=k,
                work=k,
                source=k,
                reference=text,
                greedy=observation(text * 3),
                blocked=observation(text),
            )
            for k, text in (("x", "The man sees the sun."), ("y", "A sage travels to the river."))
        ]

    def test_pilot_without_archive(self):
        result = summarize(self.rows)
        self.assertAlmostEqual(result["systems"]["blocked"]["chrf"], 100)
        self.assertNotIn("archive", result["systems"])
        self.assertEqual(result["blocked_minus"]["greedy"]["wins"], 2)

    def test_mixed_coverage_does_not_invent_full_greedy(self):
        del self.rows[1]["greedy"]
        archive = {row["id"]: row["reference"] for row in reversed(self.rows)}
        result = summarize(self.rows, archive)
        self.assertEqual(set(result["systems"]), {"blocked", "archive"})
        self.assertAlmostEqual(result["blocked_minus"]["archive"]["delta"], 0)
        self.assertEqual(result["blocked_minus"]["archive"]["equal_predictions"], 2)
        with self.assertRaises(KeyError):
            summarize(self.rows, {})
