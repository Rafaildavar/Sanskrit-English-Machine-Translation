"""Masked role prompts must not encode which participant acted."""

import tempfile
from pathlib import Path
import unittest

from sanskrit_mt.cpu.role_panel import digest, direction, masked, paired, prompt, ratings


class PanelTests(unittest.TestCase):
    def test_one_judgement_covers_two_directions_and_systems(self):
        one = dict(a="the poet", b="the monk", right="The poet sees the monk.")
        two = dict(a="the monk", b="the poet", right="The monk sees the poet.")
        text = "The monk is seen by the poet."
        views = masked(
            {"a": one, "b": two},
            [dict(id=k, prediction=text, system=s) for k, s in (("a", "e1"), ("a", "e2"), ("b", "e1"))],
        )
        self.assertEqual(len(views), 1)
        task = prompt(one, text)
        self.assertEqual(task, ("the monk", "the poet", "sees", text))
        self.assertEqual(task, prompt(two, text))
        self.assertNotEqual(digest(task), digest(prompt(one, text + " ")))
        self.assertEqual(direction(task, one, "B"), "preserved")
        self.assertEqual(direction(task, two, "B"), "reversed")
        self.assertEqual(direction(task, two, "U"), "unclear")
        self.assertEqual(direction(task, two, "M"), "missing")

    def test_exact_task_coverage_and_no_duplicate_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "masked.tsv"
            heading = "task_sha256\tagent\tborderline\n"
            row = "abc\tA\t1\n"
            path.write_text(heading + row)
            self.assertEqual(ratings({"abc"}, path)["abc"], ("A", True))
            with self.assertRaises(ValueError):
                ratings({"abc", "xyz"}, path)
            path.write_text(heading + row + row)
            with self.assertRaises(ValueError):
                ratings({"abc"}, path)

    def test_all_events_are_in_denominator(self):
        a = [
            dict(id=i, group=i, label=k)
            for i, k in enumerate(("preserved", "missing", "unclear", "reversed"))
        ]
        b = [{**x, "label": "unclear"} for x in a]
        self.assertEqual(paired(a, b)["delta"], 0.25)
        with self.assertRaises(ValueError):
            paired(a, b[:-1])
