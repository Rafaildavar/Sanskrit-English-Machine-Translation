"""Synthetic reviewer fixtures. No ratings are added to any run."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sanskrit_mt.config import read_jsonl
from sanskrit_mt.cpu.annotations import (
    assignment,
    collect,
    decode,
    indexed,
    majority,
    noise_estimate,
    reviewer_panel,
    role_counts,
    score,
    validate,
)


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            {
                "task": 0,
                "option": i,
                "sanskrit": "source",
                "reference": "I see the dog.",
                "translation": text,
                "uncertain": False,
                "reviewer": "",
                "adequacy_0_4": None,
            }
            for i, text in enumerate(["I see the dog.", "nothing"])
        ]
        self.blank = indexed("c3b", self.items)
        self.keys = {
            (0, 0): {"task": 0, "id": "i", "systems": ["e1", "repeat_2", "repeat_8"]},
            (0, 1): {"task": 0, "id": "i", "systems": ["e2", "weighted_8"]},
        }

    def test_fill_resume_does_not_duplicate_responses(self):
        with TemporaryDirectory() as path, redirect_stdout(StringIO()):
            out = Path(path) / "ratings.jsonl"
            with patch("builtins.input", side_effect=["4", "q"]):
                collect("c3b", self.blank, out, "R1")
            with patch("builtins.input", return_value="0"):
                collect("c3b", self.blank, out, "R1")
            rows = list(read_jsonl(out))
            self.assertEqual(len(rows), 2)
            self.assertEqual([x["adequacy_0_4"] for x in rows], [4, 0])
            self.assertNotIn("systems", rows[0])
            self.assertNotIn("id", rows[0])
            with self.assertRaises(ValueError):
                collect("c3b", self.blank, out, "R2")

    def test_strict_prompt_types_unique_reviewers_and_coverage(self):
        labels = [assignment("c3b", row, "0", "R") for row in self.items]
        self.assertEqual(decode("c3b", self.items[0], labels[0]), 0)
        for invalid in (
            {"translation": "edited"},
            {"reviewer": ""},
            {"adequacy_0_4": False},
            {"systems": []},
        ):
            with self.assertRaises(ValueError):
                decode("c3b", self.items[0], labels[0] | invalid)
        for bad in ([labels, labels], [labels[:1]], [labels + labels]):
            with self.assertRaises(ValueError):
                reviewer_panel("c3b", self.blank, bad)

    def test_score_distinct_options_only_and_pair_systems(self):
        validate("c3b", self.blank, self.keys)
        panel = [{(0, 0): 4, (0, 1): 0}, {(0, 0): 4, (0, 1): 2}]
        data = score("c3b", self.blank, self.keys, panel)
        self.assertAlmostEqual(data["exact_agreement"], 0.5)
        r = data["result"]
        self.assertAlmostEqual(r["vs_e1"]["e2"]["delta"], -3.0)
        self.assertEqual(r["means"]["repeat_2"], 4.0)
        self.assertEqual(r["metrics"]["chrf"]["unique_options"], 2)
        self.assertEqual(r["metrics"]["chrf"]["pairs"], {"right": 1})
        self.assertAlmostEqual(r["metrics"]["bleu"]["macro_pair_accuracy"], 1.0)
        panel[1][0, 1] = None
        self.assertEqual(score("c3b", self.blank, self.keys, panel)["result"]["fully_rated_tasks"], 0)

    def test_second_panel_keeps_its_own_systems(self):
        blank = indexed("c4d", self.items)
        with self.assertRaises(ValueError):
            validate("c4d", blank, self.keys)
        keys = {
            (0, 0): {"task": 0, "id": "i", "systems": ["e1", "ordered", "b0_blocked"]},
            (0, 1): {"task": 0, "id": "i", "systems": ["e1_blocked", "e2_blocked"]},
        }
        validate("c4d", blank, keys)
        panel = [{(0, 0): 2, (0, 1): 3}]
        result = score("c4d", blank, keys, panel)["result"]
        self.assertEqual(result["means"]["ordered"], 2)
        self.assertEqual(result["vs_e1"]["e1_blocked"]["delta"], 1)

    def test_weighted_audit_and_unresolved_items(self):
        keys = {(0,): {"top100": True}, (1,): {"top100": False}, (2,): {"top100": False}}
        votes = {(0,): ["cut", "noise"], (1,): ["ok", "ok"], (2,): [None, "ok"]}
        result = noise_estimate(keys, votes)
        self.assertAlmostEqual(result["weighted_bad_bounds"][0], 100 / 5587)
        self.assertAlmostEqual(result["weighted_bad_bounds"][1], (100 + 5487 / 2) / 5587)
        self.assertEqual(majority(["ok", None]), "unresolved")

    def test_role_majority_and_shared_answer(self):
        keys = {(0,): {"systems": ["b0", "e1"], "order": "osv"}}
        result = role_counts(keys, {(0,): ["preserved", "reversed"]})
        self.assertEqual(result["osv"]["b0"]["preserved_bounds"], [0.0, 1.0])
        self.assertEqual(result["osv"]["e1"]["counts"], {"unresolved": 1})
