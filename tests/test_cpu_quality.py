"""Independent paired comparisons, source matching and corpus resampling for C4d."""

from contextlib import redirect_stdout
import io
import unittest

import numpy as np

from sanskrit_mt.cpu.content import compare
from sanskrit_mt.cpu.quality import check_pairs, matched, pilot_effect


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(id=0, work="a", deva="x", en="Rama did not leave."),
            dict(id=1, work="b", deva="y", en="Nala moved forward."),
        ]
        self.gold = [
            dict(
                id=r["id"],
                work=r["work"],
                source=r["deva"],
                reference=r["en"],
                greedy={"prediction": ""},
                blocked={"prediction": r["en"]},
            )
            for r in self.rows
        ]

    def test_pairing_and_pilot_interaction(self):
        check_pairs(self.gold, self.rows)
        with self.assertRaises(ValueError):
            check_pairs(self.gold[::-1], self.rows)
        no_change = [{**r, "blocked": {"prediction": ""}} for r in self.gold]
        result = pilot_effect({"e1": self.gold, "e2": self.gold, "b0": no_change}, self.rows)
        self.assertAlmostEqual(result["e1_minus_b0"]["delta"], 100)
        self.assertEqual(result["e2_minus_e1"]["ci95"], [0, 0])

    def test_generated_and_archive_comparisons_use_the_same_pairs(self):
        refs = [row["en"] for row in self.rows]
        works = np.array(["a", "b"])
        texts = {"new": refs, "old": [refs[1], refs[0]]}
        vectors = {text: vec for text, vec in zip(refs, np.eye(2), strict=True)}
        pairs = (("new", "old"),)
        expected = matched(texts, refs, works, pairs, wins=True)
        with redirect_stdout(io.StringIO()):
            data, _ = compare(texts, refs, [["rama"], ["nala"]], works, vectors, pairs=pairs)
        cmp = data["comparisons"]["new_minus_old"]
        direct = expected["deltas"]["new_minus_old"]
        self.assertEqual(cmp["chrf"]["ci95"], direct["ci95"])
        self.assertEqual(direct["wins"], 2)
        self.assertEqual(cmp["e5"]["delta"], 1)
        self.assertEqual(cmp["names"]["delta"], 1)
