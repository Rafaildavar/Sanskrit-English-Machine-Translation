"""Check the crossed synthetic counterfactuals without downloading any model."""

import unittest
from collections import Counter
import math

from sanskrit_mt.cpu.mixed_cases import (
    FORMS,
    crossed,
    margins,
    opposite,
    panel,
    wording,
    assessment,
)
from sanskrit_mt.cpu.mixed_voice import combine
from sanskrit_mt.cpu.paired import bounds, binary


class MixedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(panel())
        cls.table = {r["id"]: r for r in cls.rows}

    def test_design(self):
        self.assertEqual(len(self.rows), 2592)
        self.assertEqual(len(self.table), 2592)
        self.assertEqual(len(set(x["source"] for x in self.rows)), 2592)
        self.assertEqual(sum(r["early"] for r in self.rows), 1296)
        self.assertEqual(set(Counter(r["group"] for r in self.rows).values()), {12})
        self.assertEqual(Counter(r["verb"] for r in self.rows), {v: 432 for v in FORMS})

    def test_intervention_does_not_exchange_stems(self):
        for r in self.rows:
            x = self.table[opposite(r, exchange=True)]
            y = self.table[opposite(r, exchange=False)]
            self.assertEqual(opposite(x, exchange=True), r["id"])
            self.assertEqual(opposite(y, exchange=False), r["id"])
            self.assertEqual(r["wrong"], x["right"])
            self.assertEqual(r["right"], y["right"])
            self.assertEqual(sorted(r["sa"].split()), sorted(y["sa"].split()))
            self.assertEqual(r["order"].index("V"), x["order"].index("V"))
            for a, b, tag in zip(r["sa"].split(), x["sa"].split(), r["order"], strict=True):
                if tag == "V":
                    self.assertEqual(a, b)
                else:
                    self.assertEqual(a[:-1], b[:-1])
                    self.assertEqual({a[-1], b[-1]}, {"ḥ", "m"})

    def test_unconditional_direction_preference_is_cancelled(self):
        scores = {r["id"]: [-3, 2, -1, 2] if r["direction"] else [-1, 2, -3, 2] for r in self.rows}
        rows = list(margins(self.rows, scores))
        self.assertTrue(all(x["margins"]["exchange"] == 0 for x in rows))
        d = assessment(rows, "exchange")
        self.assertEqual(d["early"]["ties"]["exchange"], 1296)
        self.assertEqual(d["early"]["comparison"]["before"], 648)
        self.assertEqual(d["early"]["comparison"]["after"], 0)
        for value in d["early"]["comparison"]["crossed"]["ci95"]:
            self.assertAlmostEqual(value, -0.5)

    def test_counterfactual_passive_and_probability_mass(self):
        self.assertEqual(wording("the king", "Rudra", "nayati", True), "Rudra is led by the king.")
        self.assertEqual(wording("Rudra", "the king", "jayati", True), "The king is defeated by Rudra.")
        a = [-3, 3, -4, 3]
        p = [-10, 5, -2, 5]
        both = combine(a, p)
        self.assertTrue(both["margins"]["active"] > 0 > both["margins"]["mixed"])
        self.assertAlmostEqual(
            both["margins"]["mixed"], math.log((math.exp(-3) + math.exp(-10)) / (math.exp(-4) + math.exp(-2)))
        )
        rev = combine(a[2:] + a[:2], p[2:] + p[:2])
        for k, m in both["margins"].items():
            self.assertAlmostEqual(m, -rev["margins"][k])
        self.assertAlmostEqual(both["passive_mass"], rev["passive_mass"])

    def test_cluster_units_and_interval_width(self):
        x = binary([True, False, True], [False, False, True], ["a", "a", "b"])
        self.assertEqual(x["clusters"], 2)
        self.assertEqual(x["gains"], 1)
        self.assertAlmostEqual(x["delta"], 1 / 3)
        self.assertLessEqual(x["ci995"][0], x["ci95"][0])
        self.assertLessEqual(x["ci95"][1], x["ci995"][1])
        with self.assertRaises(ValueError):
            crossed(self.rows[1:], [1] * (len(self.rows) - 1), 50)
        with self.assertRaises(ValueError):
            bounds([float("nan")])


class FreeTests(unittest.TestCase):
    def test_controlled_endings_and_all_active_passive_forms(self):
        from sanskrit_mt.cpu.mixed_free import natural_order
        from sanskrit_mt.cpu.voice import parse

        rows = {r["id"]: r for r in panel()}
        for r in rows.values():
            expected = rows[opposite(r, exchange=False)] if r["early"] else r
            self.assertEqual(natural_order(r["sa"], r["verb"]), expected["sa"])
        for v in FORMS:
            r = next(x for x in rows.values() if x["verb"] == v)
            for passive in (False, True):
                correct = wording(r["a"], r["b"], v, passive)
                wrong = wording(r["b"], r["a"], v, passive)
                self.assertEqual(parse(correct, r, forms=FORMS)[1], "correct")
                self.assertEqual(parse(wrong, r, forms=FORMS)[1], "reversed")
                self.assertEqual(parse("Not " + correct, r, forms=FORMS)[1], "unknown")
        with self.assertRaises(ValueError):
            natural_order("rudra naram jayati", "jayati")


class LexicalTests(unittest.TestCase):
    def test_shortlist_matches_dice_and_minimum(self):
        from sanskrit_mt.cpu.term_candidates import shortlist
        from sanskrit_mt.cpu.term_counts import Associations

        x = Associations()
        for i in range(6):
            x.update(
                {"word"},
                {"saint", "sage", "poet", "lord", "man", "king"} | ({"prince"} if i < 2 else set()),
                {"sage"},
            )
        self.assertEqual(len(shortlist(x, "word")), 5)
        self.assertEqual(
            [r["term"] for r in shortlist(x, "word")], ["the king", "the lord", "the man", "the poet", "Sage"]
        )
        self.assertEqual(shortlist(x, "word")[0]["term"], x.estimate("word", 3)["term"])
        self.assertFalse(shortlist(x, "absent"))

    def test_selector_does_not_consult_the_glossary(self):
        from sanskrit_mt.cpu.term_candidates import queries, rerank, NULL, source_word

        table = {"rāmam": [dict(term="the king"), dict(term="Rama")], "rudraḥ": []}
        src = source_word("rāmam")
        self.assertEqual(src, "राम")
        self.assertEqual(len(queries(table)), 4)
        scores = {
            (src, "the king"): (-1, 2),
            (NULL, "the king"): (-1.5, 2),
            (src, "Rama"): (-2, 3),
            (NULL, "Rama"): (-9, 3),
        }
        x, y = list(rerank(table, scores))
        self.assertEqual(x["selected"], dict(dice="the king", direct="the king", contrast="Rama"))
        self.assertEqual(y["selected"]["contrast"], "")
        scores[NULL, "Rama"] = (-2.5, 3)
        self.assertEqual(next(rerank(table, scores))["selected"]["contrast"], "the king")
        scores[NULL, "Rama"] = (-2.5, 4)
        with self.assertRaises(ValueError):
            next(rerank(table, scores))
