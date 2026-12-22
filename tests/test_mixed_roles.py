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
            for passive, voice in ((False, "active"), (True, "passive")):
                correct = wording(r["a"], r["b"], r["verb"], passive)
                wrong = wording(r["b"], r["a"], r["verb"], passive)
                self.assertEqual(parse(correct, r, forms=FORMS), (voice, "correct"))
                self.assertEqual(parse(wrong, r, forms=FORMS), (voice, "reversed"))
                self.assertEqual(parse("Not " + correct, r, forms=FORMS), ("unknown", "unknown"))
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


class SampleTests(unittest.TestCase):
    def test_blind_subset_covers_all_nouns_and_verbs_in_both_directions(self):
        from sanskrit_mt.cpu.card_review import mixed_focus

        rows = list(panel())
        inputs = [(r["sa"], None, r["id"], "mixed", system) for r in rows for system in ("b0", "e1", "e2")]
        tasks = list(mixed_focus(inputs))
        self.assertEqual(len(tasks), 72)
        selected = {x[2] for x in tasks}
        self.assertEqual(len(selected), 24)
        subset = [r for r in rows if r["id"] in selected]
        self.assertEqual({r["order"] for r in subset}, {"OSV", "SOV"})
        for key in ("name", "common", "verb", "group"):
            self.assertEqual(sorted(Counter(r[key] for r in subset).values()), [4] * 6)


class BlindReadingTests(unittest.TestCase):
    def test_hash_order_and_blinded_reuse_without_disclosing_the_expected_direction(self):
        from pathlib import Path
        import tempfile
        from sanskrit_mt.cpu.mixed_reading import pairs, reviewed

        rows = list(panel())
        observations = [(r["sa"], r["right"], r["id"], "mixed", s) for s in ("b0", "e1", "e2") for r in rows]
        tasks, uses = pairs(observations)
        self.assertEqual(len(tasks), 12)
        self.assertEqual(Counter(uses.values()), {k: 6 for k in tasks})
        self.assertEqual(list(tasks), sorted(tasks))
        self.assertEqual(pairs(reversed(observations)), (tasks, uses))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "test.tsv"
            records = ["task_sha256\tagent\tborderline"]
            for key, (a, b, _, answer) in tasks.items():
                self.assertLess(a.lower(), b.lower())
                who = "A" if answer.lower().startswith(a.lower() + " ") else "B"
                records.append(f"{key}\t{who}\t0")
            out.write_text("\n".join(records) + "\n")
            checks = reviewed(observations, out)
            self.assertEqual(len(checks), 72)
            self.assertTrue(all(x["audit_strict"] == "preserved" for x in checks.values()))
        with self.assertRaises(ValueError):
            pairs(observations[:2592])
        with self.assertRaises(ValueError):
            pairs(observations + observations)
