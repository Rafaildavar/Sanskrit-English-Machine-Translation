"""Small data-free checks for evaluation decisions and protection against leakage."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sanskrit_mt.config import write_jsonl
from sanskrit_mt.cpu.common import paired_mean
from sanskrit_mt.cpu.postprocess import choose, collapse, repetition, select
from sanskrit_mt.cpu.references import pairs, summarize
from sanskrit_mt.cpu.review import expected, parse_tags
from sanskrit_mt.cpu.roles import HELD, accuracy, free_sample, name_status, templates, transfer
from sanskrit_mt.cpu.routing import options, score, statistics
from sanskrit_mt.metrics import corpus_chrf


class OutputSelectionTests(unittest.TestCase):
    def test_exact_cycles(self):
        self.assertEqual(collapse("the man the man the man runs"), "the man runs")
        self.assertEqual(collapse("the man the man runs"), "the man the man runs")
        self.assertEqual(collapse("he he he a a a dog"), "he a dog")
        self.assertEqual(collapse("I will  go."), "I will  go.")
        self.assertEqual(collapse("I am. I am. I am?"), "I am. I am. I am?")

    def test_chooser_has_no_reference(self):
        self.assertEqual(choose(["go go go go", "He went."]), ("He went.", 1))
        self.assertEqual(choose(["He knows", "She knows"]), ("He knows", 0))
        self.assertGreater(repetition(""), repetition("a a a a"))
        for rule in ("repeat", "weighted", "consensus"):
            self.assertEqual(choose(["", "One."], rule), ("One.", 1))
        a, b = ["go go go go", "A cat."], ["Yes.", "A dog."]
        self.assertEqual(options(a, b)["both"], [choose([x, y])[0] for x, y in zip(a, b, strict=True)])

    def test_reject_unpaired_rows(self):
        with TemporaryDirectory() as d:
            paths = [Path(d) / n for n in ("a", "b")]
            for ids in (([1], [2]), ([1, 1], [1, 1]), ([1], [1, 2]), ([], [])):
                for path, group in zip(paths, ids, strict=True):
                    write_jsonl(path, [{"id": i, "prediction": "ok"} for i in group])
                with self.assertRaises(ValueError):
                    list(select(paths, "repeat"))

    def test_corpus_not_average_of_sentence_scores(self):
        h, r = ["A", "A very long test.", ""], ["B", "A very long test.", "No"]
        self.assertAlmostEqual(score(statistics(h, r)), corpus_chrf(h, r)["chrf"])


class DesignTests(unittest.TestCase):
    def test_pair_resampling(self):
        stats = paired_mean([1, 1, -1], [1, 1, 2])
        self.assertEqual(stats["clusters"], 2)
        self.assertAlmostEqual(stats["delta"], 1 / 3)
        self.assertEqual(stats["ci95"], [-1, 1])
        with self.assertRaises(ValueError):
            paired_mean([1], [1, 2])

    def test_strict_error_and_independent_reference(self):
        row = {"pair": 1, "good": "A", "foil": "B", "margins": {"B": -2, "C": -1, "D": 1, "E": 5}}
        report = summarize([row])
        self.assertEqual(report["one"]["errors"], 1)
        self.assertEqual(report["same"]["rate"], 1)
        self.assertEqual(report["two"], {"n": 3, "errors": 0, "rate": 0, "ties": 1})
        self.assertIsNone(summarize([row], "B"))

    def test_disjoint_sanskrit_pairs(self):
        rows = [{"chapter": i // 4, "i": i, "sa": "abc def " + str(i)} for i in range(8)]
        selected = list(pairs(rows))
        self.assertTrue(all(i // 4 == j // 4 for i, j, _ in selected))
        self.assertEqual(len({i for a, b, _ in selected for i in (a, b)}), 2 * len(selected))

    def test_tags_positions_and_abstention(self):
        self.assertEqual(parse_tags("<1,2>A</1,2>, <1>B</1>", "A, B"), {1: {0, 2}, 2: {0}})
        self.assertIsNone(parse_tags("<1>A</1> B", "B A"))
        self.assertEqual(parse_tags("A <1>B</1>", "A B"), {1: {1}})

    def test_uniform_ties(self):
        self.assertEqual(expected([0, 1, 1], [True, True, False], 2), 1.5)
        self.assertEqual(expected([0, 0], [True, False], 0), 0)
        self.assertEqual(expected([0, 0], [True, False], 2), 1)

    def test_case_and_order(self):
        events = list(templates())
        self.assertEqual(len(events), 360)
        for left, right in zip(events[::2], events[1::2], strict=True):
            self.assertEqual(left["right"], right["wrong"])
            self.assertEqual(left["bare"], right["bare_osv"])
            self.assertEqual(sorted(left["sov"].split()), sorted(left["osv"].split()))
        self.assertEqual(name_status("Rāma saw Nala.", "Rama", "Nala"), "in_order")
        self.assertEqual(name_status("Nala saw Rama.", "Rama", "Nala"), "reversed")
        self.assertEqual(name_status("Nala met Ramayana.", "Rama", "Nala"), "missing")
        self.assertEqual(name_status("Nala saw Rama and Nala.", "Rama", "Nala"), "repeated")
        self.assertEqual(name_status("Śiva saw Kṛṣṇa.", "Shiva", "Krishna"), "missing")
        self.assertEqual(name_status("Śiva saw Kṛṣṇa.", "Shiva", "Krishna", aliases=True), "in_order")

    def test_crossed_noun_and_verb_groups(self):
        events = list(templates()) + list(templates(cross=True))
        self.assertEqual(len(set(r["id"] for r in events)), 720)
        pairs = set(r["pair"] for r in events)
        self.assertEqual(len(pairs), 60)
        for pair in pairs:
            self.assertEqual(len(set(r["verb"] for r in events if r["pair"] == pair)), 6)
        sample = list(free_sample(events))
        self.assertEqual(len(sample), 192)
        self.assertEqual({(r["id"], o) for r, o in sample}, {(r["id"], o) for r, o in free_sample(events)})
        for r, order in sample:
            self.assertTrue(any(x["wrong"] == r["right"] and o == order for x, o in sample))
        for r in events:
            hit = int(r["verb"] in dict(HELD))
            r["margin"] = {"sov": 1, "osv": hit, "bare": 1, "bare_osv": 0, "average": 1}
        summary = transfer(events)
        self.assertEqual(summary["additional_verbs_minus_first_four_osv"]["delta"], 1.0)
        self.assertEqual(summary["all"]["osv"], 240)
        self.assertEqual(summary["sov_minus_osv"]["clusters"], 60)
        with self.assertRaises(ValueError):
            transfer(events[:-1])

    def test_stem_controls_reverse_together(self):
        events = list(templates())[:2]
        for r in events:
            r["margin"] = {"sov": 1.0, "osv": 1.0, "average": 1.0, "bare": 2.0, "bare_osv": -2.0}
            r["per_token"] = r["margin"]
        stats = accuracy(events)["names"]
        self.assertEqual(stats["both_directions_both_orders"], 1)
        self.assertEqual(stats["osv_minus_bare_osv"]["delta"], 1.0)
        events[0]["margin"]["bare"] = 1.0
        with self.assertRaises(ValueError):
            accuracy(events)
