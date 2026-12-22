import unittest

import numpy as np

from sanskrit_mt.cpu.reference_budget import costs, incomplete, paired_cost, unpack


class ReferenceBudgetTests(unittest.TestCase):
    def test_external_only(self):
        row = {
            "target": 1,
            "pair": 1,
            "foil": "a",
            "length": True,
            "no_address": False,
            "margins": {"a": 1000, "b": -2, "c": 1, "d": 5},
        }
        cases = unpack([row], {1: {"chapter": 3}})
        self.assertEqual(len(set(zip(cases["first"], cases["second"], cases["third"], strict=True))), 6)
        np.testing.assert_array_equal(sorted(cases["first"]), [-2, -2, 1, 1, 5, 5])
        self.assertTrue((cases["same"] == 1000).all())

    def test_editorial_placeholders(self):
        for text in (
            "No changes needed.",
            "There is no such translation for this shloka.",
            "No translation is available.",
            "This is not a sentence, so there is nothing to fix.",
        ):
            self.assertTrue(incomplete(text))
        self.assertFalse(incomplete("It is difficult to fix the mind on me."))

    def test_fair_cost(self):
        one = np.array([0, 1, 1, 0])
        two = np.array([1, 0, 1, 0])
        ask = np.array([0.0, 1, 0.5, 0.5])
        result = costs(one, two, ask)
        self.assertEqual(result["fixed"], 1)
        self.assertEqual(result["introduced"], 0)
        self.assertEqual(result["extra"], 0.5)
        self.assertEqual(result["random_rate"], 0.5)
        diff = paired_cost(one, two, ask, np.array([1, 1, 2, 2]))
        self.assertEqual(diff["delta"], result["rate"] - result["random_rate"])
        self.assertEqual(diff["clusters"], 2)
        self.assertEqual(paired_cost(one, two, np.ones(4), np.arange(4))["ci95"], [0, 0])


class TransferTests(unittest.TestCase):
    def test_fractional_allocation(self):
        from sanskrit_mt.cpu.reference_transfer import allocate

        for frac in [0, 0.25, 0.5, 0.75, 1]:
            x = allocate([-2, 1, -1, 4], frac)
            self.assertAlmostEqual(x.sum(), 4 * frac)
            self.assertEqual(x[1], x[2])
        np.testing.assert_array_equal(allocate([-2, 1, -1, 4], 0.25), [0, 0.5, 0.5, 0])

    def test_reference_disjointness_and_symmetry(self):
        from sanskrit_mt.cpu.reference_transfer import VERSIONS, decisions, error

        gap = dict(zip(VERSIONS, (1, 2, -1, -1, -1), strict=True))
        items = [dict(i=7, chapter=8, identical=False, gaps=gap)]
        rows = list(decisions(items))
        self.assertEqual(len(rows), 20)
        self.assertEqual(rows[0]["target"], -1)
        self.assertEqual(rows[0]["double"], 1.5)
        x = np.array([-2, 0, 1])
        y = np.array([-1, -1, -1])
        np.testing.assert_array_equal(error(x, y), [0, 0.5, 1])
        np.testing.assert_array_equal(error(x, y), error(-x, -y))


class BootstrapBudgetTests(unittest.TestCase):
    def test_quota_includes_unevaluable_cases(self):
        from sanskrit_mt.cpu.reference_transfer import rerank

        # The smallest gap belongs to a held-panel tie. Do not spend its slot twice.
        gaps = np.array([0, 2, 4, 3])
        data = rerank([1, 1, 2, 2], gaps, gaps > 0, np.ones(3), np.zeros(3), draws=30)
        self.assertEqual(data["vs_one"]["delta"], 0)
        self.assertEqual(data["vs_random"]["delta"], 0.25)


class VerseReuseTests(unittest.TestCase):
    def test_priority_and_weighted_boundary(self):
        from sanskrit_mt.cpu.reference_reuse import priority, quota

        x = np.array([1, -1, 0.1, 3])
        different = np.array([True, True, False, True])
        w = np.array([[1, 1, 1, 1], [1, 2, 1, 0]])
        rank = priority(x, different, w)
        self.assertEqual(rank[0, 2], 0)
        self.assertAlmostEqual(rank[1, 1], 0.5)
        self.assertAlmostEqual(rank[0, 1], 2 / 3)
        p = quota(rank, w, np.array([1, 1]))
        np.testing.assert_allclose(p, [[0.5, 0.5, 0, 0], [1 / 3, 1 / 3, 0, 0]])
        self.assertTrue(np.allclose((p * w).sum(1), 1))

    def test_priority_ignores_sign(self):
        from sanskrit_mt.cpu.reference_reuse import priority

        x = np.array([15, 12, 7, 3])
        active = np.repeat(True, len(x))
        weights = np.ones((1, len(x)))
        np.testing.assert_array_equal(priority(x, active, weights), priority(-x, active, weights))


class LexicalMetricTests(unittest.TestCase):
    def test_tokens_rare_terms_and_ties(self):
        from sanskrit_mt.cpu.reference_weight import error, lexical, words

        rows = [dict(versions={"a": "Lord ruler", "b": "Lord king"}), dict(versions={"a": "Lord"})]
        score = lexical(rows)
        self.assertEqual(words("Śiva's Rāma"), ["siva", "s", "rama"])
        self.assertGreater(score("lord king", "king"), score("lord king", "lord"))
        self.assertAlmostEqual(score("Śiva", "siva"), 100.0)
        self.assertEqual(score("!", "!"), 0)
        np.testing.assert_array_equal(error(np.array([-1, 0, 2])), [1, 0.5, 0])

    def test_per_verse_document_frequency(self):
        from sanskrit_mt.cpu.reference_weight import lexical

        a = lexical([dict(versions={"a": "only", "b": "only"})])
        b = lexical([dict(versions={"a": "only"})])
        self.assertAlmostEqual(a("only other", "other"), b("only other", "other"))


class NegationTests(unittest.TestCase):
    def test_symmetric_positions_and_exclusions(self):
        from sanskrit_mt.cpu.negation_guard import edit

        for line in ("He is the king.", "She did leave.", "They are here."):
            insertion = edit(line)
            self.assertEqual(edit(insertion["negative"])["positive"], line)
        for line in (
            "He is not only the king.",
            "Is she here?",
            "He will go and she will wait.",
            "They have no enemies.",
            "He isn't present.",
            "He will never know.",
        ):
            self.assertIsNone(edit(line))

    def test_marker_rule_never_observes_edit_direction(self):
        from sanskrit_mt.cpu.negation_guard import decide

        data = decide([-2, 1], [False, True], [False, False])
        self.assertEqual(data["two"], 0)
        self.assertEqual(data["one"], 0.5)
        self.assertEqual(data["any_negative"], 1)
        self.assertEqual(data["any_not"], 0)
        self.assertEqual(data["both_negative"], 0)


class MultiStageTests(unittest.TestCase):
    def test_equal_cost_and_no_lookahead(self):
        from sanskrit_mt.cpu.reference_stages import Comparison, PLANS

        x = Comparison((i, i // 5, i + 1, -i - 1, 3, 1 if i else 0) for i in range(20))
        y = Comparison((i, i // 5, i + 1, -i - 1, -50, -1) for i in range(20))
        m = np.ones(20)
        for plan in PLANS:
            s, t = x.requests(m, plan)
            self.assertTrue((t <= s).all())
            self.assertEqual((s + t).sum(), 5)
            np.testing.assert_array_equal([s, t], y.requests(m, plan))
        r = x.report()
        self.assertEqual(r["n"], 19)
        self.assertEqual(r["policies"]["flat"]["target_tie_cost"], 1)
        self.assertAlmostEqual(r["policies"]["staged"]["target_tie_cost"], 1.25)
        self.assertAlmostEqual(
            x.changes(m)[0], r["policies"]["staged"]["rate"] - r["policies"]["flat"]["rate"]
        )

    def test_weighted_ties(self):
        from sanskrit_mt.cpu.reference_stages import spend

        mass = np.array([0, 2, 1, 1.5])
        np.testing.assert_allclose(spend([0, 1, 1, 2], mass, 1.5), [0, 1, 0.5, 0])
        with self.assertRaises(ValueError):
            spend([0, 1, 1, 2], mass, 5)

    def test_machine_panel_never_votes_on_itself(self):
        from sanskrit_mt.cpu.reference_stages import machines, VERSIONS

        scores = dict(zip(VERSIONS, range(1, 6), strict=True))
        panel = list(machines([dict(i=1, chapter=5, identical=False, clean=True, gaps=scores)]))
        self.assertEqual(len(panel), 60)
        for _, _, a, b, c, t in panel:
            self.assertEqual(a + b + c + 2 * t, 15)
            self.assertEqual(len({a, b, c}), 3)


class TieControlTests(unittest.TestCase):
    def test_strict_double_zero_is_different_from_disagreement(self):
        from sanskrit_mt.cpu.reference_ties import TieControl

        records = [(0, 0, 0, 0, 1, 1), (1, 0, 1, -1, 1, -1)]
        records.extend((i, 1, i, 2, 1, 1) for i in range(2, 20))
        d = TieControl(records)
        self.assertEqual(d.guarded[1], 0)
        self.assertGreater(d.guarded[0], max(d.guarded[1:]))
        self.assertEqual(d.zero.sum(), 1)
        out = d.changes(np.ones(20), details=True)
        self.assertEqual(out["deferred"]["requests"], 0.5)
        self.assertEqual(out["deferred"]["fixed"], 0.25)
        self.assertEqual(out["promoted"]["introduced"], 0.25)
        self.assertAlmostEqual(out["after"] - out["before"], 0.5 / 20)
        # When every first and second gap is zero, all third requests are still spent.
        repeat = TieControl((i, i // 5, 0, 0, 1, -1) for i in range(20))
        result = repeat.test_change(draws=50)
        self.assertEqual(result["before"], result["after"])
        self.assertEqual(result["third"], 1)
        self.assertEqual(result["deferred"]["requests"], 0)
