import unittest

import numpy as np

from sanskrit_mt.cpu.review_empty import alternatives, bootstrap, selected, signals_to_rank, weights


class ReviewPriorityTests(unittest.TestCase):
    def test_empty_is_not_unavailable(self):
        empty = frozenset()
        p = frozenset([2])
        r = alternatives(empty, [None, empty, p, p, empty])
        self.assertEqual((r["votes"], r["available"], r["alt"]), (2, 4, 2))
        self.assertEqual(r["empty"], 2)
        r = alternatives(p, [None, empty, p, p, empty])
        self.assertEqual((r["votes"], r["alt"], r["overlap"]), (2, 2, 2))

    def test_priority_and_blind_tie_break(self):
        row = dict(votes=1, alt=1, fraction=0.2, conf=0, proposed=False)
        self.assertLess(
            signals_to_rank(row)["support_alt"], signals_to_rank(dict(row, votes=2, alt=3))["support_alt"]
        )
        self.assertEqual(signals_to_rank(row), signals_to_rank(dict(row, no_majority=True, error=True)))
        rows = [dict(id="a", word=i) for i in range(10)]
        self.assertEqual(
            selected(rows, [1] * 10, 3), selected([dict(r, error=True) for r in rows], [1] * 10, 3)
        )

    def test_weight_and_reranking(self):
        np.testing.assert_array_equal(weights([0, 2, 1, 1], 2), [1, 0, 0.5, 0.5])
        np.testing.assert_array_equal(weights([1, 0], 0), [0, 0])
        with self.assertRaises(ValueError):
            weights([1, 1], 3)
        records = [dict(work="a", error=1), dict(work="a", error=0)] * 2
        scores = dict(support_alt=[0, 1, 0, 1], other=[0] * 4)
        self.assertEqual(bootstrap(records, scores, "error", 2, draws=50)["other"]["ci95"], [1, 1])


class ReviewFitTests(unittest.TestCase):
    def test_exact_budget_balanced_by_file(self):
        from sanskrit_mt.cpu.review_fit import quotas, split, stratified

        raw = [dict(work=f"{j}") for j, n in enumerate([20, 13, 12, 11, 8, 7, 5, 4, 2, 1]) for _ in range(n)]
        groups = split(raw)
        for label in {r["work"] for r in raw}:
            self.assertEqual(len({groups[i] for i, r in enumerate(raw) if r["work"] == label}), 1)
        for b in (0, 1, 39, 67, len(raw)):
            self.assertEqual(quotas(groups, b).sum(), b)
            self.assertAlmostEqual(stratified(np.ones(len(raw)), groups, b).sum(), b)

    def test_withheld_labels_do_not_change_predictions(self):
        from sanskrit_mt.cpu.review_fit import FEATURES, fit, split

        rows = [dict(work=str(i // 8), error=i % 2, signal=i % 3) for i in range(80)]
        folds = split(rows)
        other = [dict(r, error=1 - r["error"]) if folds[i] == 0 else r for i, r in enumerate(rows)]
        a, b = [fit(x, folds, ["signal"]) for x in (rows, other)]
        np.testing.assert_array_equal(a[folds == 0], b[folds == 0])
        self.assertFalse(
            {"error", "partial", "no_majority", "expert_none", "omission"} & set(FEATURES["full"])
        )
        folds[0] = (folds[0] + 1) % 5
        with self.assertRaises(ValueError):
            fit(rows, folds, ["signal"])
