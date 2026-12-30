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


class ReviewOpeningCostTests(unittest.TestCase):
    def test_exact_program_matches_exhaustive_subsets(self):
        from itertools import combinations
        from sanskrit_mt.cpu.review_cost import optimal

        batch = [
            dict(id=x, risk=v, tie=j)
            for j, (x, v) in enumerate(zip("aaabbcd", [0.3, 0.14, 0.08, 0.51, 0.5, 0.61, 0.32], strict=True))
        ]
        for price in (0, 1, 2, 4):
            for budget in range(1, 14):

                def cost(pick):
                    return len(pick) + price * len({x["id"] for x in pick})

                def expected(pick):
                    return sum(x["risk"] for x in pick)

                best = max(expected(p) for k in range(8) for p in combinations(batch, k) if cost(p) <= budget)
                answer = optimal(batch, budget, price)
                self.assertLessEqual(cost(answer), budget)
                self.assertAlmostEqual(expected(answer), best)

    def test_algorithm_never_uses_outcomes(self):
        from sanskrit_mt.cpu.review_cost import greedy, optimal

        sample = [dict(id=x, risk=0.5, tie=j) for j, x in enumerate("aaabbcd")]
        for algorithm in (greedy, optimal):
            p = algorithm(sample, 7, 2)
            q = algorithm([dict(r, error=i % 2 == 0) for i, r in enumerate(sample)], 7, 2)
            self.assertEqual([x["tie"] for x in p], [x["tie"] for x in q])


class ReviewRefitTests(unittest.TestCase):
    def test_group_replicates_never_split_a_work(self):
        from sanskrit_mt.cpu.review_refit import resample_blocks

        works = np.repeat(np.arange(20), 5)
        folds = works % 5
        chunks = resample_blocks(folds, works, np.random.default_rng(42))
        for j, chunk in enumerate(chunks):
            self.assertTrue((folds[chunk] == j).all())
            self.assertEqual(len(chunk), 20)
            counts = np.bincount(chunk, minlength=len(works)).reshape(-1, 5)
            self.assertTrue((np.ptp(counts, axis=1) == 0).all())

    def test_retrained_comparison_reproduces_primary_scores(self):
        from sanskrit_mt.cpu.review_refit import comparison

        rng = np.random.default_rng(10)
        x = rng.normal(size=(100, 3))
        y = (x[:, 1] > 0).astype(int)
        a, b, n = comparison(np.split(np.arange(100), 5), [3] * 5, x, y, np.zeros(100))
        self.assertAlmostEqual(b, y.sum() * 15 / 100)
        self.assertGreater(a, b)
        self.assertEqual(n, 100)


class ReviewSpanTests(unittest.TestCase):
    def test_overlap_distinguishes_compounds(self):
        from sanskrit_mt.cpu.review_collision import conflicts

        spans = {1: {4, 5}, 2: {4}, 3: {5}, 4: set()}
        self.assertEqual(conflicts(spans, 1, [{1, 2}]), (2, 1))
        self.assertEqual(conflicts(spans, 2, [{1, 2}]), (1, 0))
        self.assertEqual(conflicts(spans, 4, []), (0, 0))
        self.assertEqual(conflicts(spans, 6, []), (0, 0))

    def test_adjusted_support_uses_only_predictions(self):
        from sanskrit_mt.cpu.review_collision import adjusted

        x = dict(votes=4, alt=1, conflict=2)
        self.assertEqual(adjusted([x], 2).item(), 11)
        self.assertEqual(adjusted([dict(x, error=True, conflict=1)], 2).item(), 11)
        self.assertEqual(adjusted([dict(x, conflict=0)], 2).item(), 23)


class ReviewConcentrationTests(unittest.TestCase):
    def test_components_are_transitive_and_disjoint(self):
        from sanskrit_mt.cpu.review_concentration import components

        words = {1: {1}, 2: {1, 2}, 3: {2}, 4: set(), 5: {4}, 6: {4}, 7: {9}}
        self.assertEqual(list(components(words, words)), [[1, 2, 3], [5, 6]])
        self.assertEqual(list(components(words, [1, 3, 7])), [])


class ReserveTests(unittest.TestCase):
    def test_population_share_and_equal_ties(self):
        import numpy as np
        from sanskrit_mt.cpu.review_reserve import quota, reserve

        self.assertEqual(quota(400, 959, 67), 28)
        self.assertEqual(quota(1, 2, 1), 1)
        offered = np.array([True, False, True, True, False])
        v = reserve(np.array([1, 1, 1, -1, 1]), offered, 3, 1)
        np.testing.assert_array_equal(v, [0.5, 0.5, 0.5, 1, 0.5])

    def test_schedule_is_label_blind(self):
        import numpy as np
        from sanskrit_mt.cpu.review_reserve import concrete, rules

        rows = [
            dict(
                id="s",
                word=i,
                conflict=i == 1,
                votes=3,
                alt=1,
                conf=0.2,
                fraction=0.6,
                proposed=i < 3,
                error=i > 2,
            )
            for i in range(6)
        ]

        def queue():
            mask, _, r = rules(rows)
            return concrete(rows, r, mask, 3, 2)

        start = queue()
        self.assertIn(1, start)
        self.assertEqual(np.count_nonzero(np.array(start) >= 3), 2)
        for r in rows:
            r["error"] = not r["error"]
        self.assertListEqual(start, queue())

    def test_weighted_bootstrap_matches_physical_duplication(self):
        import numpy as np
        from sanskrit_mt.cpu.review_reserve import OUTCOMES, hits
        from sanskrit_mt.cpu.review_empty import weights

        scores = np.array([1, 2, 0, 1, 0, 2])
        rows = [{k: i % 2 for k in OUTCOMES} for i in range(6)]
        idx = np.array([0, 0, 1, 1, 2, 2])
        copies = np.array([[1, 2, 0], [0, 2, 1]])
        costs = [2, 3]
        counts = hits(rows, scores, np.ones(6, bool), idx, copies, costs)
        for i, k in enumerate(costs):
            actual = np.repeat(np.arange(len(rows)), copies[i, idx])
            self.assertAlmostEqual(counts[i, 0], weights(scores[actual], k) @ (actual % 2))


class MatchedBlockTests(unittest.TestCase):
    def test_matched_budgets_and_subquotas(self):
        import numpy as np
        from sanskrit_mt.cpu.review_matched import METHODS, policies

        offered = np.array([True, False] * 7)
        simple = np.arange(14)
        urgent = simple.copy()
        urgent[12] = -50
        n, matrix = policies(offered, simple, urgent, -simple, 5)
        self.assertEqual(n, 3)
        np.testing.assert_array_equal(matrix.sum(axis=1), [5] * 5)
        for k in ("protected", "reserved_fit"):
            self.assertEqual(matrix[METHODS.index(k), ~offered].sum(), 3)
        self.assertEqual(matrix[METHODS.index("protected"), 12], 1)
        self.assertEqual(matrix[METHODS.index("ordinary"), 12], 0)


class ModelShareTests(unittest.TestCase):
    def test_interpolation_and_limits(self):
        import numpy as np
        from sanskrit_mt.cpu.review_allocation import shares

        mask = np.array([True, True, False, False])
        base = np.arange(4)
        np.testing.assert_array_equal(shares(base, mask, 2, 1.5), [0.5, 0, 1, 0.5])
        np.testing.assert_array_equal(shares(base, mask, 3, 0), [1, 1, 1, 0])
        np.testing.assert_array_equal(shares(base, mask, 3, 3), [1, 0, 1, 1])

    def test_only_model_allocation_transfers(self):
        import numpy as np
        from sanskrit_mt.cpu.review_allocation import allocation

        mask = np.array([True, True, False, False])
        base = np.arange(4)
        m = allocation(base, mask, np.array([0, 2, 0, 2]), 2)
        np.testing.assert_array_equal(m[0], [0, 1, 0, 1])
        np.testing.assert_array_equal(m[2], [1, 0, 1, 0])
        np.testing.assert_array_equal(m.sum(1), [2] * 5)
