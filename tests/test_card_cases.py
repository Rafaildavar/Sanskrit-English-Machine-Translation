import unittest

from sanskrit_mt.cpu.case_controls import best_weight, controls, grid, summarize


class RoleControlsTests(unittest.TestCase):
    def test_candidate_orientation(self):
        main = dict(osv=-2, bare_osv=-3, average=0)
        reverse = dict(sov=4, bare=3, average=1)
        result = controls(main, reverse, "osv", "bare_osv", "sov", "bare")
        self.assertEqual((result["stripped"], result["exchange"]), (1, 2))
        flipped = controls(
            *({k: -v for k, v in r.items()} for r in (main, reverse)), "osv", "bare_osv", "sov", "bare"
        )
        self.assertEqual(flipped, {k: -v for k, v in result.items()})
        with self.assertRaises(ValueError):
            controls(main, dict(reverse, bare=2), "osv", "bare_osv", "sov", "bare")

    def test_balance(self):
        rows = [
            dict(order=order, id=i, group="a", margin=dict(base=1, bare=1), per_token=dict(base=1, bare=1))
            for i in range(2)
            for order in ("sov", "osv")
        ]
        self.assertEqual(best_weight(grid(rows)), 0)
        result = summarize(rows, 1)
        self.assertEqual(result["quartets"]["correct"]["base"], 1)
        self.assertEqual(result["quartets"]["correct"]["tuned"], 0)
        self.assertEqual(result["all"]["ties"]["tuned"], 4)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], 1)
