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


class NaturalControlsTests(unittest.TestCase):
    def test_surface_and_involution(self):
        from sanskrit_mt.cpu.case_transfer import edit

        for pair in (("rāmaḥ", "kṛṣṇam"), ("kṛṣṇam", "rāmaḥ")):
            new = edit(*pair, "exchange")
            self.assertNotEqual(pair, new)
            self.assertEqual(edit(*new, "exchange"), pair)
            self.assertEqual(edit(*pair, "stripped"), edit(*new, "stripped"))
        self.assertIsNone(edit("rājā", "siṃham", "exchange"))
        self.assertEqual(edit("rājā", "siṃham", "stripped"), ("rājā", "siṃha"))
        self.assertIsNone(edit("rājā", "haṃsau", "stripped"))

    def test_fallback_keeps_unedited_choice(self):
        from sanskrit_mt.cpu.case_transfer import summarize

        scores = {"VSO": dict(base=[1, 1], exchange=[1, 1], stripped=[-1, -1])}
        data = summarize([dict(scores=scores, observed="VSO", exchange=False, stripped=True)])
        self.assertEqual(data["eligible"]["exchange"], 0)
        self.assertEqual(data["correct"], dict(base=1, exchange=1, stripped=0))


class LexicalControlTests(unittest.TestCase):
    def test_substitute_in_surface_order(self):
        from sanskrit_mt.cpu.case_generation import replacements

        rows = list(replacements(["putram", "rājā"], "āha", 1))
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            [x["source_IAST"] for x in rows],
            ["rāmam āha kṛṣṇaḥ", "rāma āha kṛṣṇa", "kṛṣṇam āha rāmaḥ", "kṛṣṇa āha rāma"],
        )
        self.assertFalse(any(x["regular"] for x in rows))
        self.assertEqual(list(replacements(["rājā", "haṃsau"], "dadarśa", 2)), [])
        self.assertEqual(list(replacements(["kṛṣṇam", "rāmam"], "āha", 0)), [])
        self.assertTrue(all(x["regular"] for x in replacements(["naraḥ", "kṛṣṇam"], "āha", 2)))
