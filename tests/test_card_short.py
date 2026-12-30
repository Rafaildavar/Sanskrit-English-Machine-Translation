"""Card 02. Reuse earlier labels and keep the number of short-frame events fixed."""

from pathlib import Path
import tempfile
import unittest

from sanskrit_mt.cpu.frame_order import ORDERS
from sanskrit_mt.cpu.short_roles import check_overlap, policies


class ShortTests(unittest.TestCase):
    def test_overlap_locks_decision_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ai.tsv"
            path.write_text("task_sha256\tagent\tborderline\nx\tA\t1\ny\tM\t0\n")
            tasks = {"x": (), "z": ()}
            self.assertEqual(check_overlap(tasks, {"x": ("A", True)}, path), 1)
            for changed in [("A", False), ("B", True)]:
                with self.assertRaises(ValueError):
                    check_overlap(tasks, {"x": changed}, path)

    def test_front_keeps_order_of_object_and_verb(self):
        rows = []
        for i, k in enumerate(ORDERS):
            for order in ORDERS:
                label = "preserved" if order in {"SOV", "SVO"} else "unclear"
                rows.append(
                    dict(
                        id=i,
                        group=str(i),
                        order=order,
                        observed=k,
                        front="S" + k.replace("S", ""),
                        label=label,
                        strict=label,
                        forced=False,
                        capped=False,
                        both=False,
                        score=3,
                    )
                )
        d = policies(rows)
        self.assertEqual(d["conditions"]["observed"]["labels"]["preserved"], 2)
        self.assertEqual(d["conditions"]["front"]["labels"]["preserved"], 6)
        self.assertEqual(d["front_minus_observed"]["gains"], 4)
        self.assertEqual(d["sov_minus_osv"]["gains"], 6)
