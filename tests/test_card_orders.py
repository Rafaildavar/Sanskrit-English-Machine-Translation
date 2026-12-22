"""Card 02. The representation changes only the order of three constituents."""

from collections import Counter
import csv
import unittest

from sanskrit_mt.cpu.frame_order import ANCHORS, ORDERS, validate, variants
from sanskrit_mt.cpu.roles import FRAMES


class OrderTests(unittest.TestCase):
    def test_positions_cover_all_frames_once(self):
        def read(path):
            with path.open(encoding="utf-8") as f:
                return list(csv.DictReader(f, delimiter="\t"))

        anchors, cases = read(ANCHORS), read(FRAMES)
        self.assertEqual(len({r["index"] for r in anchors}), 46)
        for anchor, case in zip(anchors, cases, strict=True):
            self.assertEqual(anchor["index"], case["index"])
            self.assertEqual(anchor["order"].replace("V", "")[0], case["first"])

    def test_separable_verb_and_paired_order(self):
        r = dict(id="validation:12", original="y x v a", sov="x y v a", osv="y x v a", verb="v a", first="O")
        a = dict(
            index="12",
            surface_s="x",
            surface_o="y",
            surface_v="v",
            pos_s=2,
            pos_o=0,
            pos_v=4,
            order="OSV",
            check="ok",
        )
        frame = validate(r, a)
        self.assertEqual(len(set(frame["forms"].values())), 6)
        for text in frame["forms"].values():
            self.assertIn("v a", text)
            self.assertEqual(Counter(text.split()), Counter(r["original"].split()))
        with self.assertRaises(ValueError):
            validate(r, {**a, "pos_s": 0})
        scores = dict(zip(ORDERS, range(6), strict=True))
        for order in ORDERS:
            values = variants(order, scores)
            self.assertEqual(values["observed"], scores[order])
            self.assertEqual(values["front"], scores["S" + order.replace("S", "")])
            self.assertEqual(
                values["mirror_pair"],
                variants(order.translate(str.maketrans("SO", "OS")), scores)["mirror_pair"],
            )
        self.assertEqual(variants("VOS", scores)["front_pair"], (scores["SVO"] + scores["OVS"]) / 2)
