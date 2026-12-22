"""Check the model, vote and work-level interventions in C6m–o."""

import unittest
import numpy as np

from sanskrit_mt.cpu.review_repair import counts, resolve, transition
from sanskrit_mt.cpu.review_rotation import GEMMA, MAIN, MODELS, OTHERS, words
from sanskrit_mt.cpu.review_stages import FIRST, REST, Queue, order, signal, upgrade
from sanskrit_mt.cpu.review_reserve import compare, quota, reserve
from sanskrit_mt.cpu.review_empty import count

A = frozenset({1})
B = frozenset({2})
EMPTY = frozenset()


class RotationTests(unittest.TestCase):
    def test_primary_rotation_recomputes_votes_and_overlaps(self):
        items = {
            "x": dict(file="work", units=[dict(kind="token", indices=[1]), dict(kind="token", indices=[2])])
        }
        gold = {"x": {x: {1: A, 2: EMPTY} for x in "ABC"}}
        students = {m: {"x": ({1: A}, 0.1)} for m in MODELS}
        students[GEMMA]["x"] = ({1: A, 2: A}, 0.2)
        students[OTHERS[-1]]["x"] = (None, 0)
        base = list(words(items, gold, students, MAIN))
        gem = list(words(items, gold, students, GEMMA))
        self.assertEqual(list(words(items, gold, students, OTHERS[-1])), [])
        self.assertEqual([x["conflict"] for x in base], [0, 0])
        self.assertEqual([x["conflict"] for x in gem], [1, 1])
        self.assertTrue(gem[1]["error"])
        self.assertEqual(gem[1]["votes"], 0)
        self.assertEqual(gem[1]["alt"], 4)
        self.assertFalse(base[1]["error"])
        self.assertEqual(base[1]["votes"], 3)
        self.assertEqual(base[1]["available"], 4)


class RepairTests(unittest.TestCase):
    def test_invalid_is_not_an_empty_vote(self):
        self.assertEqual(resolve(A, [None, None, EMPTY, EMPTY, A], 3), A)
        self.assertEqual(resolve(A, [None, None, EMPTY, EMPTY, EMPTY], 3), EMPTY)
        self.assertEqual(resolve(A, [None, None, EMPTY, EMPTY, EMPTY], 4), A)
        self.assertEqual(resolve(EMPTY, [None, A, A, A, A], 4), A)
        with self.assertRaises(ValueError):
            resolve(A, [EMPTY, EMPTY, A, A, None], 2)

    def test_damage_is_included_and_no_majority_cannot_be_fixed(self):
        r = dict(id="id", work="w", word=1, available=5, conflict=0, term=A, choices={k: B for k in OTHERS})
        changes = [transition(dict(r, target=x), 3) for x in (B, A, None, EMPTY)]
        c = counts(changes)
        self.assertEqual(c["changed"], 4)
        self.assertEqual(c["fixed"], 1)
        self.assertEqual(c["damaged"], 1)
        self.assertEqual(c["still_wrong"], 2)
        self.assertEqual(c["changed_no_majority"], 1)
        self.assertEqual(c["net"], 0)


def fixture():
    rng = np.random.default_rng(42)
    rows = []
    for j in range(24):
        for i in range(10):
            term = EMPTY if i < 4 else A
            choices = {
                m: [A, EMPTY, None, B][k] for m, k in zip(OTHERS, rng.integers(4, size=5), strict=True)
            }
            bad = bool(i % 2)
            v = sum(x == term for x in choices.values())
            rows.append(
                dict(
                    work=f"w{j // 3}",
                    id=f"id{j}",
                    word=i,
                    choices=choices,
                    term=term,
                    proposed=bool(term),
                    error=bad,
                    omission=not term and bad,
                    no_majority=False,
                    unresolved_empty=False,
                    conflict=int(bool(term) and i == 5),
                    offered_error=bool(term) and bad,
                    partial=bad,
                    conf=0.4,
                    votes=v,
                    alt=max(sum(x == t for x in choices.values()) for t in (A, B, EMPTY) if t != term),
                    fraction=v / 5,
                )
            )
    return rows


class StageTests(unittest.TestCase):
    def test_routing_uses_only_two_available_signals(self):
        data = fixture()
        changed = [
            dict(r, error=not r["error"], choices={**r["choices"], **{k: B for k in REST}}) for r in data
        ]
        self.assertEqual(order(data), order(changed))
        self.assertEqual([signal(r, FIRST) for r in data], [signal(r, FIRST) for r in changed])
        copies = np.array([[3, 2, 1, 1, 1], [0, 0, 1, 0, 3]])
        np.testing.assert_equal(upgrade(copies), [[2, 0, 0, 0, 0], [0, 0, 1, 0, 0]])

    def test_strata_and_votes_match_full_c6j(self):
        data = fixture()
        q = Queue(data)
        results = q.report(draws=50)
        self.assertEqual(q.k, 6)
        for b in (67, 139):
            full = compare(data, b)["protected"]
            for field, v in full.items():
                self.assertAlmostEqual(results[str(b)]["five"][field], v)
        copies = np.array([[1 + i % 3 for i in range(len(q.ids))]])
        chosen = upgrade(copies)
        expected = q.estimate(copies, chosen, [67])[67][0, 0]
        rows = []
        scores = []
        for i, r in enumerate(data):
            j = q.idx[i]
            rows.extend([r] * copies[0, j])
            scores.extend([q.five[i]] * chosen[0, j] + [q.two[i]] * (copies[0, j] - chosen[0, j]))
        offered = np.array([r["proposed"] for r in rows])
        p = reserve(np.array(scores), offered, 67, quota(int(sum(~offered)), len(rows), 67))
        self.assertAlmostEqual(expected, count(rows, p)["error"])


class AlignmentSheetTests(unittest.TestCase):
    def test_blind_union_preserves_two_memberships_at_one_position(self):
        import csv
        import io
        from sanskrit_mt.cpu.card_review import alignment_sheet

        items = {
            name: dict(
                sanskrit="devaḥ devaḥ",
                english="the god",
                tokens=[dict(i=n, unsandhied="devaḥ") for n in (1, 2)],
                en_tokens=[dict(t="the"), dict(t="god")],
            )
            for name in ("u", "v")
        }
        groups = {"c6j": [("u", 1), ("v", 1)], "c6o": [("u", 1), ("u", 2)]}

        def sheets(g):
            output = alignment_sheet(items, g, "c6-paired")
            return [
                list(csv.DictReader(io.StringIO(output[path].decode("utf-8-sig"))))
                for path in ("reviewer/c6-paired.csv", "coordinator/c6-paired-key.csv")
            ]

        blank, key = sheets(groups)
        self.assertEqual(len(blank), 3)
        self.assertEqual(len(key), 3)
        self.assertEqual([x["task"] for x in blank], [x["task"] for x in key])
        self.assertEqual(len({x["context"] for x in blank}), 2)
        for k, selected in groups.items():
            self.assertEqual({(r["id"], int(r["word"])) for r in key if r["in_" + k] == "1"}, set(selected))
        for t in blank:
            self.assertFalse({"id", "in_c6j", "in_c6o", "votes", "rank"} & set(t))
            self.assertFalse(t["selected"] or t["comment"] or t["reviewer"])
        other, _ = sheets({"c6o": groups["c6o"][::-1], "c6j": groups["c6j"]})
        self.assertEqual(other, blank)
        with self.assertRaises(ValueError):
            sheets({**groups, "c6j": [("u", 1), ("u", 1)]})
