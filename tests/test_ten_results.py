"""Check all ten primary comparisons offline, including row-level synthetic decisions."""

from collections import Counter
import csv
import math
import unittest

from sanskrit_mt.config import read_json
from sanskrit_mt.cpu.card_tables import CARDS, ROOT, study
from sanskrit_mt.cpu.mixed_cases import panel, opposite
from sanskrit_mt.cpu.ten_results import ENDPOINTS, summary, verdict, results_table


class TenTests(unittest.TestCase):
    def test_primary_table(self):
        manifest = read_json(ROOT / "cpu" / "manifest.json")
        with (CARDS / "10-hypotheses.csv").open(encoding="utf-8") as f:
            raw = list(csv.DictReader(f))
        self.assertEqual(len(raw), 10)
        self.assertEqual([x["code"].lower() for x in raw], list(ENDPOINTS))
        self.assertEqual(Counter(x["code"][1] for x in raw), {"4": 3, "5": 4, "6": 3})
        digest = (CARDS / "ten.md").read_text()
        self.assertIn(results_table(), digest)
        for row, rec in zip(summary(), raw, strict=True):
            code = row["key"]
            x = study(code)["primary"]
            self.assertEqual(row["run_id"], manifest[code]["run_id"])
            self.assertEqual(row["run_id"], rec["run_id"])
            self.assertEqual(manifest[code]["params"]["draws"], 10000)
            self.assertEqual(manifest[code]["params"]["device"], "cpu")
            for key in ("before", "after", "delta"):
                self.assertAlmostEqual(x[key], float(rec[key]), 7)
            self.assertAlmostEqual(x["after"] - x["before"], x["delta"])
            self.assertTrue(x["ci995"][0] <= x["ci95"][0] <= x["ci95"][1] <= x["ci995"][1])
            self.assertEqual(row["verdict95"], verdict(x))
            if row["verdict95"] == "uncertain":
                self.assertEqual(row["verdict995"], "uncertain")
            self.assertIn(f"../cpu/{code}.md", digest)
            self.assertIn(rec["run_id"], digest)
        self.assertEqual(verdict(dict(draws=10000, ci95=[-1, 0], higher=True)), "uncertain")
        self.assertEqual(verdict(dict(draws=10000, ci95=[-2, -1], higher=True)), "loss")
        self.assertEqual(verdict(dict(draws=10000, ci95=[-2, -1], higher=False)), "gain")

    def test_verse_controls_and_coverage(self):
        a, b = study("c4m"), study("c4f")
        self.assertEqual(set(a["order"]), {"16", "18", "19", "20", "21"})
        self.assertEqual(a["paired"]["pair"]["evaluation"], 204)
        self.assertEqual(a["paired"]["pair"]["calibration"], 110)
        for sample in ("calibration", "evaluation", "matched"):
            x, y = a[sample], b[sample]
            self.assertEqual(x["n"] * 6, y["orders"])
            self.assertEqual(sum(v["selected"] for v in x["by_version"].values()), x["n"])
            self.assertEqual(sum(v["errors"] for v in x["by_version"].values()), x["errors"]["first"])
            self.assertAlmostEqual(x["rates"]["random"], y["fixed"]["one"]["rate"])
            self.assertAlmostEqual(x["rates"]["random_two"], y["fixed"]["two"]["rate"])
            self.assertAlmostEqual(x["errors"]["random"] - x["errors"]["first"], x["fixes"] - x["losses"])
        self.assertAlmostEqual(a["primary"]["after"], a["evaluation"]["rates"]["first"])
        self.assertAlmostEqual(a["primary"]["before"], a["evaluation"]["rates"]["random"])

    def test_quota_and_tie_denominators(self):
        g = study("c4g")
        for step, d in study("c4n")["steps"].items():
            old = g[step]["clean"]
            self.assertEqual(d["n"] + d["target_ties"], d["decisions"])
            self.assertEqual(d["n"], old["n"])
            self.assertAlmostEqual(d["policies"]["raw"]["rate"], old["policies"]["rank25"]["rate"])
            for k in ("raw", "relative", "random"):
                x = d["policies"][k]
                self.assertAlmostEqual(x["queries"], d["decisions"] / 4)
                self.assertAlmostEqual(x["errors"], old["one"] * d["n"] - x["fixes"] + x["losses"])
                self.assertAlmostEqual(x["rate"], x["errors"] / d["n"])
            change = d["policies"]["relative"]["errors"] - d["policies"]["raw"]["errors"]
            self.assertAlmostEqual(change, d["moves"]["introduced"] - d["moves"]["fixed"])
            self.assertAlmostEqual(change, -d["moves"]["gained_on_new"] - d["moves"]["gained_on_dropped"])

    def test_source_polarity_macro(self):
        x, y = study("c4o"), study("c4j")
        for edit in ("delete", "insert"):
            a = x[edit]
            self.assertEqual(a["candidates"] * 6, a["n"])
            self.assertEqual(a["n"], sum(a["signals"].values()))
            self.assertEqual(a["n"], y["directions"][edit]["n"])
            self.assertAlmostEqual(a["rates"]["two"], y["methods"]["two"][edit])
            self.assertAlmostEqual(a["errors"]["joint"] - a["errors"]["two"], a["introduced"] - a["fixed"])
        for k, r in x["balanced"].items():
            self.assertAlmostEqual(r, (x["insert"]["rates"][k] + x["delete"]["rates"][k]) / 2)

    def test_rotation_and_exact_repair_decomposition(self):
        x = study("c6m")["models"]
        self.assertEqual(len(x), 6)
        self.assertEqual({s["common"]["n"] for s in x.values()}, {792})
        for b in ("67", "139"):
            d = x["qwen35-9b-mitra"]["all"]["budgets"][b]
            self.assertEqual(d["protected"], study("c6j")["all"][b]["protected"])
            self.assertEqual(d["ordinary"], study("c6d")["budgets"][b]["support_alt"])
        for t, r in study("c6n")["thresholds"].items():
            a = r["all"]
            self.assertEqual(a["before"], 959 - study("c6d")["totals"]["error"])
            self.assertEqual(a["changed"], a["fixed"] + a["damaged"] + a["still_wrong"])
            self.assertEqual(a["net"], a["fixed"] - a["damaged"])
            self.assertEqual(a["after"] - a["before"], a["net"])
            for key in ["changed", "fixed", "damaged", "still_wrong", "net", "changed_no_majority"]:
                self.assertEqual(a[key], sum(p[key] for p in r["by_type"].values()))
            self.assertEqual(r["with_majority"]["net"], a["net"])

    def test_staged_budget(self):
        d = study("c6o")
        self.assertEqual(d["requested"], {"two": 160, "staged": 220, "five": 400})
        self.assertEqual(d["expanded"], 20)
        self.assertEqual(sum(r["words"] for r in d["by_rank"]), 959)
        self.assertEqual(sum(r["words"] for r in d["by_rank"] if r["escalate"]), d["expanded_words"])
        for b, r in d["budgets"].items():
            self.assertEqual(r["five"], study("c6j")["all"][b]["protected"])
            for k in ("two", "staged", "five"):
                self.assertEqual(int(b) - r["empty"], r[k]["proposed"])
                self.assertAlmostEqual(
                    r[k]["error"],
                    sum(r[k][field] for field in ("offered_error", "omission", "unresolved_empty")),
                )
            for k in ("two", "five"):
                self.assertAlmostEqual(r["paired"][k]["error"]["delta"], r["staged"]["error"] - r[k]["error"])


class MixedPublicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (CARDS / "02-mixed-decisions.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cls.decisions = {(r["system"], r["event"]): r for r in rows}
        cls.events = {r["id"]: r for r in panel()}
        if len(rows) != len(cls.decisions) or len(cls.decisions) != 3 * len(cls.events):
            raise ValueError("Incomplete decision matrix")

    def test_sources_and_case_algebra(self):
        for (s, key), r in self.decisions.items():
            expected = self.events[key]
            self.assertEqual(r["order"], expected["order"])
            self.assertEqual(r["early_object"], str(expected["early"]))
            self.assertNotIn("prediction", r)

            def logsum(u, v):
                return max(u, v) + math.log1p(math.exp(-abs(u - v)))

            ac, ar, pc, pr = [
                float(r[voice + "_logp_" + choice])
                for voice in ("active", "passive")
                for choice in ("correct", "reversed")
            ]
            self.assertTrue(all(math.isfinite(x) and x <= 0 for x in (ac, ar, pc, pr)))
            self.assertAlmostEqual(ac - ar, float(r["active"]))
            self.assertAlmostEqual(pc - pr, float(r["passive"]))
            self.assertAlmostEqual(logsum(ac, pc) - logsum(ar, pr), float(r["mixed"]))
            a = float(r["active"])
            b = float(self.decisions[s, opposite(expected, exchange=True)]["active"])
            c = float(self.decisions[s, opposite(expected, exchange=False)]["active"])
            self.assertAlmostEqual(a + b, float(r["exchange"]))
            self.assertAlmostEqual((a + c) / 2, float(r["average"]))
            self.assertAlmostEqual((a + float(r["passive"])) / 2, float(r["balanced"]))
            self.assertEqual(r["voice"] == "unknown", r["strict"] == "unknown")
            self.assertTrue(math.isfinite(float(r["mixed"])))

    def test_counts_and_derived_primary_metrics(self):
        from sanskrit_mt.cpu.mixed_cases import groups

        o, p, q = (study(k) for k in ("c5o", "c5p", "c5q"))
        self.assertEqual(o["scores"], 15552)
        self.assertEqual(p["scores"], 15552)
        self.assertEqual(q["generations"], 7776)
        for system in ("b0", "e1", "e2"):
            for name, batch in groups(list(self.events.values())):
                raw = [self.decisions[system, r["id"]] for r in batch]
                for d, columns in [
                    (o, ("active", "exchange", "average")),
                    (p, ("active", "passive", "mixed", "balanced")),
                ]:
                    rs = d["systems"][system][name]
                    self.assertEqual(rs["n"], len(batch))
                    for key in columns:
                        self.assertEqual(rs["correct"][key], sum(float(r[key]) > 0 for r in raw))
                        self.assertEqual(rs["ties"][key], sum(float(r[key]) == 0 for r in raw))
                meta = q["systems"][system][name]
                self.assertEqual(Counter(meta["strict"]), Counter(r["strict"] for r in raw))
                self.assertEqual(meta["forced"], o["systems"][system][name]["correct"]["active"])
                self.assertEqual(meta["expanded"], sum(r["expanded"] == "correct" for r in raw))
                self.assertAlmostEqual(meta["sentence_chrf"], sum(float(r["chrf2"]) for r in raw) / len(raw))
                if "after" in meta:
                    later = [self.decisions[system, opposite(r, exchange=False)] for r in batch]
                    self.assertEqual(Counter(meta["after"]["strict"]), Counter(r["strict"] for r in later))
                    if "comparison" in meta:
                        changes = Counter(
                            f"{x['strict']}_to_{y['strict']}" for x, y in zip(raw, later, strict=True)
                        )
                        self.assertEqual(changes, meta["comparison"]["transitions"])
                        self.assertEqual(
                            changes["reversed_to_correct"] + changes["unknown_to_correct"],
                            meta["comparison"]["gains"],
                        )
                        self.assertEqual(
                            changes["correct_to_reversed"] + changes["correct_to_unknown"],
                            meta["comparison"]["losses"],
                        )
            for d in (o, p, q):
                z = d["systems"][system]["early"]["comparison"]
                self.assertEqual(z["n"], 1296)
                self.assertEqual(z["after"] - z["before"], z["gains"] - z["losses"])
                self.assertAlmostEqual(z["delta"], z["crossed"]["delta"])
                if system == "e1":
                    self.assertAlmostEqual(d["primary"]["delta"], z["delta"])

    def test_supplementary_readings_are_limited_to_the_blind_subset(self):
        from sanskrit_mt.cpu.card_review import mixed_focus
        from sanskrit_mt.cpu.mixed_reading import LABELS
        from sanskrit_mt.cpu.role_panel import direction, ratings

        selected = {
            (s, key)
            for _, _, key, _, s in mixed_focus(
                (None, None, r["event"], "mixed", r["system"]) for r in self.decisions.values()
            )
        }
        self.assertEqual(len(selected), 72)
        indices = {key for key, r in self.decisions.items() if r["audit_sha256"]}
        self.assertEqual(selected, indices)
        ids = {self.decisions[key]["audit_sha256"] for key in selected}
        answers = ratings({k: None for k in ids}, LABELS)
        for key, row in self.decisions.items():
            if key not in selected:
                self.assertFalse(row["audit_label"] or row["audit_strict"])
                continue
            r = self.events[row["event"]]
            task = sorted([r["a"], r["b"]], key=str.casefold)
            who, exclude = answers[row["audit_sha256"]]
            label = direction(task, r, who)
            self.assertEqual(label, row["audit_label"])
            self.assertEqual("unclear" if exclude else label, row["audit_strict"])

    def test_word_recovery_and_oracle(self):
        r = study("c5r")
        self.assertEqual(r["training"]["train"], study("c5m")["training"]["rows"])
        self.assertEqual(sum(r["training"]["lengths"].values()), r["training"]["forms"])
        for system, d in r["systems"].items():
            self.assertEqual(d["dice"]["coverage"], study("c5m")["coverage"]["dice"])
            self.assertEqual(
                d["dice"]["all"]["strict"], study("c5n")["systems"][system]["plurality"]["all"]["strict"]
            )
            for method, x in d.items():
                self.assertEqual(x["coverage"]["both"], sum(i["term_hits"] == 2 for i in x["events"]))
                self.assertEqual(x["coverage"]["exact"], sum(i["term_hits"] for i in x["events"]))
                self.assertEqual(x["coverage"]["both"], x["paired"]["work"]["after"])
                self.assertEqual(x["paired"]["verb"]["delta"], x["paired"]["work"]["delta"])
                self.assertLessEqual(x["coverage"]["both"], r["oracle"]["5"]["pairs"])
                self.assertLessEqual(x["coverage"]["exact"], r["oracle"]["5"]["terms"])
        self.assertEqual(r["primary"]["delta"], r["systems"]["e1"]["contrast"]["paired"]["work"]["delta"])
