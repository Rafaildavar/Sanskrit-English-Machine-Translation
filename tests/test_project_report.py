"""Check the December project retrospective against the journal and the measured folds."""

import re
import unittest

from sanskrit_mt.cpu.project_bundle import PUBLIC
from sanskrit_mt.cpu.project_report import (
    ROOT,
    CARDS,
    journal,
    comparisons,
    translation,
    render,
    study,
    card_data,
    table,
)


class ProjectReportTests(unittest.TestCase):
    def test_project_zip_excludes_local_review_and_tracking_files(self):
        for name in (
            "history/mlflow/artifacts/user/study/answers.json",
            "history/figures/something.json",
            "history/cpu/c5n/ratings.jsonl",
            "history/cards/key.jsonl",
            "history/../private.md",
            "outputs/previous.zip",
        ):
            self.assertIsNone(PUBLIC.fullmatch(name))
        for r in journal():
            self.assertTrue(PUBLIC.fullmatch("history/" + r["report"]))
            self.assertTrue(PUBLIC.fullmatch("history/" + r["note"]))

    def test_tables_and_fold_totals(self):
        methods = translation()
        works = comparisons()
        self.assertEqual(len(journal()), 60)
        self.assertEqual(len(journal(True)), 35)
        self.assertEqual(len(set(x["run_id"] for x in journal())), 60)
        for tag, rows in [("runs", journal()), ("works", works), ("methods", methods)]:
            self.assertEqual((ROOT / f"project-{tag}.csv").read_text(), table(rows))
        self.assertEqual(len(works), 12)
        self.assertEqual(sum(r["n"] for r in works), 5587)
        for k, i in [("selected_calls", -1), ("fixed_calls", -2)]:
            self.assertEqual(sum(r[k] for r in works), methods[i]["calls"])
        self.assertEqual(sum(r["vs_fixed"] > 0 for r in works), 11)
        self.assertEqual(sum(r["vs_e1"] > 0 for r in works), 12)
        self.assertEqual(sum(r["selected_calls"] > r["fixed_calls"] for r in works), 5)
        self.assertEqual(round(methods[-1]["chrf2"], 4), 20.4679)
        self.assertEqual(methods[3]["calls"] - methods[-1]["calls"], 26166)
        self.assertEqual(len(set(r["order"] for r in works)), 5)

    def test_offline_pages_and_all_journal_links(self):
        for folder, cards in [(ROOT, False), (CARDS, True)]:
            page = (folder / "report.html").read_text()
            rows = journal(cards)
            self.assertIn("data:font/woff;base64,", page)
            self.assertNotRegex(page, r'<(?:link|script|img) [^>]*(?:src|href)="https?://')
            self.assertEqual(page.count("<li data-topic="), len(rows))
            for r in rows:
                self.assertIn(r["run_id"], page)
                self.assertTrue(r["result"].strip())
                self.assertIn(r["result"], page)
            ids = re.findall(r' id="([^"]+)"', page)
            self.assertEqual(len(ids), len(set(ids)))
            for link in re.findall(r'<a [^>]*?href="([^"]+)"', page):
                if link.startswith("#"):
                    self.assertIn(link[1:], ids)
                else:
                    self.assertTrue((folder / link).is_file(), link)
            for name in re.findall(r'<label for="([^"]+)"', page):
                self.assertIn(name, ids)
            font = re.search(r"data:font/woff;base64,([A-Za-z0-9+/=]+)", page)[1]
            license = re.search(r'id="font-license">(.*?)</script>', page, re.S)[1]
            self.assertEqual(render(cards, (font, license)), page)

    def test_nested_studies_and_quotas(self):
        data = card_data()
        self.assertEqual(sum(len(d["curve"]) for d in data["review"].values()), 208)
        for n, r in data["review"].items():
            self.assertEqual(len(r["curve"]), int(n) + 1)
            self.assertAlmostEqual(r["curve"][r["q"]][0], study("c6j")["all"][n]["protected"]["error"], 5)
            for total, *parts in r["curve"]:
                self.assertAlmostEqual(total, sum(parts), 5)
        for scenarios in data["restore"].values():
            for d in scenarios.values():
                self.assertEqual(d["preserved"], d["base"] + d["gains"] - d["losses"])
                self.assertEqual(d["preserved"] + d["reversed"] + d["missing"] + d["unclear"], 46)
        for d in data["stages"].values():
            for errors, rate in d["policies"]:
                self.assertAlmostEqual(errors / d["n"], rate)
