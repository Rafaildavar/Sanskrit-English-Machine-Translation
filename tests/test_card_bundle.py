"""Offline checks for the three-card index and release package."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from sanskrit_mt.config import read_json
from sanskrit_mt.cpu.card_bundle import (
    CODES,
    GRAPHICS,
    LINK,
    CARDS,
    ROOT,
    pack,
    relocate,
    sha,
    verify_links,
)
from sanskrit_mt.cpu.card_tables import moved_rows


class BundleTests(unittest.TestCase):
    def test_exact_card_membership_and_run_links(self):
        manifest = read_json(ROOT / "cpu" / "manifest.json")
        source = read_json(CARDS / "source.json")
        self.assertEqual(len(source["files_sha256"]), 6)
        runs = (CARDS / "runs.md").read_text()
        result = (ROOT / "results.md").read_text()
        history = (ROOT / "README.md").read_text()
        self.assertEqual(len(set(CODES)), 10)
        for group, card in zip(("4", "5", "6"), ("01", "02", "03"), strict=True):
            [name] = [n for n in source["files_sha256"] if n.startswith(card) and n.endswith(".md")]
            self.assertIn(name[:-3], GRAPHICS.values())
            report = (CARDS / name).read_text()
            self.assertIn(name, result)
            self.assertIn(name, history)
            for code in CODES:
                key = manifest[code]["run_id"]
                self.assertEqual(key in report, code[1] == group)
                self.assertIn(key, history)
                self.assertIn(key, runs)
                self.assertIn(f"cpu/{code}.md", result)
        self.assertEqual(sum(m[2].startswith("../runs/") for m in LINK.finditer(runs)), 10)
        for f in CARDS.glob("*.md"):
            for link in LINK.finditer(f.read_text()):
                s = link[2].split("#")[0]
                if s and not s.startswith(("http://", "https://")):
                    self.assertTrue((f.parent / s).exists(), (f, s))

    def test_relative_links_relocated_and_member_digests_checked(self):
        text = "[Card](./card.md#heading) [Repo](../../main.py)"
        mapping = {"history/cards/README.md": "README.md", "history/cards/card.md": "docs/card.md"}
        body = relocate("history/cards/README.md", mapping, text, "abc")
        self.assertIn("(docs/card.md#heading)", body)
        self.assertIn("blob/abc/main.py", body)
        files = {"README.md": body.encode(), "docs/card.md": b"# Heading"}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "cards.zip"
            stamp = (2026, 12, 22, 10, 0, 0)
            pack(path, files, stamp)
            pack(path, files, stamp)
            with ZipFile(path) as archive:
                sums = archive.read("SHA256SUMS.txt").decode()
                for name, content in files.items():
                    self.assertIn(sha(content) + "  " + name, sums)
                    self.assertEqual(archive.read(name), content)
            with self.assertRaises(FileExistsError):
                pack(path, {"other.md": b"new"}, stamp)
        with self.assertRaises(ValueError):
            verify_links({"README.md": body.encode()})

    def test_uncertainty_bounds_cancel_identical_answers(self):
        rows = [
            dict(system=s, id=1, observed="OSV", front="SOV", order=k, task_sha256="same", label="unclear")
            for s in ("b0", "e1", "e2")
            for k in ("OSV", "SOV")
        ]
        self.assertTrue(all(r["worst_delta"] == r["best_delta"] == 0 for r in moved_rows(rows)))
        rows[1]["task_sha256"] = "other"
        row = moved_rows(rows)[0]
        self.assertEqual((row["worst_delta"], row["best_delta"]), (-1, 1))
