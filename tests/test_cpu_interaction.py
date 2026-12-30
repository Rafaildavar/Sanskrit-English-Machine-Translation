"""Controls for the paired eight-condition experiment."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from sanskrit_mt.config import file_sha256, write_json, write_jsonl
from sanskrit_mt.cpu.common import SOURCES
from sanskrit_mt.cpu.interaction import CONDITIONS, SCRIPT, SHARED, inputs, summarize


def result(s):
    return {"prediction": s, "capped": False, "unknown_tokens": 0}


class InteractionTests(unittest.TestCase):
    def test_difference_of_differences_keeps_works_paired(self):
        rows = [
            {"id": 0, "work": "a", "en": "This is a test."},
            {"id": 1, "work": "b", "en": "Another example."},
        ]
        answers = {k: {c: [result(r["en"]) for r in rows] for c in CONDITIONS} for k in SCRIPT}
        answers["iast"]["greedy"] = [result(""), result("")]
        answers["deva"]["both"] = [result(""), result("")]
        d = summarize(rows, answers)
        self.assertAlmostEqual(d["gaps"]["greedy"]["delta"], 100)
        self.assertAlmostEqual(d["gaps"]["block"]["delta"], 0)
        self.assertAlmostEqual(d["gaps"]["both"]["delta"], -100)
        for key in ("gap_shrinkage", "extra_suppression_iast_minus_deva"):
            self.assertAlmostEqual(d["effects"][key]["delta"], 100)
            self.assertEqual(d["effects"][key]["positive"], 2)
            self.assertEqual(d["effects"][key]["ci95"], [100, 100])

    def test_reuse_parent_pairing_and_source_versions(self):
        rows = [dict(id="event", work="a", en="test", deva="देव", sa="deva")]
        with TemporaryDirectory() as tmp:
            params = {k: 1 for k in SHARED} | {"unknown_id": 3}
            data = {"inputs": {"corpus": "same"}, "params": params, "sources_sha256": file_sha256(SOURCES)}

            def study():
                return SimpleNamespace(inputs={"corpus": "same"}, params=params, base=Path(tmp))

            for parent, key, src in (("c1c", "paired-outputs", "deva"), ("c3d", "pilot", "देव")):
                folder = Path(tmp) / parent
                folder.mkdir()
                record = dict(
                    id="event",
                    work="a",
                    source=src,
                    reference="test",
                    greedy=1,
                    suppress=2,
                    block=3,
                    blocked=4,
                )
                write_jsonl(folder / (key + ".jsonl"), [record])
                write_json(folder / "measurement.json", data)
            output = inputs(study(), rows)
            self.assertEqual(output["deva"]["block"], [4])
            self.assertEqual(output["iast"]["block"], [3])
            self.assertNotIn("suppress", output["deva"])
            with self.assertRaisesRegex(ValueError, "mismatched"):
                inputs(study(), [{**rows[0], "id": "other"}])
            data["inputs"]["corpus"] = "changed"
            write_json(Path(tmp) / "c1c" / "measurement.json", data)
            with self.assertRaisesRegex(ValueError, "do not match"):
                inputs(study(), rows)
