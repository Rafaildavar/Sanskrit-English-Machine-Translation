"""Offline checks for the matched SONAR E1S comparison and its input boundaries."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.sonar_api.analyze import ROOT, paired, sensitivity, verify
from scripts.sonar_api.evaluate import read_scores
from scripts.sonar_api.infer import Client, translate
from scripts.sonar_api.prepare import (
    MODEL,
    STRICT_RETRY,
    build_prompt,
    reconstruct,
    sha,
)
from scripts.sonar_api.score_bleurt import BLEURT_REV, pair_hash


def fixture():
    return dict(
        experiment="E1S",
        k=10,
        examples_in_prompt=10,
        sentence_id="test:v:1",
        source_text="original query",
        reference_translation="held out answer",
        retrieved_sentence_ids=[f"train:w:{i}" for i in range(10)],
        retrieved_examples=[
            {"source": f"source {i}", "target": f"answer {i}"} for i in range(10)
        ],
    )


class SonarTest(unittest.TestCase):
    def test_reverse_neighbors_and_keep_reference_separate(self):
        r = fixture()
        p = reconstruct(r)
        self.assertNotIn(r["reference_translation"], json.dumps(p))
        self.assertLess(p["prompt"].index("answer 9"), p["prompt"].index("answer 0"))
        self.assertTrue(
            p["prompt"].endswith("Sanskrit: original query\nEnglish translation:")
        )
        r["reference_translation"] = "a different reference"
        self.assertEqual(p, reconstruct(r))

    def test_literal_marker_and_shortened_context(self):
        r = fixture()
        r["retrieved_examples"][0]["target"] = "Sanskrit: literal inside a translation"
        r["examples_in_prompt"] = 11
        self.assertEqual(reconstruct(r)["n_examples"], 10)
        r["examples_in_prompt"] = 8
        p = reconstruct(r)
        self.assertEqual(p["n_examples"], 7)
        self.assertNotIn("answer 7", p["prompt"])
        self.assertIn("answer 6", p["prompt"])

    def test_self_retrieval_rejected(self):
        r = fixture()
        r["retrieved_sentence_ids"][3] = r["sentence_id"]
        with self.assertRaises(ValueError):
            reconstruct(r)

    @patch("scripts.sonar_api.infer.requests.get")
    def test_refuse_wallet_or_wrong_tier(self, get):
        for tier, wallet in (("free", {}), ("pro", None)):
            get.return_value.json.return_value = dict(
                tier=tier, wallet=wallet, key={"billing_mode": "subscription"}
            )
            with self.assertRaisesRegex(RuntimeError, "Free subscription"):
                Client("unit-test")

    @patch("scripts.sonar_api.infer.bad_flags", side_effect=[["source_copy"], []])
    def test_exactly_one_strict_retry_then_resume(self, flags):
        class Fake:
            calls = []

            def request(self, prompt):
                self.calls.append(prompt)
                return {"output": "test translation", "prompt_sha256": sha(prompt)}

        r = fixture()
        p = reconstruct(r)
        client = Fake()
        with tempfile.TemporaryDirectory() as d:
            first = translate(client, Path(d), p, 0)
            self.assertEqual(first, translate(client, Path(d), p, 0))
            changed = dict(p, prompt="changed", prompt_sha256=sha("changed"))
            with self.assertRaisesRegex(ValueError, "Incompatible checkpoint"):
                translate(client, Path(d), changed, 0)
        self.assertEqual(flags.call_count, 2)
        self.assertEqual(first["requested"], MODEL)
        self.assertEqual(
            client.calls,
            [
                p["prompt"],
                build_prompt(r["source_text"], r["retrieved_examples"], strict=True),
            ],
        )
        self.assertIn(STRICT_RETRY, client.calls[-1])

    def test_wrong_english_pair_rejected(self):
        pair = dict(sentence_id="x", reference="old", translation="answer")
        record = {
            "metric": "Google BLEURT-20",
            "revision": BLEURT_REV,
            "batch_check": None,
            "rows": [dict(sentence_id="x", pair_sha256=pair_hash(pair), bleurt=0.4)],
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "arm.json"
            path.write_text(json.dumps(record))
            self.assertEqual(read_scores(path, [pair])[0], [0.4])
            with self.assertRaisesRegex(ValueError, "pair mismatch"):
                read_scores(path, [dict(pair, reference="other")])

    def test_paired_sign_and_work_weights(self):
        rows = [
            dict(qwen3_bleurt=0.5, qwen4_bleurt=value, work_id=work)
            for value, work in [(1, "a"), (1, "a"), (0, "b")]
        ]
        result = paired("all", rows, "bleurt")
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (2, 0, 1))
        self.assertAlmostEqual(result["delta"], 1 / 6)
        self.assertAlmostEqual(sensitivity(rows, "bleurt")["delta"], 1 / 6)

    def test_saved_result(self):
        verify(ROOT)
        with (ROOT / "paired_scores.csv").open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(sum(int(r["reference_in_demo"]) for r in rows), 9)
        self.assertEqual(sum(int(r["same_work_demo"]) for r in rows), 132)
        self.assertEqual(sum(int(r["n_examples"]) < 10 for r in rows), 8)
        self.assertAlmostEqual(
            paired("all", rows, "bleurt")["qwen3"], 0.5042577017843723, places=12
        )
        for r in rows:
            self.assertAlmostEqual(
                float(r["qwen3_bleurt_recheck"]), float(r["qwen3_bleurt"]), delta=1e-4
            )
            for metric in ("bleurt", "chrf"):
                self.assertAlmostEqual(
                    float(r["delta_" + metric]),
                    float(r["qwen4_" + metric]) - float(r["qwen3_" + metric]),
                    places=10,
                )


if __name__ == "__main__":
    unittest.main()
