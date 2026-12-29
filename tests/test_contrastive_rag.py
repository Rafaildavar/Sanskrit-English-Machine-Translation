"""Small, offline checks for the train-only Qwen3 pilot."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from sanskrit_mt.contrastive import decode as d
from sanskrit_mt.contrastive import evaluate as ev
from sanskrit_mt.contrastive import notebook as nb
from sanskrit_mt.contrastive import pilot as p
from sanskrit_mt.contrastive import probe
from sanskrit_mt.contrastive import prompts as pr
from sanskrit_mt.contrastive import retry
from sanskrit_mt.contrastive import review


def synthetic():
    # A fixture for split and leakage checks only. The rows are not translations.
    return pd.DataFrame(
        [
            {
                "sentence_id": f"train:{g}:{i}",
                "document_id": f"{g}_{i % 3}",
                "document_group_id": f"{g}_{i % 3}",
                "genre": g,
                "source_text": f"sa {g} iti {i}",
                "target_text": f"target {i}",
            }
            for g in p.GENRES
            for i in range(25)
        ]
    )


def trial():
    records = [
        {
            "panel": "p2_120",
            "id": str(i),
            "genre": genre,
            "source": "tam uvāca",
            "document": "G",
            "has_twin": False,
        }
        for i, genre in enumerate(["epic", "vedic"])
    ]
    outputs = [
        {
            "id": r["id"],
            "panel": r["panel"],
            "arm": name,
            "first": {
                "seconds": 1.0,
                "tokens": 2,
                "capped": False,
                "text": "tam uvāca" if name == "greedy" else "He said to him.",
            },
        }
        for r in records
        for name in d.ARMS
    ]
    refs = {(r["panel"], r["id"]): "He said to him." for r in records}
    return records, outputs, refs


class TestPairing(unittest.TestCase):
    def test_exact_p3_dev_and_removal(self):
        raw = synthetic()
        raw.loc[1, "source_text"] = "SECTION IV 3. iti1 || 2 ||"
        raw.loc[2, "document_id"] = "GK19ragh"
        panels = p.select_panels(raw)
        self.assertEqual(p.clean_p3(raw.loc[1, "source_text"]), "iti")
        dev, pool = panels["p3_60"]
        expected = pd.concat([g.sample(10, random_state=42) for _, g in raw.groupby("genre")])
        self.assertEqual(dev.sentence_id.tolist(), expected.sentence_id.tolist())
        self.assertFalse(pool.document_id.eq("GK19ragh").any())
        self.assertTrue(set(dev.sentence_id) <= set(panels["p2_120"][0].sentence_id))
        for queries, pool in panels.values():
            self.assertTrue(set(queries.sentence_id).isdisjoint(pool.sentence_id))

    def test_reject_test(self):
        df = synthetic()
        df["split"] = "test"
        with tempfile.TemporaryDirectory() as work:
            fn = Path(work) / "train_prepared.csv"
            df.to_csv(fn, index=False)
            with self.assertRaisesRegex(ValueError, "Only train"):
                p.read_train(fn)

    def test_p3_smoke_restores_unused_dev_rows(self):
        raw = synthetic()
        full = p.select_panels(raw)["p3_60"]
        queries, pool = p.p3_smoke_panel(full)
        expected = pd.concat([g.sample(2, random_state=42) for _, g in raw.groupby("genre")])
        self.assertEqual(queries.sentence_id.tolist(), expected.sentence_id.tolist())
        self.assertTrue(set(queries.sentence_id).isdisjoint(pool.sentence_id))
        self.assertEqual(set(pool.sentence_id), set(raw.sentence_id) - set(queries.sentence_id))
        self.assertTrue(pool.groupby("genre").size().eq(23).all())

    def test_work_fallback_for_team_file(self):
        raw = synthetic()
        raw["document_group_id"] = "unknown"
        raw.loc[1, "document_id"] = ""
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "train_prepared.csv"
            raw.to_csv(path, index=False)
            resolved = p.read_train(path)
        self.assertEqual(resolved.document_group_id[0], "doc::" + raw.document_id[0])
        self.assertEqual(resolved.document_group_id[1], "sentence::" + raw.sentence_id[1])

    def test_p2_twin_and_work_filters(self):
        df = synthetic().iloc[:8].copy()
        df["document_group_id"] = ["A", "A", "B", "C", "D", "E", "F", "G"]
        df["source_text"] = ["atha", "tatra", "atha", "rāma", "maya", "deva", "nara", "paśu"]
        query = df.iloc[0]
        sims = np.linspace(0.9, 0.4, 7)
        p2, n = p.ranked_five(query, df.iloc[1:], sims, "p2_120")
        self.assertEqual(n, 1)
        self.assertEqual([x["id"] for x in p2], df.sentence_id.iloc[3:].tolist())
        p3, n = p.ranked_five(query, df.iloc[1:], sims, "p3_60")
        self.assertEqual(p3[0]["id"], df.sentence_id.iloc[1])
        self.assertTrue(p3[1]["twin"])

    def test_source_controls(self):
        texts = {"a": "tatra", "b": "rāmaḥ", "c": "tadā", "d": "sītā"}
        donors = pr.wrong_sources(texts)
        self.assertEqual(donors, pr.wrong_sources(dict(reversed(list(texts.items())))))
        self.assertEqual(set(donors.values()), set(texts))
        self.assertFalse(any(k == v for k, v in donors.items()))
        with self.assertRaises(ValueError):
            pr.wrong_sources({"a": "iti", "b": "iti"})

    def test_examples_are_frozen(self):
        rec = {
            "examples": [(f"src{i}", f"English {i}") for i in range(5)],
            "source": "positive phrase",
            "wrong_source": "negative phrase",
        }
        for panel in p.COHORTS:
            prompts = pr.paired_prompts({**rec, "panel": panel})
            self.assertEqual(
                prompts["source"], prompts["greedy"].replace("positive phrase", "negative phrase")
            )
            self.assertIn("into Sanskrit", prompts["language"])
            self.assertNotIn("Never answer in Sanskrit", prompts["language"])
            for text in prompts.values():
                self.assertEqual(text.count("English: English "), 5)
                self.assertEqual(text.index("src0") < text.index("src4"), panel == "p2_120")

    def test_resolve_and_reject_mismatched_neighbor_ids(self):
        panels = p.select_panels(synthetic())
        texts = list(
            dict.fromkeys(t for pair in panels.values() for g in pair for t in g.source_text)
        )
        idx = {s: i for i, s in enumerate(texts)}
        vectors = np.random.default_rng(42).standard_normal((len(texts), 12))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        bundle = p.freeze_neighbors(panels, vectors, idx, "fixture")
        for name, (queries, pool) in panels.items():
            saved = bundle["panels"][name]
            rows = pr.build_records(name, queries, pool, saved)
            self.assertEqual(len(rows), len(queries))
            self.assertFalse(any("target_text" in row or "reference" in row for row in rows))
            self.assertTrue(all(len(row["examples"]) == 5 for row in rows))
            neighbors = saved["queries"][0]["neighbors"]
            neighbors[-1]["id"] = neighbors[0]["id"]
            with self.assertRaisesRegex(ValueError, "distinct ranked IDs"):
                pr.build_records(name, queries, pool, saved)

    def test_notebook_carries_only_the_supplied_bundle(self):
        import base64
        import zlib

        payload = {"seed": 42, "panels": {"p3_60": {"queries": []}}}
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "bundle.json"
            path.write_text(json.dumps(payload))
            book = nb.build(path)
        code = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
        namespace = {}
        exec(next(s for s in code if s.startswith("BUNDLE_HASH =")), namespace)
        recovered = json.loads(zlib.decompress(base64.b64decode(namespace["FROZEN"])))
        self.assertEqual(recovered, payload)
        self.assertEqual(namespace["BUNDLE_HASH"], p.digest(payload))
        self.assertEqual(len({c["id"] for c in book["cells"]}), len(book["cells"]))
        self.assertNotIn("from .pilot import", "".join(code))
        self.assertNotIn("test-00000", "".join(code))

    def test_copy_flags_and_short_names(self):
        out = "atha rāmaḥ1 ||"
        flags = pr.output_flags(out, out, lambda _: "en")
        self.assertTrue(flags["exact"])
        self.assertFalse(flags["copy"])
        flags = pr.output_flags(
            "śriyaṃ sarasvatīṃ gaurīṃ gaṇeśaṃ", "sriyam sarasvatim gaurim ganesam", lambda _: "sa"
        )
        self.assertTrue(flags["copy"] and flags["non_english"])
        self.assertFalse(pr.output_flags("gaṇeśa", "Lord Gaṇeśa")["bad"])
        self.assertTrue(pr.output_flags("deva", "中文")["forbidden"])
        self.assertTrue(pr.output_flags("deva", "")["bad"])


class TestContrastive(unittest.TestCase):
    def test_margin_reversal_and_guaranteed_winner(self):
        evidence = probe.margins(
            torch.tensor([0.51, 0.49]).log(), torch.tensor([0.98, 0.02]).log(), 0.3
        )
        self.assertAlmostEqual(evidence["gap"], 0.02, places=6)
        self.assertAlmostEqual(evidence["penalty"], 0.294, places=6)
        self.assertAlmostEqual(evidence["margin"], -0.268, places=6)
        self.assertEqual(evidence["winner_id"], 1)
        self.assertFalse(evidence["same_top"])
        strong = probe.margins(
            torch.tensor([0.95, 0.05]).log(), torch.tensor([1.0, 0.0]).log(), 0.7
        )
        self.assertTrue(strong["same_top"])
        self.assertGreater(strong["gap"], 0.7)
        self.assertAlmostEqual(strong["margin"], 0.20, places=6)

    def test_probability_math_and_prefix_broadcast(self):
        p0 = torch.tensor([[0.51, 0.49], [0.14, 0.86], [0.92, 0.08]])
        p1 = torch.tensor([[0.98, 0.02], [0.2, 0.8], [0.1, 0.9]])
        got = d.PairProcessor(0.3)(None, torch.cat((p0, p1)).log())
        torch.testing.assert_close(got[:3].exp(), (p0 - 0.3 * p1).clamp_min(0))
        self.assertTrue(torch.isneginf(got[2, 1]))
        self.assertEqual(got.argmax(-1).tolist(), [1, 1, 0] * 2)
        torch.testing.assert_close(got[3:], got[:3])
        self.assertFalse(torch.isnan(got).any())
        with self.assertRaises(ValueError):
            d.contrast_scores(p0, p1, 1.0)
        with self.assertRaises(ValueError):
            d.PairProcessor(0.1)(None, p0)

    def test_random_pairs_against_upstream_formula(self):
        rng = torch.Generator().manual_seed(7)
        z = torch.randn(2, 7, 111, generator=rng)
        for w in d.WEIGHTS:
            got = d.contrast_scores(*z, w)
            expected = torch.log((z.softmax(-1) * torch.tensor([1, -w])[:, None, None]).sum(0))
            expected = expected.masked_fill(torch.isnan(expected), -torch.inf)
            torch.testing.assert_close(got, expected)

    def test_ban_and_zero(self):
        logits = torch.tensor([[0.0, 2.0, 3.0], [3.0, 1.0, 0.0]])
        z = d.PairProcessor(0.0, torch.tensor([2]))(None, logits.clone())
        self.assertEqual(z.argmax(1).tolist(), [1, 1])
        self.assertEqual(d.PairProcessor(0.0)(None, logits).argmax(1).tolist(), [2, 2])
        bad = d.PairProcessor(0.5, torch.tensor([0, 1, 2]))
        bad(None, logits)
        self.assertTrue(bad.invalid)

    def test_native_qwen_smoke_and_all_weights(self):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=96,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    bos_token_id=1,
                    eos_token_id=2,
                    pad_token_id=0,
                )
            ).eval()
        vocab = {str(i): i for i in range(96)}
        tok = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="3")),
            pad_token="0",
            bos_token="1",
            eos_token="2",
            unk_token="3",
            padding_side="left",
        )
        inputs = [
            dict(greedy=[3, 4, 5], language=[4, 5, 6, 7], source=[3, 7]),
            dict(greedy=[7, 8, 2, 4, 5, 12], language=[5, 6], source=[3, 4, 5, 6]),
        ]

        def generate(name, w):
            return [
                x["text"] for x in d.generate_tokens(model, tok, inputs, "p2_120", name, w, limit=8)
            ]

        baseline = generate("greedy", 0)
        self.assertEqual(baseline, generate("language", 0))
        self.assertEqual(baseline, generate("source", 0))
        self.assertEqual(len(d.ARMS), 9)
        self.assertTrue(any([generate(name, w) != baseline for name, w in d.ARMS.values()]))
        with patch.dict(probe.LIMIT, {"p2_120": 8}):
            for idx, reference in enumerate(generate("source", 0.7)):
                text, trace = probe.trace_branch(model, tok, inputs, idx, "source")
                self.assertEqual(text, reference)
                self.assertTrue(
                    all(x["same_top"] == (x["winner_id"] == x["base_top_id"]) for x in trace)
                )

    def test_safe_resume_and_corrupt_checkpoint(self):
        rows = [
            {"id": str(i), "source": "sā", "panel": "p2_120", "wrong_source": "saḥ"}
            for i in range(3)
        ]
        triplet = {"greedy": [1], "source": [2], "language": [3]}

        def gen(m, t, inputs, *args):
            return [{"text": "she", "seconds": 0.01, "tokens": 1, "capped": False} for _ in inputs]

        with (
            tempfile.TemporaryDirectory() as dst,
            patch.object(d, "tokenize_triplet", return_value=triplet),
            patch.object(d, "safe_generate", side_effect=gen) as mock,
        ):
            first = d.run_panel(None, None, rows, Path(dst), batch_size=2)
            self.assertEqual(len(first), 27)
            mock.reset_mock()
            self.assertEqual(first, d.run_panel(None, None, rows, Path(dst), batch_size=2))
            self.assertEqual(mock.call_count, 2)  # Only the two warmup calls repeat.
            next(Path(dst).rglob("batch*.json")).write_text('{"signature":"bad"}')
            with self.assertRaisesRegex(ValueError, "Checkpoint"):
                d.run_panel(None, None, rows, Path(dst), batch_size=2)
            paired_zero = []
            grid = d.run_panel(None, None, rows, Path(dst), batch_size=2, zero_controls=paired_zero)
            self.assertEqual(len(grid), 27)
            self.assertEqual({x["arm"] for x in grid}, set(d.ARMS))
            self.assertEqual([x["arm"] for x in paired_zero], ["paired_zero"] * 3)
            restored = []
            d.run_panel(None, None, rows, Path(dst), batch_size=2, zero_controls=restored)
            self.assertEqual(restored, paired_zero)


class TestSavedOutputs(unittest.TestCase):
    def test_p2_short_exact_and_repeat(self):
        frame = pd.DataFrame(
            [
                dict(
                    experiment="E1",
                    k="5",
                    sentence_id="a",
                    source_text="atha rāmaḥ1 ||",
                    qwen_translation="atha ramah",
                ),
                dict(
                    experiment="E1",
                    k="5",
                    sentence_id="b",
                    source_text="punaḥ",
                    qwen_translation="It was " + "salt-" * 12,
                ),
                dict(
                    experiment="E1",
                    k="5",
                    sentence_id="c",
                    source_text="tatra",
                    qwen_translation="He goes there.",
                ),
            ]
        )
        summary, private = review.review_outputs(frame, lambda _: "en")
        self.assertEqual(private.id.tolist(), ["a", "b"])
        self.assertEqual(summary.iloc[0].copy_n, 0)
        self.assertEqual(summary.iloc[0].short_exact_n, 1)
        self.assertEqual(summary.iloc[0].cap_known_n, 0)
        self.assertEqual(summary.iloc[0].loop_n, 1)
        self.assertEqual(summary.iloc[0].needs_review_n, 2)
        self.assertNotIn("translation", summary)
        self.assertFalse(review.repeated_block("go go go go"))
        self.assertTrue(
            review.repeated_block("he stood by the lake, where the boat was made. " * 4)
        )
        with self.assertRaisesRegex(ValueError, "Duplicate IDs"):
            review.review_outputs(pd.concat([frame, frame]), lambda _: "en")

    def test_p3_first_and_last_are_kept_together(self):
        df = pd.DataFrame(
            [
                dict(
                    condition="DEV_RAG",
                    k=5,
                    source_text="sā",
                    first_output="中文",
                    final_output="She.",
                    sentence_id="a",
                    reference_translation_for_manual_review="she",
                    truncated="False",
                ),
                dict(
                    condition="DEV0",
                    k=None,
                    source_text="sā",
                    first_output="She.",
                    final_output="She.",
                    sentence_id="a",
                    truncated="True",
                ),
            ]
        )
        summary, private = review.review_outputs(df, lambda _: "en")
        self.assertEqual(len(summary), 4)
        self.assertEqual(len(private), 4)
        self.assertEqual(summary.non_english_n.sum(), 1)
        self.assertEqual(summary.needs_review_n.sum(), 2)
        self.assertEqual(summary.capped_n.sum(), 1)
        self.assertEqual(summary.cap_known_n.sum(), 2)
        self.assertTrue(private.loc[private.condition == "DEV_RAG", "reference"].eq("she").all())
        self.assertTrue(private.loc[private.stage == "first", "cap_known"].eq(False).all())

    def test_standalone_review_roundtrip_on_three_formats(self):
        import zipfile

        book = review.build_review()
        ns = {}
        exec("".join(book["cells"][2]["source"]), ns)
        row = dict(id="0002", source="not a real example", translation="", stage="first")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pd.DataFrame([row]).to_csv(path / "pred.csv", index=False)
            (path / "pred.jsonl").write_text(json.dumps(row) + "\n")
            with zipfile.ZipFile(path / "audit.zip", "w") as archive:
                archive.writestr("segments-private.jsonl", json.dumps(row) + "\n")
            for name in ("pred.csv", "pred.jsonl", "audit.zip"):
                data = ns["read_outputs"](path / name)
                summary, private = ns["save_review"](data, path / "out")
                self.assertEqual(summary.empty_n.tolist(), [1])
                self.assertEqual(private.id.tolist(), ["0002"])
                self.assertNotIn(row["source"], (path / "out/review-summary.tsv").read_text())


class TestReporting(unittest.TestCase):
    def test_strict_retry_selection_and_replacement(self):
        # A capped copy triggers one retry, even under the wider policy.
        rows = [
            dict(
                panel="p2_120",
                stage="first",
                arm="greedy",
                id=str(i),
                bad=i < 2,
                copy=i == 0,
                non_english=i == 1,
                empty=False,
                capped=i in (0, 2),
                BLEURT=0.5,
                chrF=20.0,
                seconds=2.0,
            )
            for i in range(120)
        ]
        inputs = {"p2_120": [{"id": r["id"], "source": "unshared source"} for r in rows]}
        meta = dict(
            smoke=False,
            prepared_csv=False,
            selection_sha256=p.digest({}),
            input_sha256=p.digest(inputs),
            generation_sha256="trial",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name, value in [("neighbors", {}), ("manifest", meta), ("inputs-private", inputs)]:
                (path / (name + ".json")).write_text(json.dumps(value))
            private = path / "segments-private.jsonl"
            private.write_text("\n".join(map(json.dumps, rows)))
            previous = retry.flag_groups(path)
            self.assertEqual(previous["bad_ids"], ["0", "1"])
            self.assertEqual(previous["extra_cap_ids"], ["2"])
            self.assertNotIn("unshared source", json.dumps(retry.build_retry(path)))
            fresh = pd.DataFrame(
                [
                    dict(
                        row,
                        copy=False,
                        non_english=False,
                        capped=False,
                        seconds=3.0,
                        BLEURT=(0.4 if row["id"] == "2" else 0.5),
                    )
                    for row in rows[:3]
                ]
            )
            ns = dict(
                PREVIOUS=previous,
                selected=set(fresh.id),
                scored=fresh,
                keep_rule=ev.keep_rule,
                ROOT=path,
                pd=pd,
            )
            exec(
                retry.REPORT.replace(
                    "from IPython.display import display", "display=lambda x:None"
                ),
                ns,
            )
            out = ns["summary"]
            self.assertEqual(out.retry_n.tolist(), [0, 2, 3])
            self.assertEqual(out.copy_n.tolist(), [1, 0, 0])
            self.assertEqual(out.non_english_n.tolist(), [1, 0, 0])
            self.assertEqual(out.capped_n.tolist(), [2, 1, 0])
            self.assertEqual(out.keep_copy.tolist(), [False, True, False])
            np.testing.assert_allclose(out.sec_per_sentence, [2, 2.05, 2.075])
            np.testing.assert_allclose(out.delta_BLEURT, [0, 0, -0.1 / 120])
            private.write_text("\n".join(map(json.dumps, rows[:-1])))
            with self.assertRaisesRegex(ValueError, "greedy"):
                retry.flag_groups(path)
            (path / "inputs-private.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "baseline inputs"):
                retry.flag_groups(path)

    def test_strict_retry_prompt_keeps_the_p2_examples(self):
        demos = [(f"raw {i} ||", f"English {i}") for i in range(5)]
        prompt = pr.render_query("p3_60", "source || 3 ||", demos, retry=True)
        self.assertIn(pr.STRICT_RETRY, prompt)
        self.assertIn("source || 3 ||", prompt)
        for i in range(5):
            self.assertEqual(prompt.count(f"raw {i} ||"), 1)
        self.assertLess(prompt.index("raw 4"), prompt.index("raw 0"))
        with self.assertRaisesRegex(ValueError, "no retries"):
            pr.render_query("p2_120", "source", demos, retry=True)

    def test_batch_optimization_guard(self):
        examples = pd.DataFrame(
            {"reference": ["x" * i for i in range(1, 21)], "translation": ["a"] * 20}
        )

        class Fixed:
            def __init__(self, path):
                self.path = path

            def score(self, references, candidates, batch_size):
                return np.array([len(r) / 20 for r in references])

            def close(self):
                pass

        class Dynamic(Fixed):
            bias = 0.000001

            def score(self, **kwargs):
                return super().score(**kwargs) + self.bias

        stub = SimpleNamespace(BleurtScorer=Fixed, LengthBatchingBleurtScorer=Dynamic)
        tf = SimpleNamespace(config=SimpleNamespace(set_visible_devices=lambda *_: None))
        loaded = {"bleurt": SimpleNamespace(score=stub), "tensorflow": tf}
        with tempfile.TemporaryDirectory() as work, patch.dict(sys.modules, loaded):
            ckpt = Path(work) / "BLEURT-20"
            ckpt.mkdir()
            (ckpt / "bleurt_config.json").write_text('{"dynamic_seq_length": true}')
            (ckpt / ".ready").touch()
            scorer = ev.get_scorer(work, examples)
            self.assertIsInstance(scorer, Dynamic)
            self.assertEqual(scorer.pilot_batching_check["n"], 8)
            Dynamic.bias = 0.003
            self.assertIs(type(ev.get_scorer(work, examples)), Fixed)
            self.assertIs(type(ev.get_scorer(work)), Fixed)

    def test_paired_estimates_and_short_sensitivity(self):
        frame = ev.collect_rows(*trial(), detect_language=lambda _: "en")

        class Model:
            def score(self, references, candidates, batch_size):
                return [float(r == c) for r, c in zip(references, candidates)]

        with tempfile.TemporaryDirectory() as tmp:
            frame = ev.add_bleurt(frame, Model(), tmp)
            pd.testing.assert_frame_equal(frame, ev.add_bleurt(frame, None, tmp))
            path = next(Path(tmp).rglob("bleurt-*.json"))
            corrupt = json.loads(path.read_text())
            corrupt["values"][0] += 0.1
            path.write_text(json.dumps(corrupt))
            with self.assertRaisesRegex(ValueError, "BLEURT checkpoint"):
                ev.add_bleurt(frame, None, tmp)
        summary, effects, genres = ev.summarize(frame, reps=50)
        self.assertEqual(len(summary), 9)
        self.assertEqual(len(genres), 18)
        self.assertFalse(summary.keep_copy.any())
        self.assertTrue(summary.keep_copy_incl_short.iloc[1:].all())
        self.assertTrue(effects[effects.metric == "BLEURT"].ci_low.eq(1).all())

    def test_zero_control_accounting(self):
        records, outputs, refs = trial()
        controls = [dict(x, arm="paired_zero") for x in outputs if x["arm"] == "greedy"]
        controls[1]["first"] = dict(controls[1]["first"], text="He said to him.")
        frame = ev.collect_rows(records, outputs, refs, lambda _: "en", zero_controls=controls)
        frame["BLEURT"] = (frame.translation == frame.reference).astype(float)
        audit = ev.zero_comparison(frame).iloc[0]
        self.assertEqual(audit.changed, 1)
        self.assertEqual(audit.delta_BLEURT, 0.5)
        frame.loc[frame.id == "1", "document"] = "GK19ragh"
        checks = ev.sensitivity(frame)
        self.assertEqual(len(checks), 16)
        self.assertTrue(checks[checks.check == "exclude_GK19ragh"].n.eq(1).all())
        self.assertTrue(checks[checks.check == "vs_paired_zero"].delta_BLEURT.eq(0.5).all())
        self.assertTrue(checks.keep_copy_incl_short.all())
        self.assertFalse(checks.keep_copy.any())
        frame["panel"] = "p3_60"
        frame["twin"] = frame.id.eq("0")
        filtered = ev.sensitivity(frame)
        self.assertTrue(filtered[filtered.check == "exclude_retrieved_twins"].n.eq(1).all())
        with self.assertRaisesRegex(ValueError, "Missing"):
            ev.collect_rows(records, outputs, refs, lambda _: "en", zero_controls=controls[:1])
        with self.assertRaisesRegex(ValueError, "Partial arm grid"):
            ev.summarize(frame, reps=50)

    def test_strict_gate_and_no_silent_drops(self):
        self.assertTrue(ev.keep_rule(-1, 0, 0))
        self.assertFalse(ev.keep_rule(-1, -1e-8, 10))
        self.assertFalse(ev.keep_rule(-1, 1, -1e-8))
        self.assertFalse(ev.keep_rule(0, 1, 1))
        self.assertFalse(ev.keep_rule(-1, float("nan"), 1))
        records, outputs, refs = trial()
        with self.assertRaises(ValueError):
            ev.collect_rows(records, outputs[:-1], refs)
        outputs[0]["first"]["text"] = ""
        frame = ev.collect_rows(records, outputs, refs, lambda _: "en")
        self.assertTrue(frame.iloc[0]["empty"])
        self.assertEqual(frame.iloc[0].chrF, 0)
        with self.assertRaises(ValueError):
            ev.summarize(frame.assign(BLEURT=np.nan))

    def test_p3_retry_time_is_counted(self):
        records, outputs, refs = trial()
        for row in records + outputs:
            row["panel"] = "p3_60"
        for row in outputs:
            row["first"]["text"] = "中文"
            row["retry"] = {"text": "God", "seconds": 0.4, "tokens": 1, "capped": False}
        refs = {("p3_60", k[1]): r for k, r in refs.items()}
        frame = ev.collect_rows(records, outputs, refs, lambda _: "en")
        self.assertTrue(frame[frame.stage == "first"].seconds.eq(1).all())
        self.assertTrue(frame[frame.stage == "final"].seconds.eq(1.4).all())
        self.assertFalse(frame[frame.stage == "final"].bad.any())
