"""Use tiny random weights to test the CPU translation protocol offline."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sanskrit_mt.cpu.inference import checked_decode, generate, prepare_nllb
from sanskrit_mt.cpu.layout import ablations
from sanskrit_mt.cpu.matching import held_out_means
from sanskrit_mt.cpu.roles import log_probabilities
from sanskrit_mt.cpu.scripts import length_effect, script_sample
from sanskrit_mt.cpu.unknown import analyze


class SmallTokenizer:
    """Two target lengths with a forced language ID, EOS and right padding."""

    def __call__(self, source=None, text_target=None, **kwargs):
        if text_target:
            return SimpleNamespace(
                input_ids=torch.tensor([[3, 4, 5, 2], [3, 6, 2, 1]]),
                attention_mask=torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
            )
        from transformers import BatchEncoding

        return BatchEncoding(
            {
                "input_ids": torch.tensor([[7, 8, 2], [7, 9, 2]]),
                "attention_mask": torch.ones(2, 3, dtype=torch.long),
            }
        )

    def convert_tokens_to_ids(self, x):
        return 3


class BatchTokenizer(SmallTokenizer):
    eos_token_id = 2
    pad_token_id = 1
    unk_token_id = 10

    def __call__(self, source=None, text_target=None, **kwargs):
        if "return_tensors" not in kwargs:
            return SimpleNamespace(input_ids=[[7, i, 2] for i, _ in enumerate(source)])
        return super().__call__(source, text_target, **kwargs)

    def batch_decode(self, output, **kwargs):
        return [str(ids.tolist()) for ids in output]


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import M2M100Config, M2M100ForConditionalGeneration

        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = M2M100Config(
            vocab_size=16,
            d_model=8,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=16,
            decoder_ffn_dim=16,
            decoder_start_token_id=2,
            pad_token_id=1,
            eos_token_id=2,
        )
        cls.model = M2M100ForConditionalGeneration(config).to("cpu").eval()
        cls.tok = SmallTokenizer()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_log_probabilities_match_independent_prefix_scoring(self):
        actual = log_probabilities(self.model, self.tok, [("x", "a"), ("y", "b")])
        sources = self.tok(["x", "y"])
        for i, labels in enumerate(([3, 4, 5, 2], [3, 6, 2])):
            expected = 0
            with torch.inference_mode():
                for j in range(1, len(labels)):
                    out = self.model(
                        input_ids=sources["input_ids"][i : i + 1],
                        decoder_input_ids=torch.tensor([[2] + labels[:j]]),
                        use_cache=False,
                    )
                    expected += torch.log_softmax(out.logits[0, -1], dim=-1)[labels[j]].item()
            self.assertEqual(actual[i][1], len(labels) - 1)
            self.assertAlmostEqual(actual[i][0], expected, places=5)

    def test_hook_checks_unmasked_logits_and_releases(self):
        layer = self.model.get_output_embeddings()
        kwargs = {
            "forced_bos_token_id": 3,
            "max_new_tokens": 8,
            "no_repeat_ngram_size": 3,
            "do_sample": False,
        }
        with torch.inference_mode():
            result = checked_decode(self.model, self.tok(["x", "y"]), kwargs)
            self.assertTrue(result[:, 1].eq(3).all())
            self.assertEqual(len(layer._forward_hooks), 0)
            hook = layer.register_forward_hook(lambda m, args, out: out * float("nan"))
            try:
                with self.assertRaises(FloatingPointError):
                    checked_decode(self.model, self.tok(["x", "y"]), kwargs)
                self.assertEqual(len(layer._forward_hooks), 1)
            finally:
                hook.remove()

    def test_complete_cache_reuses_all_rows_without_reloading_weights(self):
        with (
            TemporaryDirectory() as path,
            patch("sanskrit_mt.nllb.pinned_model") as check,
            patch("sanskrit_mt.nllb.tokenizer_for", return_value=BatchTokenizer()),
            patch("sanskrit_mt.cpu.inference.configure"),
            patch("transformers.AutoModelForSeq2SeqLM.from_pretrained", return_value=self.model) as load,
            patch("builtins.print"),
        ):
            study = SimpleNamespace(
                base=Path(path),
                work=Path(path),
                code="c3d",
                config={
                    "model": {"target_lang": "eng_Latn"},
                    "decode": {"max_new_tokens": 8, "length_penalty": 1.0},
                },
                params={},
                inputs={},
            )
            get, tok = prepare_nllb(study, "b0")
            check.assert_called_once()
            load.assert_not_called()
            texts = ["x", "y", "x"]
            original = generate(study, "b0", texts, get, tok, limit=8)
            load.assert_called_once()
            self.assertEqual(original[0], original[2])
            again, tok = prepare_nllb(study, "b0")
            self.assertEqual(generate(study, "b0", texts, again, tok, limit=8), original)
            self.assertEqual(check.call_count, 2)
            load.assert_called_once()
            generate(study, "b0", texts, again, tok, limit=8, block=3)
            self.assertEqual(load.call_count, 2)
            censored = generate(study, "b0", texts, again, tok, limit=8, suppress_unk=True)
            self.assertTrue(all(x["unknown_tokens"] == 0 for x in censored))
            self.assertEqual(len(list(Path(path).glob("generation/*/*.json"))), 3)


class TextControlTests(unittest.TestCase):
    def test_unknown_suppression_keeps_empty_group(self):
        blank = {"prediction": "", "unknown_tokens": 254, "capped": True, "truncated": False}
        good = {"prediction": "It was a bird.", "unknown_tokens": 0, "capped": False, "truncated": False}
        rows = [{"work": k, "en": good["prediction"]} for k in ("one", "two")]
        predictions = {"greedy": [blank, good], "suppress": [good, good]}
        result = analyze(rows, predictions)
        self.assertEqual(result["greedy"]["greedy_empty"]["unknown_loop"], 1)
        self.assertEqual(result["suppress"]["greedy_empty"]["empty"], 0)
        self.assertEqual(result["suppress"]["greedy_nonempty"]["n"], 1)
        self.assertGreater(result["suppress"]["vs_greedy"]["delta"], 0)
        with self.assertRaises(ValueError):
            analyze(rows, {"greedy": [blank, good], "suppress": [blank, good]})

    def test_paired_length_differences(self):
        rows = [
            {
                "work": work,
                "en": "right",
                "outputs": {
                    "before": {"input_tokens": 10, "prediction": "right"},
                    "after": {"input_tokens": length, "prediction": output},
                },
            }
            for work in ("A", "B")
            for length, output in [(8, "right"), (10, "rig"), (12, "xyz")]
        ]
        result = length_effect(rows, "before", "after")
        self.assertEqual(result["longer"], 2)
        self.assertEqual(result["shorter"], 2)
        self.assertAlmostEqual(result["spearman"], -1.0)
        self.assertAlmostEqual(result["spearman_after_work_demeaning"], -1.0)
        self.assertIsNone(length_effect(rows, "before", "before")["spearman"])

    def test_remove_punctuation_or_words(self):
        sample = ablations("ā mā | 23 śrī.")
        self.assertEqual(sample["letters"], "ā mā śrī")
        self.assertEqual(sample["layout"], "x x | ## x.")

    def test_center_on_other_documents(self):
        matrix = np.array([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [2.0, 3.0]])
        books = np.array(["A", "A", "B", "B"])
        block = held_out_means(matrix, matrix, books)
        self.assertAlmostEqual(block(1, 3)[0, 2], 1.0, places=5)
        self.assertAlmostEqual(block(1, 3)[1, 1], 1 / np.sqrt(5), places=5)

    def test_fixed_stratified_script_sample(self):
        demo = SimpleNamespace(
            validation=[
                {"work": work, "script": "iast" if i < 40 else "other", "id": (work, i)}
                for work in ("one", "two")
                for i in range(45)
            ]
        )
        self.assertEqual(list(script_sample(demo)), list(script_sample(demo)))
        items = list(script_sample(demo))
        self.assertEqual(len({r["id"] for r in items}), 60)
        self.assertEqual(sum(r["work"] == "two" for r in items), 30)
        self.assertTrue(all(r["script"] == "iast" for r in items))
