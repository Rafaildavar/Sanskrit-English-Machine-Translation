"""Controls for the C5b matched-voice diagnostic."""

import unittest

from sanskrit_mt.cpu.content import lexical_metrics, probes
from sanskrit_mt.cpu.roles import templates
from sanskrit_mt.cpu.voice import checked, parse, preference


class VoiceTests(unittest.TestCase):
    def test_both_directions_in_both_voices(self):
        events = {r["id"]: r for r in [*templates(), *templates(cross=True)]}
        for probe in probes():
            if probe["style"] != "passive":
                continue
            e = events[probe["id"]]
            self.assertEqual(parse(e["right"], e), ("active", "correct"))
            self.assertEqual(parse(e["wrong"], e), ("active", "reversed"))
            for direction in ("correct", "reversed"):
                self.assertEqual(parse(probe[direction], e), ("passive", direction))

    def test_abstain_and_optional_variants(self):
        e = next(templates())
        self.assertEqual(e["right"], "Rama sees Krishna.")
        for text in (
            "Rama does not see Krishna.",
            "Krishna is not seen by Rama.",
            "Krishna is seen by Rama and Shiva.",
            "Rama sees Krishna. Rama sees Krishna.",
            "Rama sees Rama.",
            "Rama follows Krishna.",
            "Rama and Krishna",
            "The king of Krishna is seen by Rama.",
        ):
            self.assertEqual(parse(text, e, expanded=True), ("unknown", "unknown"))
        self.assertEqual(parse("Kṛṣṇa is seen by Lord Ram.", e), ("unknown", "unknown"))
        self.assertEqual(parse("Kṛṣṇa is seen by Lord Ram.", e, expanded=True), ("passive", "correct"))

    def test_metric_agreement_uses_the_generated_direction(self):
        e = next(templates())
        for metric in lexical_metrics(sentence=True).values():
            refs = (e["right"], e["wrong"])
            self.assertEqual(preference(metric, e["wrong"], refs, "reversed"), "agree")
            self.assertEqual(preference(metric, e["right"], refs, "reversed"), "oppose")
            self.assertEqual(preference(metric, e["right"], refs[:1] * 2, "correct"), "tie")

    def test_check_sampling_keys(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            list(checked([]))
        invalid = dict(kind="names", system="e1", id="invalid", order="osv")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            list(checked([invalid]))
