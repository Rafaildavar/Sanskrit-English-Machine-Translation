"""Boundary interventions must keep the original spelling, including combining marks."""

import random
import unittest

from sanskrit_mt.cpu.boundaries import aligned_boundaries, changes, parts


class BoundaryTests(unittest.TestCase):
    def test_insert_remove_without_respelling(self):
        a = "लभन्ते ब्रह्मनिर्वाणमृषयः क्षीणकल्मषाः छिन्नद्वैधा यतात्मानः सर्वभूतहिते रताः"
        b = "लभन्ते ब्रह्म निर्वाणम् ऋषयः क्षीण कल्मषाः छिन्न द्वैधाः यत आत्मानः सर्व भूत हिते रताः"
        edit, reason = changes(a, b, random.Random(42))
        self.assertIsNone(reason)
        self.assertEqual(edit, changes(a, b, random.Random(42))[0])
        self.assertEqual(len(edit["positions"]), 5)
        for key, original, difference in (("insert", a, 5), ("remove", b, -5)):
            edited = edit["readings"][key]
            control = edit["readings"][key + "_random"]
            old, before, edges = parts(original)
            new, after, _ = parts(edited)
            self.assertEqual(old, new)
            self.assertEqual(old, parts(control)[0])
            self.assertEqual(len(after) - len(before), difference)
            self.assertEqual(len(control.split()), len(edited.split()))
            self.assertTrue((before ^ after).issubset(edges))
            self.assertFalse((before ^ after) & (before ^ parts(control)[1]))

    def test_ambiguity_and_missing_controls(self):
        self.assertEqual(aligned_boundaries("abcdefabcdef", "abc defabc def"), [])
        self.assertEqual(changes("abcdef", "abcdef", random.Random(42))[1], "no_alignment")
        self.assertEqual(changes("abcdef", "abc def", random.Random(42))[1], "few_controls")
        # A boundary within a combining sequence cannot be moved.
        self.assertEqual(aligned_boundaries("abcdef\u0301ghi", "abcdef \u0301ghi"), [])
