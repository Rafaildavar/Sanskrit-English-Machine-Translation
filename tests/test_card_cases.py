import unittest

from sanskrit_mt.cpu.case_controls import best_weight, controls, grid, summarize


class RoleControlsTests(unittest.TestCase):
    def test_candidate_orientation(self):
        main = dict(osv=-2, bare_osv=-3, average=0)
        reverse = dict(sov=4, bare=3, average=1)
        result = controls(main, reverse, "osv", "bare_osv", "sov", "bare")
        self.assertEqual((result["stripped"], result["exchange"]), (1, 2))
        flipped = controls(
            *({k: -v for k, v in r.items()} for r in (main, reverse)), "osv", "bare_osv", "sov", "bare"
        )
        self.assertEqual(flipped, {k: -v for k, v in result.items()})
        with self.assertRaises(ValueError):
            controls(main, dict(reverse, bare=2), "osv", "bare_osv", "sov", "bare")

    def test_balance(self):
        rows = [
            dict(order=order, id=i, group="a", margin=dict(base=1, bare=1), per_token=dict(base=1, bare=1))
            for i in range(2)
            for order in ("sov", "osv")
        ]
        self.assertEqual(best_weight(grid(rows)), 0)
        result = summarize(rows, 1)
        self.assertEqual(result["quartets"]["correct"]["base"], 1)
        self.assertEqual(result["quartets"]["correct"]["tuned"], 0)
        self.assertEqual(result["all"]["ties"]["tuned"], 4)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], 1)


class NaturalControlsTests(unittest.TestCase):
    def test_surface_and_involution(self):
        from sanskrit_mt.cpu.case_transfer import edit

        for pair in (("rāmaḥ", "kṛṣṇam"), ("kṛṣṇam", "rāmaḥ")):
            new = edit(*pair, "exchange")
            self.assertNotEqual(pair, new)
            self.assertEqual(edit(*new, "exchange"), pair)
            self.assertEqual(edit(*pair, "stripped"), edit(*new, "stripped"))
        self.assertIsNone(edit("rājā", "siṃham", "exchange"))
        self.assertEqual(edit("rājā", "siṃham", "stripped"), ("rājā", "siṃha"))
        self.assertIsNone(edit("rājā", "haṃsau", "stripped"))

    def test_fallback_keeps_unedited_choice(self):
        from sanskrit_mt.cpu.case_transfer import summarize

        scores = {"VSO": dict(base=[1, 1], exchange=[1, 1], stripped=[-1, -1])}
        data = summarize([dict(scores=scores, observed="VSO", exchange=False, stripped=True)])
        self.assertEqual(data["eligible"]["exchange"], 0)
        self.assertEqual(data["correct"], dict(base=1, exchange=1, stripped=0))


class LexicalControlTests(unittest.TestCase):
    def test_substitute_in_surface_order(self):
        from sanskrit_mt.cpu.case_generation import replacements

        rows = list(replacements(["putram", "rājā"], "āha", 1))
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            [x["source_IAST"] for x in rows],
            ["rāmam āha kṛṣṇaḥ", "rāma āha kṛṣṇa", "kṛṣṇam āha rāmaḥ", "kṛṣṇa āha rāma"],
        )
        self.assertFalse(any(x["regular"] for x in rows))
        self.assertEqual(list(replacements(["rājā", "haṃsau"], "dadarśa", 2)), [])
        self.assertEqual(list(replacements(["kṛṣṇam", "rāmam"], "āha", 0)), [])
        self.assertTrue(all(x["regular"] for x in replacements(["naraḥ", "kṛṣṇam"], "āha", 2)))


class MaskedDecodingTests(unittest.TestCase):
    def test_reverse_mapping_depends_on_position_and_assignment(self):
        from sanskrit_mt.cpu.case_decoding import attach
        from sanskrit_mt.cpu.case_generation import question
        from sanskrit_mt.cpu.role_panel import digest

        event = dict(observed="OVS", a="X", b="Y", right="X saw Y.")
        row = dict(
            names=["Rama", "Krishna"],
            prediction="Krishna saw Rama.",
            system="e1",
            id="i",
            assignment=0,
            treatment="marked",
            regular=True,
            capped=False,
        )
        key = digest(question(event, row))
        answers = {key: ("A", False)}
        self.assertEqual(attach(event, row, answers)["strict"], "preserved")
        self.assertEqual(attach(dict(event, observed="SOV"), row, answers)["strict"], "reversed")
        self.assertEqual(attach(event, dict(row, names=row["names"][::-1]), answers)["strict"], "reversed")
        self.assertEqual(attach(event, row, {key: ("A", True)})["strict"], "unclear")


class CanonicalInputTests(unittest.TestCase):
    def test_surface_names_stay_with_words(self):
        from sanskrit_mt.cpu.canonical_generation import PAIRS, substitute

        x = list(substitute(["putram", "rājā"], "āha", 1, PAIRS["additional"]))
        self.assertEqual(len(x), 6)
        self.assertEqual(x[0]["source_IAST"], "arjunam āha bhīmaḥ")
        self.assertEqual(x[1]["source_IAST"], "bhīmaḥ arjunam āha")
        self.assertEqual(x[2]["source_IAST"], "arjunam bhīmaḥ āha")
        self.assertEqual(x[4]["source_IAST"], "arjunaḥ bhīmam āha")
        self.assertEqual(x[0]["names"], x[2]["names"])
        self.assertFalse(list(substitute(["rājā", "haṃsau"], "dadarśa", 2, PAIRS["original"])))


class CanonicalHistoryTests(unittest.TestCase):
    def test_histogram_counts_events_not_outputs(self):
        from sanskrit_mt.cpu.canonical_generation import MODES, PAIRS
        from sanskrit_mt.cpu.canonical_roles import summary

        rows = [
            {
                m: [
                    dict(pair=pair, strict="preserved" if j else "unclear", label="preserved", capped=False)
                    for pair in PAIRS
                    for j in (0, 1)
                ]
                for m in MODES
            }
        ]
        self.assertEqual(summary(rows)["canonical"]["histogram"], [0, 0, 1, 0, 0])
        self.assertEqual(summary(rows, "additional")["canonical"]["histogram"], [0, 1, 0])


class RestoringNamesTests(unittest.TestCase):
    def test_position_not_english_direction(self):
        from sanskrit_mt.cpu.restore_names import fill, select

        entries = [
            ("original", ["Krishna", "Rama"], "Rāma follows Krishna.", False),
            ("additional", ["Arjuna", "Bhima"], "Bhimma follows Arjun", False),
        ]
        result = select(entries, cross_pair=True)
        self.assertEqual(fill(result, ["the sage", "the king"]), "The king follows the sage.")
        self.assertIsNone(select(entries[:1] * 2, cross_pair=True))
        self.assertEqual(select(entries[:1] * 2, cross_pair=False), result)

    def test_unreliable_output_or_unknown_dictionary(self):
        from sanskrit_mt.cpu.restore_names import anonymize, lookup

        for line in ("Krishna Rama said", "Rama saw Rama and Krishna.", "Lord Krishna answered."):
            self.assertIsNone(anonymize(line, ["Krishna", "Rama"]))
        x = dict(id="i", a="A", b="B", sov="x y v", first="O")
        self.assertIsNone(lookup(x, {"i": x}, exclude=True))
        self.assertEqual(lookup(x, {"i": x}, exclude=False), ["B", "A"])
        self.assertEqual(lookup(x, {"i": x, "j": dict(x, id="j")}, exclude=True), ["B", "A"])


class RomanizationTests(unittest.TestCase):
    def test_isolated_iast_forms_keep_source_order(self):
        from sanskrit_mt.cpu.render_names import participants, render

        self.assertEqual(render("kṛṣṇam"), "Krishna")
        self.assertEqual(render("śāntā"), "Shanta")
        self.assertEqual(participants("kṛṣṇam āha rāmaḥ", "āha"), ["Krishna", "Rama"])
        self.assertEqual(participants("rāmaḥ kṛṣṇam uvāca sma", "uvāca sma"), ["Rama", "Krishna"])
        with self.assertRaises(ValueError):
            participants("iti rāmaḥ kṛṣṇam uvāca", "uvāca")

    def test_only_whole_words_in_uncapped_output_count(self):
        from sanskrit_mt.cpu.render_names import gates

        terms = ["Rama", "Krishna"]
        outputs = [("Rāma and Krishnam", False), ("Rama saw Krishna", True)]
        self.assertFalse(gates(terms, outputs)["attested"])
        outputs.append(("Krishna.", False))
        self.assertEqual(gates(terms, outputs), dict(attested=True, together=False, all=True))

    def test_anonymous_selection_and_fallback(self):
        from sanskrit_mt.cpu.render_names import choose

        candidates = [
            ("one", ["Rama", "Krishna"], "Krishna saw Rama.", False),
            ("two", ["Bhima", "Arjuna"], "Arjuna saw Bhima.", False),
        ]
        rows = list(
            choose(
                "sugrīvam rāmaḥ dadarśa",
                "dadarśa",
                [("Rama", False), ("Sugriva", False)],
                "Original.",
                candidates,
            )
        )
        self.assertEqual(
            [r["prediction"] for r in rows], ["Rama saw Sugriva.", "Original.", "Rama saw Sugriva."]
        )


class TermAuditTests(unittest.TestCase):
    def test_exact_match_is_sensitive_to_role_and_english_head(self):
        from sanskrit_mt.cpu.rendered_roles import matches

        self.assertEqual(matches(["Rāma", "Rajana"], ["Rama", "the king"]), 1)
        self.assertEqual(matches(["Rama", "Krishna"], ["Krishna", "Rama"]), 0)
        self.assertEqual(matches(["RAma", "the King"], ["Rama", "the king"]), 2)


class IsolatedGenerationTests(unittest.TestCase):
    def test_isolated_term_filter(self):
        from sanskrit_mt.cpu.isolated_generation import clean

        for word, expected in [
            ("The prince.", "the prince"),
            ("the", ""),
            ("Śānta.", "Śānta"),
            ("he", ""),
            ("The city is", ""),
            ("a king king", ""),
            ("the king!", ""),
            ("King's son", "King's son"),
        ]:
            r = dict(prediction=word, capped=False, unknown_tokens=0, truncated=False)
            self.assertEqual(clean(r), expected)
            self.assertFalse(clean(dict(r, capped=True)))
            self.assertFalse(clean(dict(r, unknown_tokens=1)))

    def test_optional_second_form_is_local_to_a_position(self):
        from sanskrit_mt.cpu.isolated_generation import candidate

        data = [("the king", "the ruler"), ("", "the lion")]
        q = list(candidate("{0} saw {1}.", "Baseline", data))
        self.assertEqual(
            [r["prediction"] for r in q],
            ["Baseline", "The ruler saw the lion.", "The king saw the lion.", "Baseline"],
        )
        self.assertFalse(
            any(r["active"] for r in candidate("{0} to {1}", "baseline", [("a", "A"), ("a", "A")]))
        )


class IsolatedCoverageTests(unittest.TestCase):
    def test_role_order_is_observed_and_articles_count(self):
        from sanskrit_mt.cpu.isolated_roles import coverage

        event = dict(id="a", sov="rāmaḥ sūtam āha", first="O", a="Rama", b="the driver")
        result = coverage([dict(id="a", terms=["driver", "RAMA"])], {"a": event})
        self.assertEqual(result["exact"], 1)
        self.assertEqual(result["both"], 0)
        self.assertEqual(result["both_without_article"], 1)


class TrainCountsTests(unittest.TestCase):
    def test_once_per_segment_and_dice(self):
        from sanskrit_mt.cpu.term_counts import Associations, english, root

        model = Associations()
        for i in range(10):
            src = {"rāma"} if i < 4 else set()
            words = english("Rāma Rama and the sea" if i < 3 else "Sea sea!")
            model.update(src, *words)
        rec = model.estimate("rāma", 3)
        self.assertEqual(rec["term"], "Rama")
        self.assertEqual(rec["joint"], 3)
        self.assertAlmostEqual(rec["score"], 6 / 7)
        self.assertEqual(root("rāmaḥ"), root("rāmaṃ"))
        self.assertEqual(root("kṛṣṇam"), "kṛṣṇa")
        self.assertEqual(model.estimate("rāma", 5)["term"], "")
        self.assertNotIn("the", model.en)

    def test_other_works_control(self):
        from sanskrit_mt.cpu.term_counts import outside

        q = dict(work_id="A", sources=[dict(file="corpus/A.tsv")])
        self.assertFalse(outside(q, {"A"}))
        self.assertTrue(outside(q, {"B"}))
        self.assertFalse(outside(dict(q, work_id=None), {"B"}))
        self.assertFalse(outside(dict(q, sources=[dict(file="itihasa-part.tsv")]), {"B"}))
        self.assertFalse(outside(dict(q, sources=q["sources"] * 2), {"B"}))


class RelaxedTemplateTests(unittest.TestCase):
    def test_shortest_tiebreak_and_most_frequent(self):
        from sanskrit_mt.cpu.relaxed_templates import vote

        def a(text, capped=False):
            return "a", ["Rama", "Krishna"], text, capped

        x = a("Rama said to Krishna.")
        y = a("Krishna saw Rama.")
        self.assertEqual(vote([x, y]), ("{1} saw {0}.", 1))
        self.assertEqual(vote([x, y, a("RAMA SAID TO KRISHNA!")]), ("{0} said to {1}.", 2))
        self.assertEqual(vote([x, a("Krishna saw Rama.", True)]), ("{0} said to {1}.", 1))
        self.assertEqual(vote([a("Rama.")]), (None, 0))

    def test_confirmation_does_not_read_an_action(self):
        from sanskrit_mt.cpu.relaxed_templates import eligible, evidence

        self.assertTrue(evidence("Krishna", "kṛṣṇam", ""))
        self.assertTrue(evidence("the king", "rājā", "King"))
        self.assertFalse(evidence("the king", "rājā", ""))
        self.assertFalse(eligible(["A", "B"], 1, "supported", False))
        self.assertTrue(eligible(["A", "B"], 1, "plurality", False))
        self.assertFalse(eligible(["A", "B"], 1, "any_two", True))
        self.assertFalse(eligible(["A", "A"], 3, "plurality", True))
