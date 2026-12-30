"""Cross-check published CPU numbers without the private validation outputs."""

from contextlib import redirect_stdout
import io
import unittest

from sanskrit_mt.config import PROJECT, read_json
from sanskrit_mt.cpu.archive import verify


ROOT = PROJECT / "history"


def study(name):
    return read_json(ROOT / "cpu" / (name + ".json"))


class PublicResultsTests(unittest.TestCase):
    def test_paired_script_and_precision_controls(self):
        data = study("c1")
        systems = data["script"]["systems"]
        self.assertEqual(data["script"]["n"], 360)
        self.assertEqual(len(systems["deva"]["work"]), 12)
        self.assertEqual(data["gita"]["n"], study("c4")["eligible"])
        self.assertEqual(data["mitra"]["n"], 80)
        for key in ("iast", "ascii"):
            self.assertAlmostEqual(
                systems[key]["chrf"] - systems["deva"]["chrf"], systems[key]["paired_work"]["delta"]
            )
            lengths = systems[key]["length_effect"]
            self.assertEqual(sum(lengths[k] for k in ("shorter", "longer", "same_length")), 360)
        precision = data["precision"]
        self.assertEqual(sum(p["pool"] for p in precision.values()), 1630)
        self.assertEqual(sum(p["n"] for p in precision.values()), 24)
        self.assertTrue(all(p["finite_logits"] for p in precision.values()))

    def test_paired_boundary_changes(self):
        d = study("c1b")
        self.assertEqual(d["total"], study("c1")["gita"]["n"])
        self.assertEqual(d["total"], d["n"] + sum(d["excluded"].values()))
        self.assertEqual(d["n"], sum(d["by_chapter"].values()))
        self.assertEqual(d["unique_inputs"], d["n"] * len(d["systems"]))
        for key, result in d["comparisons"].items():
            a, b = key.split("_minus_")
            delta = d["systems"][a]["chrf"] - d["systems"][b]["chrf"]
            for unit in ("verse", "chapter"):
                self.assertAlmostEqual(result[unit]["delta"], delta)
                self.assertEqual(result[unit]["n"], d["n"])
            self.assertEqual(set(result["by_chapter"]), set(d["by_chapter"]))
            self.assertEqual(result["chapter"]["works"], len(d["by_chapter"]))

    def test_unknown_token_interventions(self):
        d = study("c1c")
        self.assertEqual(study("c1")["script"]["ids"], d["ids"])
        baseline = d["systems"]["greedy"]
        self.assertEqual(d["systems"]["suppress"]["has_unknown"], 0)
        for stats in d["systems"].values():
            self.assertAlmostEqual(stats["chrf"] - baseline["chrf"], stats["vs_greedy"]["delta"])
            self.assertEqual(stats["greedy_empty"]["n"], baseline["empty"])
            self.assertEqual(stats["greedy_empty"]["n"] + stats["greedy_nonempty"]["n"], d["n"])
            self.assertLessEqual(stats["wins"] + stats["losses"], stats["changed"])
            for key in ("empty", "capped", "latin_letters", "unknown_loop"):
                self.assertEqual(stats["greedy_empty"][key] + stats["greedy_nonempty"][key], stats[key])

    def test_orders_reproduce_the_same_frames_and_account_for_changed_answers(self):
        order = study("c5c")
        base = study("c5")
        self.assertEqual(order["n"], sum(order["orders"].values()))
        self.assertEqual(len({a["row"] for a in order["anchors"]}), 46)
        for model, sets in order["systems"].items():
            old = base[model]["forced"]["natural"]
            for key in ("sov", "osv"):
                self.assertEqual(sets["all"]["hits"][key.upper()], old[key]["correct"])
            self.assertEqual(sets["unflagged"]["n"], 43)
            self.assertEqual(sets["object_before_subject"]["n"], 12)
            for s in sets.values():
                for a, b in (("front", "observed"), ("front_pair", "front")):
                    diff = s[a + "_minus_" + b]
                    self.assertEqual(s["hits"][a] - s["hits"][b], diff["gains"] - diff["losses"])
                    self.assertAlmostEqual(diff["delta"] * s["n"], diff["gains"] - diff["losses"])
                self.assertEqual(s["hits"], s["per_token"])
                self.assertFalse(any(s["ties"].values()))

    def test_vote_simulation_and_public_card_tables(self):
        from sanskrit_mt.cpu.card_tables import tables

        for name, body in tables().items():
            self.assertEqual((ROOT / "cards" / name).read_text(encoding="utf-8"), body)
        source, d = study("c6"), study("c6c")
        self.assertEqual(d["strict"], source["main"])
        self.assertEqual(d["thresholds"]["3"]["overlap"], source["overlap"])
        self.assertEqual(len(d["unanimous_discrepancies"]), source["unanimous_errors"])
        self.assertEqual(d["by_category"], {"empty": 8, "boundary": 3})
        self.assertEqual(len(d["omit"]), 5)
        for key, base in (("error", source["main"]), ("partial_error", source["overlap"])):
            for name, row in d["simulation"][key].items():
                self.assertAlmostEqual(row["exact"], base["hits"][name])
                self.assertEqual(sum(row["histogram"].values()), 10000)
                self.assertLess(abs(row["exact"] - row["mean"]), 0.1)
        for omitted in d["omit"].values():
            self.assertEqual(omitted["strict"]["budget"], d["strict"]["budget"])
            self.assertGreater(
                omitted["simulation"]["possible"][0], d["simulation"]["error"]["conf"]["possible"][1]
            )

    def test_sanskrit_alignment_and_joint_error_accounting(self):
        d = study("c4e")
        self.assertEqual(d["baseline"], study("c4")["chrf"]["all"])
        spans = d["audit"]["boundaries"]
        self.assertEqual([x["row"] for x in spans], list(range(219)))
        ids = [i for x in spans for i in range(x["first_id"], x["first_id"] + x["span"])]
        self.assertEqual(ids, list(range(229, 459)))
        self.assertEqual(sum(r["span"] == 1 for r in spans), 209)
        self.assertEqual([r["row"] for r in spans if "adjusted" in r], [21, 22])
        self.assertTrue(all(r["margin"] > 0 for r in spans))
        for sample, key in (("all", "baseline"), ("joint", "joint")):
            pairs = [p[sample] for p in d["pairs"] if p[sample]]
            self.assertEqual(len(pairs), d[key]["pairs"])
            for name in ("same", "one", "two"):
                for stat in ("n", "errors"):
                    self.assertEqual(sum(v[name][stat] for v in pairs), d[key][name][stat])
        lost = d["switches"]["introduced"] - d["switches"]["resolved"]
        self.assertEqual(lost, 2 * (d["joint"]["two"]["errors"] - d["joint"]["one"]["errors"]))
        for e in d["example_switches"]:
            self.assertLess(e["margin_first"] * e["margin_mean"], 0)
            self.assertAlmostEqual(e["margin_first"] + e["margin_second"], 2 * e["margin_mean"])

    def test_masked_roles_match_source_and_metrics(self):
        import csv
        from collections import Counter
        from sanskrit_mt.cpu.role_panel import LABELS

        base, d = study("c5"), study("c5d")
        with LABELS.open(encoding="utf-8") as file:
            ratings = list(csv.DictReader(file, delimiter="\t"))
        self.assertEqual(len(set(r["task_sha256"] for r in ratings)), d["unique"])
        self.assertEqual(Counter(r["agent"] for r in ratings), d["codes"])
        self.assertEqual(sum(int(r["borderline"]) for r in ratings), d["borderline"])
        self.assertEqual(d["n"], d["templates"]["n"] + d["corpus"]["n"])
        self.assertEqual(d["grammar"]["agree"], d["grammar"]["n"])
        for s, parts in d["systems"].items():
            for key, stats in parts.items():
                reference = base[s]["free"][key]
                self.assertEqual(stats["n"], reference["n"])
                self.assertEqual(sum(stats["counts"].values()), stats["n"])
                self.assertEqual(sum(stats["strict"].values()), stats["n"])
                self.assertEqual(sum(stats["both"].values()), stats["n"] - reference.get("missing", 0))
                self.assertEqual(sum(stats["forced_correct"].values()), reference["contrast_correct"])
                self.assertEqual(stats["totals"]["capped"], reference["capped"])
        templates = d["templates"]
        for k, v in templates["counts"].items():
            self.assertEqual(
                v,
                sum(
                    templates[q][k]
                    for q in ("prefers_swapped_reference", "prefers_true_reference", "tied_references")
                ),
            )
        with (ROOT / "cards" / "02-minimal-pairs.csv").open(encoding="utf-8") as f:
            examples = list(csv.DictReader(f))
        self.assertEqual(len(examples), 1440)
        self.assertEqual(set(Counter(r["event"] for r in examples).values()), {2})
        self.assertEqual(len({(r["event"], r["correct"], r["swapped"]) for r in examples}), 720)

    def test_short_frame_generation_matches_forced_orders_and_all_rows(self):
        import csv
        from sanskrit_mt.cpu.short_roles import SHORT_LABELS

        c, d = study("c5c"), study("c5e")
        with SHORT_LABELS.open(encoding="utf-8") as file:
            decisions = list(csv.DictReader(file, delimiter="\t"))
        self.assertEqual(len({r["task_sha256"] for r in decisions}), d["unique"])
        self.assertEqual(sum(int(r["borderline"]) for r in decisions), d["borderline"])
        self.assertEqual(d["n"], c["n"] * 6 * 3)
        self.assertEqual(len(d["by_event"]), c["n"])
        self.assertEqual(sum(x["n"] for x in d["by_event"]), d["n"])
        self.assertEqual(sum(d["forced_correct"].values()), d["totals"]["forced"])
        self.assertEqual(sum(d["uncapped"].values()), d["n"] - d["totals"]["capped"])
        for method in ("labels", "strict"):
            for name, count in d["totals"][method].items():
                self.assertEqual(count, sum(e[method][name] for e in d["by_event"]))
        for model, data in d["systems"].items():
            for k, part in {**data["fixed"], **data["all"]["conditions"]}.items():
                self.assertEqual(part["forced"], c["systems"][model]["all"]["hits"][k])
                self.assertEqual(sum(part["labels"].values()), 46)
        with (ROOT / "cards" / "02-moves.csv").open(encoding="utf-8") as file:
            moves = list(csv.DictReader(file))
        for model in d["systems"]:
            group = [r for r in moves if r["system"] == model]
            self.assertEqual(sum(int(r["n"]) for r in group), c["systems"][model]["subject_moved"]["n"])
            self.assertLessEqual(sum(int(r["worst_delta"]) for r in group), 0)
            self.assertGreaterEqual(sum(int(r["best_delta"]) for r in group), 0)

    def test_case_corrected_quartets(self):
        for model, x in study("c5f").items():
            old = study("c5")[model]["transfer"]["all"]
            a = x["all"]
            for order in ("sov", "osv"):
                self.assertEqual(a[order]["correct"]["base"], old[order])
                self.assertEqual(a[order]["correct"]["average"], old["average"])
            for name in ("exchange", "average"):
                self.assertEqual(a["sov"]["correct"][name], a["osv"]["correct"][name])
            self.assertEqual(4 * a["quartets"]["n"], a["all"]["n"])
            self.assertEqual(a["quartets"]["correct"]["bare"], 0)
            for k, row in a.items():
                for name, comp in row["vs_base"].items():
                    self.assertEqual(
                        comp["gains"] - comp["losses"], row["correct"][name] - row["correct"]["base"]
                    )
                    self.assertEqual(
                        sum(block[k]["correct"][name] for block in x["blocks"].values()), row["correct"][name]
                    )
                    self.assertEqual(comp["clusters"], 60)
                    self.assertEqual(comp["draws"], 5000)

    def test_selective_reference_budgets(self):
        x = study("c4f")
        self.assertEqual(len([r for r in x["audit"]["excluded_verses"].values() if r["placeholder"]]), 5)
        self.assertFalse(set(x["evaluation"]["by_chapter"]).intersection(map(str, range(5, 12))))
        for k in ("calibration", "evaluation", "matched", "raw_audit", "with_duplicates"):
            row = x[k]
            self.assertEqual(row["orders"], 6 * row["comparisons"])
            o, t = (row["fixed"][j] for j in ("one", "two"))
            for s in row["selective"].values():
                self.assertEqual(s["errors"], o["errors"] - s["fixed"] + s["introduced"])
                self.assertAlmostEqual(
                    s["random_rate"], o["rate"] * (1 - s["extra"]) + s["extra"] * t["rate"]
                )
            if "paired" in row:
                q = row["selective"]["25"]
                self.assertAlmostEqual(
                    q["rate"] - q["random_rate"], row["paired"]["unit"]["selective_minus_random"]["delta"]
                )
                self.assertEqual(sum(r["adaptive"] for r in row["by_chapter"].values()), q["errors"])
                self.assertEqual(sum(r["pairs"] for r in row["by_chapter"].values()), row["pairs"])

    def test_role_control_coverage(self):
        for model, x in study("c5g").items():
            old = study("c5c")["systems"][model]["all"]
            all_rows = x["slices"]["all"]
            self.assertEqual(all_rows["correct"]["base"], old["hits"]["observed"])
            for order, r in x["orders"].items():
                self.assertEqual(r["correct"]["base"], old["hits"][order])
            self.assertEqual(len(x["events"]), 46)
            self.assertEqual(sum(r["eligible"] for r in x["events"]), x["slices"]["eligible"]["n"])
            for r in x["events"]:
                if not r["eligible"]:
                    self.assertEqual(r["exchange"], r["base"])
            for method in ("exchange", "stripped"):
                self.assertEqual(sum(r[method] for r in x["events"]), all_rows["correct"][method])
                diff = all_rows["vs_base"][method]
                self.assertEqual(
                    diff["gains"] - diff["losses"], all_rows["correct"][method] - all_rows["correct"]["base"]
                )

    def test_real_reference_quota_precedes_target_ties(self):
        for step in study("c4g").values():
            for sample in step.values():
                self.assertEqual(sample["decisions"], 20 * (sample["verses"] - sample["identical"]))
                self.assertEqual(sample["n"] + sample["target_ties"], sample["decisions"])
                for q in (10, 25, 50):
                    rec = sample["policies"]["rank" + str(q)]
                    self.assertAlmostEqual(rec["all_extra"], q / 100)
                    self.assertAlmostEqual(
                        rec["random_all_rate"], sample["one"] + (sample["two"] - sample["one"]) * q / 100
                    )
                rec = sample["policies"]["rank25"]
                for estimates in rec["reranked"].values():
                    self.assertAlmostEqual(
                        estimates["vs_random"]["delta"], rec["rate"] - rec["random_all_rate"]
                    )
                    self.assertAlmostEqual(estimates["vs_one"]["delta"], rec["rate"] - sample["one"])
                    self.assertEqual(estimates["draws"], 5000)

    def test_expanded_review_partitions(self):
        old = study("c6")
        data = study("c6d")
        t = data["totals"]
        self.assertEqual(t["error"], t["offered_error"] + t["omission"] + t["unresolved_empty"])
        self.assertEqual(old["main"]["errors"], t["offered_error"])
        self.assertEqual(old["unproposed_majority_alignment"], t["omission"])
        self.assertEqual(sum(r["n"] for r in data["by_votes"].values()), data["n"])
        self.assertEqual(data["budgets"]["67"]["c6"]["error"], old["main"]["hits"]["votes"])
        for b, methods in data["budgets"].items():
            for record in methods.values():
                self.assertLessEqual(record["error"], int(b) + 1e-8)
                self.assertAlmostEqual(
                    record["error"], record["offered_error"] + record["omission"] + record["unresolved_empty"]
                )
                self.assertLessEqual(record["partial"], record["error"] + 1e-8)

    def test_file_heldout_review(self):
        for name, x in study("c6e").items():
            files = [file for f in x["folds"] for file in f["works"]]
            self.assertEqual(len(files), len(set(files)))
            self.assertEqual(sum(f["budget"] for f in x["folds"]), 67)
            self.assertEqual(sum(f["words"] for f in x["folds"]), x["n"])
            self.assertEqual(len(x["replicates"]), 20)
            for k, rec in x["budgets"]["67"].items():
                self.assertAlmostEqual(sum(f["hits"][k] for f in x["folds"]), rec["error"])
                self.assertAlmostEqual(
                    sum(t[k] for t in x["replicates"]) / 20, x["repeat_summary"][k]["mean"]
                )
                self.assertAlmostEqual(
                    rec["offered_error"] + rec["omission"] + rec["unresolved_empty"], rec["error"]
                )
            if name == "all":
                self.assertAlmostEqual(
                    x["pooled"]["support_alt"]["error"], study("c6d")["budgets"]["67"]["support_alt"]["error"]
                )
            else:
                self.assertAlmostEqual(x["pooled"]["votes"]["error"], study("c6")["main"]["hits"]["votes"])

    def test_shared_reference_accounting(self):
        reuse = study("c4h")
        for key in ("shared", "early", "current"):
            r = reuse[key]
            self.assertEqual(r["n"], sum(x["n"] for x in r["by_version"].values()))
            self.assertAlmostEqual(r["n"] * (r["one"] - r["shared"]), r["fixed"] - r["loss"])
            self.assertAlmostEqual(
                r["random"], r["one"] + (r["two"] - r["one"]) * reuse["verses"] / reuse["n"]
            )
            old = [x["clean"] for k, x in study("c4g").items() if key == "shared" or int(k) >= 384]
            self.assertEqual(sum(x["n"] for x in old), r["n"])
            for approach in ("one", "two"):
                self.assertAlmostEqual(sum(x["n"] * x[approach] for x in old) / r["n"], r[approach])

    def test_context_cost_budgets(self):
        for mode, by_budget in study("c6f").items():
            for b, by_price in by_budget.items():
                for cost, row in by_price.items():
                    best = row["methods"]["groups"]
                    for method, v in row["methods"].items():
                        self.assertEqual(v["words"] + v["sentences"] * int(cost), v["cost"])
                        self.assertLessEqual(v["cost"], int(b))
                        self.assertGreaterEqual(best["predicted"] + 1e-8, v["predicted"])
                        self.assertEqual(v["error"], sum(r[method] for r in row["folds"]))
                if mode == "folds":
                    self.assertEqual(
                        by_price["0"]["methods"]["groups"]["error"],
                        study("c6e")["all"]["budgets"][b]["full"]["error"],
                    )

    def test_masked_name_assignments(self):
        x = study("c5h")
        self.assertEqual(sum(x["decisions"].values()), x["unique_prompts"])
        self.assertEqual(x["n"], 540)
        for k, r in x["systems"].items():
            old = study("c5e")["systems"][k]["all"]["conditions"]["observed"]
            self.assertEqual(r["all"]["baseline"]["strict"], old["strict"])
            for name in ("marked", "bare"):
                a = r["tested"][name]
                self.assertEqual(a["n"], 90)
                self.assertEqual(sum(a["strict"].values()), 90)
                self.assertEqual(sum(a["preserved_assignments"]), 45)
                correct = a["strict"]["preserved"]
                self.assertEqual(sum(i * n for i, n in enumerate(a["preserved_assignments"])), correct)
                self.assertEqual(sum(e[name].count("preserved") for e in r["events"]), correct)
                self.assertEqual(sum(v[name]["strict"]["preserved"] for v in r["by_verb"].values()), correct)

    def test_complete_retraining_uncertainty(self):
        full = study("c6g")
        refit = full["refit"]
        before = study("c6e")["all"]["budgets"]["67"]
        self.assertAlmostEqual(refit["full"], before["full"]["error"])
        self.assertAlmostEqual(refit["rule"], before["support_alt"]["error"])
        self.assertEqual(refit["wins"] + refit["ties"] + refit["losses"], 5000)
        self.assertLess(refit["ci95"][0], 0)
        self.assertGreater(refit["ci95"][1], 0)
        self.assertEqual(len(full["leave_one_out"]), 26)
        self.assertEqual(sum(refit["n"] - v["n"] for v in full["leave_one_out"].values()), refit["n"])
        self.assertAlmostEqual(full["remove_feature"]["conf"]["full"], before["structure"]["error"])

    def test_reference_weight_controls(self):
        data = study("c4i")
        for a, b in (("main", "evaluation"), ("matched", "matched")):
            z = data[a]
            old = study("c4f")[b]
            self.assertEqual(z["n"], old["comparisons"])
            for approach, summary in z["methods"].items():
                for label in ("same", "one", "two"):
                    r = summary[label]
                    self.assertAlmostEqual(r["rate"], (r["losses"] + 0.5 * r["ties"]) / r["n"])
                    if approach == "chrf":
                        self.assertAlmostEqual(r["rate"], old["fixed"][label]["rate"])
        x = data["negatives"]
        for k, r in x["all"]["methods"].items():
            self.assertEqual(
                r["prefer_deletion"],
                sum(x[j]["methods"][k]["prefer_deletion"] for j in ("same", "different")),
            )

    def test_conflict_controls(self):
        c = study("c6h")
        groups = c["offered_groups"]
        self.assertEqual(sum(r["n"] for r in groups.values()), 559)
        self.assertEqual(sum(r["errors"] for r in groups.values()), 53)
        self.assertEqual(sum(r["unanimous_errors"] for r in groups.values()), 11)
        for k, r in c["all"]["budgets"].items():
            self.assertEqual(r["support_alt"], study("c6d")["budgets"][k]["support_alt"])
        for name in ("all", "offered"):
            self.assertEqual(
                c[name]["quota"]["support_alt"], study("c6e")[name]["budgets"]["67"]["support_alt"]
            )

    def test_canonical_name_assignments(self):
        x = study("c5i")
        self.assertEqual(x["unique_prompts"], sum(x["decisions"].values()))
        self.assertEqual(x["n"], 45 * 4 * 3 * 3)
        for k, r in x["systems"].items():
            old = study("c5h")["systems"][k]["tested"]["marked"]
            self.assertEqual(r["by_pair"]["original"]["all"]["observed"]["strict"], old["strict"])
            for scope in ("all", "object_first", "subject_first", "regular"):
                a = r[scope]
                for mode in ("canonical", "observed", "reverse"):
                    s = a[mode]
                    self.assertEqual(sum(s["histogram"]), a["events"])
                    self.assertEqual(
                        sum(i * n for i, n in enumerate(s["histogram"])), s["strict"]["preserved"]
                    )
                    self.assertEqual(sum(s["strict"].values()), 4 * a["events"])
            for mode in ("observed", "canonical", "reverse"):
                self.assertEqual(
                    r["all"][mode]["strict"]["preserved"],
                    sum(e[mode].count("preserved") for e in r["events"]),
                )

    def test_restored_names_vs_names_only(self):
        for model, x in study("c5j")["systems"].items():
            old = study("c5e")["systems"][model]["all"]["conditions"]["observed"]["strict"]
            for mode, data in x.items():
                a = data["all"]
                self.assertEqual(a["baseline_strict"], old)
                self.assertEqual(len(data["events"]), 46)
                self.assertEqual(sum(r["active"] for r in data["events"]), a["active"])
                self.assertEqual(a["strict"]["preserved"] - old["preserved"], a["gains"] - a["losses"])
                self.assertEqual(sum(a["strict"].values()), 46)
                if mode == "other_events":
                    self.assertEqual(a["dictionary"], 0)
                    self.assertEqual(a["chrf2"]["baseline"], a["chrf2"]["prediction"])

    def test_symmetric_negation_denominators(self):
        z = study("c4j")
        for r in z["directions"].values():
            self.assertEqual(r["n"], 6 * r["candidates"])
            self.assertEqual(r["n"], sum(r["signals"]))
        for r in z["methods"].values():
            self.assertAlmostEqual(r["balanced"], (r["delete"] + r["insert"]) / 2)
        self.assertEqual(z["methods"]["always_negative"]["balanced"], 0.5)
        for group in z["paired"].values():
            self.assertEqual(group["valid"], 5000)

    def test_four_sentence_effect(self):
        result = study("c6i")
        for key in ("annotation", "regex"):
            r = result[key]
            self.assertEqual(len(r["leave_one_out"]), 4)
            self.assertEqual(sum(len(x["positions"]) for x in r["components"]), r["all"]["collisions"])
            self.assertEqual(sum(x["disagreements"] for x in r["components"]), r["all"]["collision_errors"])
            self.assertEqual(r["leave_all_out"]["collisions"], 0)
            self.assertEqual(r["leave_all_out"]["ordinary"], r["leave_all_out"]["priority"])
            self.assertEqual(r["regression_without"]["n"], 913)
            self.assertLessEqual(r["regression_without"]["delta"], 0)
        r = result["annotation"]
        self.assertEqual(r["all"]["ordinary"], study("c6d")["budgets"]["67"]["support_alt"])
        self.assertEqual(r["regression"]["full"], study("c6e")["all"]["budgets"]["67"]["full"]["error"])
        self.assertEqual(result["changed"], {"conflict": 4, "error": 1, "votes": 1})

    def test_equal_reference_cost(self):
        for name, result in study("c4k").items():
            policies = result["policies"]
            n = result["decisions"]
            self.assertEqual(result["target_ties"] + result["n"], n)
            for rec in policies.values():
                self.assertAlmostEqual(rec["spent"], n / 4)
                self.assertLessEqual(rec["third"], rec["second"])
                delta = rec["introduced2"] + rec["introduced3"] - rec["fixed2"] - rec["fixed3"]
                self.assertAlmostEqual(result["fixed"]["one"] * result["n"] + delta, rec["errors"])
            pair = result["paired"]["unit"]["staged_minus"]["flat"]
            self.assertAlmostEqual(pair["delta"], policies["staged"]["rate"] - policies["flat"]["rate"])
            if name != "e1_e2":
                self.assertLess(pair["ci95"][1], 0)
                self.assertAlmostEqual(
                    study("c4i")["main"]["methods"][name]["one"]["rate"], result["fixed"]["one"]
                )
            else:
                self.assertEqual(policies["staged"]["target_tie_cost"], 432)
                self.assertGreater(pair["delta"], 0)

    def test_tied_reference_filter(self):
        d = study("c4l")
        before = study("c4k")["e1_e2"]["policies"]["staged"]
        self.assertEqual(d["steps"]["384"]["before"], before["rate"])
        self.assertEqual(d["steps"]["384"]["no_control_before"], before["target_tie_cost"])
        for r in [*d["steps"].values(), *d["verses"].values()]:
            self.assertAlmostEqual(r["extra"], r["decisions"] / 4)
            self.assertAlmostEqual(r["promoted"]["requests"], r["deferred"]["requests"])
            effect = sum(
                s * (r[k]["introduced"] - r[k]["fixed"]) for k, s in (("promoted", 1), ("deferred", -1))
            )
            self.assertAlmostEqual(effect, r["n"] * (r["after"] - r["before"]))

    def test_pure_romanization_does_not_restore_roles(self):
        for system, methods in study("c5k")["systems"].items():
            supplied = study("c5j")["systems"][system]["cross_pair"]["all"]
            for name, r in methods.items():
                a = r["all"]
                self.assertEqual(a["terms_correct"]["2"], 0)
                self.assertEqual(sum(a["terms_correct"].values()), a["active"])
                self.assertEqual(a["supplied_preserved"], supplied["strict"]["preserved"])
                self.assertEqual(a["baseline_strict"], supplied["baseline_strict"])
                if name == "all":
                    self.assertEqual(a["active"], supplied["active"])
                else:
                    self.assertEqual(a["losses"] + a["gains"], 0)

    def test_reserved_queue(self):
        d = study("c6j")
        for b, s in d["all"].items():
            self.assertEqual(s["ordinary"], study("c6d")["budgets"][b]["support_alt"])
            self.assertEqual(s["curve"][str(s["empty"])], s["protected"])
            self.assertEqual(len(s["curve"]), int(b) + 1)
            for i, v in s["curve"].items():
                self.assertAlmostEqual(v["proposed"], int(b) - int(i))
                self.assertAlmostEqual(v["error"], v["offered_error"] + v["omission"] + v["unresolved_empty"])
            self.assertEqual(d["without"][b]["protected"], d["without"][b]["split"])
        self.assertEqual(d["all"]["67"]["priority"], study("c6i")["annotation"]["all"]["priority"])
        self.assertEqual(d["observed"]["error"], 36)
        self.assertEqual(d["observed"]["omission"], 11)

    def test_isolated_term_accounting(self):
        d = study("c5l")
        self.assertEqual(sum(r["complete"] for r in d["generation"].values()), 402)
        for s, methods in d["systems"].items():
            for r in methods.values():
                c, a = r["coverage"], r["all"]
                self.assertEqual(c["positions"], 2 * a["n"])
                self.assertEqual(sum(x["term_hits"] for x in r["events"]), c["exact"])
                self.assertEqual(sum(x["term_hits"] == 2 for x in r["events"]), c["both"])
                self.assertEqual(a["terms_correct"]["2"], 0)
                self.assertEqual(
                    a["baseline_strict"], study("c5k")["systems"][s]["attested"]["all"]["baseline_strict"]
                )
            self.assertEqual(methods["stripped"]["all"]["strict"]["preserved"], 1)

    def test_matched_review_folds(self):
        d = study("c6k")
        self.assertEqual(d["refits"]["verified"], 5000)
        self.assertEqual(
            d["refits"]["differences"]["full_minus_ordinary"]["error"]["ci95"], study("c6g")["refit"]["ci95"]
        )
        for b, r in d["all"].items():
            self.assertEqual(sum(r["limits"]), int(b))
            self.assertEqual(sum(r["reserved"]), study("c6j")["all"][b]["empty"])
            for k, old in [("ordinary", "support_alt"), ("full", "full")]:
                for field, value in r["methods"][k].items():
                    self.assertAlmostEqual(value, study("c6e")["all"]["budgets"][b][old][field])
        for r, v in zip(d["repeats"], study("c6e")["all"]["replicates"], strict=True):
            self.assertAlmostEqual(r["methods"]["full"]["error"], v["full"])

    def test_dictionary_and_template_bottlenecks(self):
        m, n = study("c5m"), study("c5n")
        self.assertEqual(m["training"]["rows"], 390579)
        self.assertEqual(m["coverage"]["dice"]["both"], 9)
        for key, d in m["systems"].items():
            for k, rec in d.items():
                self.assertEqual(rec["all"]["terms_correct"]["2"], 0)
                self.assertEqual(sum(r["term_hits"] for r in rec["events"]), m["coverage"][k]["exact"])
            relaxed = n["systems"][key]
            self.assertEqual(relaxed["plurality"]["exact_both"], 9)
            for k, rec in relaxed.items():
                a = rec["all"]
                self.assertEqual(
                    a["strict"]["preserved"] - a["baseline_strict"]["preserved"], a["gains"] - a["losses"]
                )
                self.assertEqual(a["baseline_strict"], d["dice"]["all"]["baseline_strict"])
                self.assertLessEqual(rec["successful_exact"], a["terms_correct"]["2"])
            self.assertLessEqual(relaxed["supported"]["all"]["active"], relaxed["plurality"]["all"]["active"])
        e = n["systems"]["e1"]
        self.assertEqual(e["plurality"]["all"]["strict"]["preserved"], 3)
        self.assertEqual(e["supported"]["all"]["losses"], 0)
        self.assertEqual(e["supplied"]["vs_previous"]["gains"], 5)

    def test_isolate_allocation_from_ranking(self):
        d = study("c6l")
        self.assertEqual(d["models"], 25000)
        for k, r in d["budgets"].items():
            m = r["methods"]
            for method in ("protected", "full"):
                for name, val in study("c6k")["all"][k]["methods"][method].items():
                    self.assertAlmostEqual(m[method][name], val)
            self.assertEqual(m["as_model"]["empty"], m["full"]["empty"])
            for pair in r["differences"].values():
                for stats in pair.values():
                    self.assertEqual(stats["wins"] + stats["ties"] + stats["losses"], d["draws"])
        large = d["budgets"]["139"]["methods"]
        self.assertEqual(large["full"]["empty"], 84)
        self.assertAlmostEqual(large["full"]["omission"] - large["as_model"]["omission"], 1 / 3)

    def test_artifacts_match_notes_and_hashes(self):
        manifest = study("manifest")
        with redirect_stdout(io.StringIO()):
            verify(ROOT, manifest)
        self.assertEqual(len({x["run_id"] for x in manifest.values()}), len(manifest))
        for name, info in manifest.items():
            text = (ROOT / "cpu" / (name + ".md")).read_text(encoding="utf-8")
            self.assertIn(info["run_id"], text)
            self.assertIn(name + ".json", text)

    def test_c3_series_and_cost(self):
        a, b, c = study("c3")["384"], study("c3b"), study("c3c")
        self.assertEqual(a["total"], b["n"])
        self.assertEqual(b["n"], c["n"])
        self.assertAlmostEqual(a["both"]["chrf"], b["systems"]["repeat_2"]["chrf"])
        for n in (2, 4, 8):
            self.assertAlmostEqual(c["static"][str(n)], b["systems"][f"repeat_{n}"]["chrf"])
        for name, policy in c["policies"].items():
            counts = policy["distribution"]
            self.assertEqual(sum(counts.values()), c["n"])
            self.assertEqual(sum(int(k) * v for k, v in counts.items()), policy["calls"])
            self.assertAlmostEqual(policy["chrf"] - a["e1"]["chrf"], policy["vs_e1"]["delta"])
            if name.endswith("_p0"):
                self.assertEqual(policy["changed_selections"], 0)
                self.assertAlmostEqual(policy["chrf"], c["static"][str(policy["max_calls"])])

    def test_order_and_calibration_controls(self):
        fixed, d = study("c3c")["policies"], study("c3e")
        self.assertEqual(d["permutations"], 40320)
        delta = d["p20_minus_p0"]
        self.assertEqual(sum(delta[k] for k in ("negative", "positive", "tied")), 40320)
        for t, item in d["thresholds"].items():
            earlier = fixed["n8_p" + t]
            self.assertAlmostEqual(item["original"]["chrf"], earlier["chrf"])
            self.assertEqual(item["original"]["calls"], earlier["calls"])
        folds = list(d["folds"].values())
        self.assertEqual(sum(f["held_out_n"] for f in folds), d["n"])
        for f in folds:
            self.assertEqual(f["fit_n"] + f["held_out_n"] + f["excluded_extra"], d["n"])
            base = f["fixed"]["calibration"]
            self.assertLessEqual(f["budgeted"]["calibration"]["calls"], base["calls"])
            self.assertEqual(f["tune_threshold"]["calibration"]["order"], base["order"])
            self.assertEqual(f["tune_order"]["calibration"]["threshold"], base["threshold"])
            self.assertGreaterEqual(f["joint"]["calibration"]["chrf"], base["chrf"])
        for name, result in d["held_out"].items():
            self.assertEqual(result["calls"], sum(f[name]["calls"] for f in folds))
            self.assertAlmostEqual(result["chrf"] - fixed["n8_p20"]["chrf"], result["vs_fixed"]["delta"])

    def test_alignment_and_top_choice_counts(self):
        data = study("c2")
        n = study("c3b")["n"]
        for result in data["matches"].values():
            basic = result["global"]
            self.assertEqual(basic["n"], n)
            self.assertEqual(result["single_gold"]["n"] + data["multi_gold"], n)
            self.assertEqual(sum(r["top1"] for r in result["books"].values()), basic["top1"])
            self.assertLessEqual(basic["top1"], result["local"]["top1"])
            self.assertAlmostEqual(basic["top1"] / n, basic["recall1"])
        for key, observed in data["paired_recall"].items():
            a, b = key.split("_minus_")
            delta = data["matches"][a]["global"]["top1"] - data["matches"][b]["global"]["top1"]
            self.assertEqual(observed["gained"] - observed["lost"], delta)
            self.assertAlmostEqual(observed["delta"], delta / n)
        for entry in data["tokens"].values():
            self.assertEqual(sum(r["tokens"] for r in entry["books"].values()), entry["all"]["tokens"])

    def test_reference_denominators(self):
        a, b = study("c4"), study("c4b")
        self.assertEqual(a["chrf"]["all"], b["original"])
        self.assertEqual(len(b["pairs"]), a["pairs"])
        verses = {(row["chapter"], row[side]) for row in b["pairs"] for side in ("a", "b")}
        self.assertEqual(len(verses), a["paired_verses"])
        flips = b["second_reference_switches"]
        initial = b["original"]["one"]
        final = b["original"]["two"]
        self.assertEqual(flips["resolved"] - flips["introduced"], 2 * (initial["errors"] - final["errors"]))

    def test_quality_signals_match_independent_runs(self):
        data = study("c4c")
        systems = data["systems"]
        refs = study("c6b")["people"]["folded"]
        for system in ("e1", "e2"):
            self.assertEqual(systems[system]["names"]["count"], refs[system + "_hits"])
            self.assertEqual(systems[system]["names"]["n"], refs["denominator"])
        self.assertAlmostEqual(systems["early_20"]["chrf"], study("c3c")["policies"]["n8_p20"]["chrf"])
        self.assertAlmostEqual(systems["repeat_8"]["chrf"], study("c3b")["systems"]["repeat_8"]["chrf"])
        for item in systems.values():
            self.assertEqual(item["negative_when_present"]["n"] + item["negative_when_absent"]["n"], 5587)
        for table in ("role_test", "role_test_plain"):
            for entry in data[table].values():
                for condition in ("active", "passive"):
                    n = entry[condition]
                    self.assertEqual(n["correct"] + n["reversed"] + n["ties"], 720)

    def test_role_directions_and_generation(self):
        study5 = study("c5")
        for system in ("b0", "e1", "e2"):
            result = study5[system]
            table = result["transfer"]
            overall = table["all"]
            self.assertEqual(overall["n"], 720)
            self.assertEqual(overall["bare"] + overall["bare_osv"], overall["n"])
            for by in ("by_verb", "vocabulary"):
                for key, count in overall.items():
                    self.assertEqual(sum(row[key] for row in table[by].values()), count)
            free = result["free"]
            self.assertEqual(sum(row["n"] for row in free.values()), 238)
            natural = result["forced"]["natural"]
            self.assertEqual(natural["original"]["correct"], free["original"]["contrast_correct"])
            for row in free.values():
                self.assertEqual(
                    sum(row.get(k, 0) for k in ("in_order", "reversed", "repeated", "missing")), row["n"]
                )
            if system != "b0":
                delta = study5["paired_osv"][system + "_minus_b0"]["delta"]
                self.assertAlmostEqual(delta, (overall["osv"] - study5["b0"]["transfer"]["all"]["osv"]) / 720)

    def test_voice_diagnostic_reuses_c5(self):
        manifest = study("manifest")
        self.assertEqual(manifest["c5b"]["params"]["parent_run"], manifest["c5"]["run_id"])
        parent, data = study("c5"), study("c5b")
        for variant in data.values():
            for model in ("b0", "e1", "e2"):
                for order, x in variant[model].items():
                    base = parent[model]["free"][order]
                    self.assertEqual(x["n"], base["n"])
                    self.assertEqual(x["surface_reversed"], base.get("reversed", 0))
                    self.assertEqual(
                        sum(v for k, v in x.items() if k.startswith("flagged_")), x["surface_reversed"]
                    )
                    total = sum(v for k, v in x.items() if k.startswith(("active_", "passive_")))
                    self.assertEqual(total + x["unknown"], x["n"])
            metrics = variant["preferences"]
            self.assertEqual(metrics["passive_vs_passive"]["n"], metrics["passive_vs_active"]["n"])
            for item in metrics.values():
                for metric in ("chrf", "chrfpp", "bleu"):
                    self.assertEqual(sum(item[metric].values()), item["n"])

    def test_expert_queue_denominators(self):
        d = study("c6")
        self.assertEqual(sum(v["n"] for v in d["by_vote"].values()), d["main"]["total"])
        self.assertEqual(sum(v["errors"] for v in d["by_vote"].values()), d["main"]["errors"])
        self.assertEqual(sum(d["by_vote"][str(i)]["errors"] for i in range(3)), d["main"]["hits"]["votes"])
        self.assertEqual(sum(d["by_vote"][str(i)]["n"] for i in range(3)), d["main"]["budget"])

    def test_work_split_replication(self):
        for target in ("period", "genre", "translator"):
            a, b = study("c7")[target], study("c7b")[target]
            self.assertEqual(a["grouped"][b["side"]], b["grouped"][b["side"]])
            for model in b["grouped"].values():
                self.assertEqual(sum(map(sum, model["confusion"])), a["n"])

    def test_overlap_exclusion(self):
        d = study("c8")
        for key in ("0.6", "0.8"):
            x = d["exposure"][key]
            self.assertLessEqual(x["either_512"], d["thresholds"][key]["targets"])
            self.assertEqual(
                x["without_all_potential"]["n"] + d["thresholds"][key]["targets"], study("c3b")["n"]
            )
            self.assertAlmostEqual(
                x["without_all_potential"]["delta"], x["without_all_potential_work"]["delta"]
            )
