"""Regenerate the public ZIP-card tables from committed aggregates, without raw texts."""

from collections import Counter
import csv
from io import StringIO

from ..config import PROJECT, file_sha256, read_json, read_jsonl

ROOT = PROJECT / "history"
CARDS = ROOT / "cards"


def table(rows):
    if not rows:
        raise ValueError("An output table cannot be empty")
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def review_tables():
    d = read_json(ROOT / "cpu" / "c6c.json")
    rows = []
    for threshold, stats in sorted(d["thresholds"].items(), key=lambda item: int(item[0])):
        for definition in ("strict", "overlap"):
            q = stats[definition]
            v = int(q["hits"]["votes"])
            rows.append(
                dict(
                    rule=definition,
                    support_below=threshold,
                    budget=q["budget"],
                    available=q["total"],
                    discrepancies=q["errors"],
                    found=v,
                    missed=q["errors"] - v,
                    precision=round(v / q["budget"], 6),
                    recall=round(q["recall"]["votes"], 6),
                    expected_by_conf=round(q["hits"]["conf"], 6),
                    expected_random=round(q["hits"]["random"], 6),
                )
            )
    cases = [
        {**c, "en_positions": " ".join(map(str, c["en_positions"]))} for c in d["unanimous_discrepancies"]
    ]
    return {"03-budgets.csv": table(rows), "03-unanimous.csv": table(cases)}


def verse_tables():
    d = read_json(ROOT / "cpu" / "c4e.json")
    pairs = []
    for p in d["pairs"]:
        row = {k: v for k, v in p.items() if k not in ("all", "joint")}
        for sample in ("all", "joint"):
            for key in ("same", "one", "two"):
                for stat in ("errors", "n"):
                    row[f"{sample}_{key}_{stat}"] = p[sample][key][stat] if p[sample] else 0
        pairs.append(row)
    spans = [{"adjusted": "", "adjusted_dice": "", **r} for r in d["audit"]["boundaries"]]
    return {"01-pairs.csv": table(pairs), "01-verse-boundaries.csv": table(spans)}


def role_tables():
    from .roles import templates

    events = [*templates(), *templates(cross=True)]
    examples = [
        dict(
            event=e["id"],
            pair=e["pair"],
            set=e["kind"],
            order=order.upper(),
            sanskrit=e[order],
            correct=e["right"],
            swapped=e["wrong"],
        )
        for e in events
        for order in ("sov", "osv")
    ]
    outputs = read_json(ROOT / "cpu" / "c5d.json")
    rows = [
        dict(
            system=s,
            order=order,
            n=part["n"],
            **part["counts"],
            strict_preserved=part["strict"]["preserved"],
            forced=part["totals"]["forced"],
            both_terms=part["totals"]["both"],
            capped=part["totals"]["capped"],
            mean_sentence_chrf2=round(part["totals"]["sentence_chrf"], 6),
        )
        for s, parts in outputs["systems"].items()
        for order, part in parts.items()
    ]
    short = read_json(ROOT / "cpu" / "c5e.json")

    def fields(part):
        return dict(
            n=part["n"],
            **part["labels"],
            strict_preserved=part["strict"]["preserved"],
            strict_reversed=part["strict"]["reversed"],
            forced=part["forced"],
            both_terms=part["both"],
            capped=part["capped"],
            mean_sentence_chrf2=round(part["mean_sentence_chrf"], 6),
        )

    by_event = [
        {k: part[k] for k in ("index", "work", "observed", "check")} | fields(part)
        for part in short["by_event"]
    ]
    by_order = []
    for s, parts in short["systems"].items():
        views = {**parts["fixed"], **parts["all"]["conditions"]}
        by_order.extend(dict(system=s, order=k, **fields(part)) for k, part in views.items())
    return {
        "02-minimal-pairs.csv": table(examples),
        "02-free.csv": table(rows),
        "02-frames.csv": table(by_event),
        "02-orders.csv": table(by_order),
    }


def study(code):
    return read_json(ROOT / "cpu" / (code + ".json"))


def flat(rows):
    """Export plain numeric cells. Rates are fractions and deltas use the same units."""
    return table(
        [
            {
                k: round(v, 8) if isinstance(v, float) else int(v) if isinstance(v, bool) else v
                for k, v in row.items()
            }
            for row in rows
        ]
    )


def reference_checks():
    costs, stages, transfer, reuse, lexical, negation = [], [], [], [], [], []
    f = study("c4f")
    for group in ("calibration", "evaluation", "with_duplicates", "raw_audit", "matched"):
        s = f[group]
        for q, a in s["selective"].items():
            costs.append(
                dict(
                    sample=group,
                    pairs=s["pairs"],
                    quantile=int(q),
                    cutoff=f["thresholds"][q],
                    one=s["fixed"]["one"]["rate"],
                    two=s["fixed"]["two"]["rate"],
                    three=s["fixed"]["three"]["rate"],
                    **a,
                )
            )
    for group, d in study("c4k").items():
        for rule, r in d["policies"].items():
            stages.append(
                dict(
                    panel=group,
                    rule=rule,
                    decisions=d["decisions"],
                    scored=d["n"],
                    target_ties=d["target_ties"],
                    **d["fixed"],
                    **r,
                )
            )
    for code, steps in (("c4g", study("c4g")), ("c4l", study("c4l")["steps"])):
        for step, d in steps.items():
            if code == "c4g":
                main = d["clean"]
                q = main["policies"]["rank25"]
                first = q["random_all_rate"]
                after = q["rate"]
                low, high = q["reranked"]["i"]["vs_random"]["ci95"]
            else:
                main = d
                first = main["before"]
                after = main["after"]
                low, high = main["paired"]["unit"]["vs_staged"]["ci95"]
            transfer.append(
                dict(
                    study=code,
                    step=step,
                    held_versions=3 if code == "c4g" else 2,
                    decisions=main["decisions"],
                    scored=main["n"],
                    target_ties=main["decisions"] - main["n"],
                    from_rule="random25" if code == "c4g" else "staged",
                    to_rule="rank25" if code == "c4g" else "defer_zero",
                    before=first,
                    after=after,
                    delta=after - first,
                    low95=low,
                    high95=high,
                )
            )
    h = study("c4h")
    for k in ("shared", "early", "current"):
        v = h[k]
        lo, hi = h["intervals"]["i"][k]["vs_random"]
        reuse.append(
            dict(
                selection=k,
                **{j: x for j, x in v.items() if j != "by_version"},
                delta=v["shared"] - v["random"],
                low95=lo,
                high95=hi,
            )
        )
    i = study("c4i")
    for k, m in i["main"]["methods"].items():
        lexical.append(
            dict(
                metric=k,
                one=m["one"]["rate"],
                two=m["two"]["rate"],
                same=m["same"]["rate"],
                deletion=i["negatives"]["all"]["methods"][k]["rate"],
                without_not=i["negatives"]["different"]["methods"][k]["rate"],
            )
        )
    j = study("c4j")
    for k, m in j["methods"].items():
        negation.append(
            dict(
                rule=k, delete_n=j["directions"]["delete"]["n"], insert_n=j["directions"]["insert"]["n"], **m
            )
        )
    return {
        "01-reference-budget.csv": flat(costs),
        "01-stages.csv": flat(stages),
        "01-transfer.csv": flat(transfer),
        "01-reuse.csv": flat(reuse),
        "01-metrics.csv": flat(lexical),
        "01-negation.csv": flat(negation),
    }


def role_checks():
    cases, surrogates, restored, events, terms = [], [], [], [], []
    for s, record in study("c5f").items():
        for subset, group in {"all": record["all"], **record["blocks"]}.items():
            for order, method in group.items():
                for variant, n in method["correct"].items():
                    cases.append(
                        dict(
                            study="c5f",
                            system=s,
                            sample=subset,
                            order=order,
                            method=variant,
                            n=method["n"],
                            applicable=method["n"],
                            correct=n,
                        )
                    )
    for s, record in study("c5g").items():
        for subset, group in record["slices"].items():
            for variant, n in group["correct"].items():
                cases.append(
                    dict(
                        study="c5g",
                        system=s,
                        sample=subset,
                        order="observed",
                        method=variant,
                        n=group["n"],
                        applicable=group["eligible"].get(variant, group["n"]),
                        correct=n,
                    )
                )
    for code, keys in (
        ("c5h", ("baseline", "marked", "bare")),
        ("c5i", ("observed", "canonical", "reverse")),
    ):
        for s, groups in study(code)["systems"].items():
            for group, v in groups.items():
                if not isinstance(v, dict) or not all(k in v for k in keys):
                    continue
                for mode in keys:
                    r = v[mode]
                    surrogates.append(
                        dict(
                            study=code,
                            system=s,
                            sample=group,
                            mode=mode,
                            n=r["n"],
                            **r["strict"],
                            capped=r["capped"],
                            assignments=4 if code == "c5i" else (1 if mode == "baseline" else 2),
                        )
                    )
    for code in ("c5j", "c5k", "c5l", "c5m", "c5n"):
        source = study(code)
        if code == "c5m":
            terms.extend(dict(study=code, system="all", policy=k, **c) for k, c in source["coverage"].items())
        for s, policies in source["systems"].items():
            for k, methods in policies.items():
                a = methods["all"]
                low, high = a["vs_base"]["ci95"]
                restored.append(
                    dict(
                        study=code,
                        system=s,
                        policy=k,
                        uses_supplied_terms=int(code == "c5j" and k != "other_events" or k == "supplied"),
                        n=a["n"],
                        changed=a["active"],
                        base_preserved=a["baseline_strict"]["preserved"],
                        **a["strict"],
                        gained=a["gains"],
                        lost=a["losses"],
                        delta=a["vs_base"]["delta"],
                        low95=low,
                        high95=high,
                        early_object_n=methods["object_first"]["n"],
                        early_object_preserved=methods["object_first"]["strict"]["preserved"],
                        chrf2=a["chrf2"]["prediction"],
                        chrf2_base=a["chrf2"]["baseline"],
                        chrf2_names=a["chrf2"]["names"],
                    )
                )
                if code == "c5l":
                    terms.append(dict(study=code, system=s, policy=k, **methods["coverage"]))
                if code == "c5n":
                    events.extend(dict(system=s, policy=k, **r) for r in methods["events"])
    return {
        "02-cases.csv": flat(cases),
        "02-surrogates.csv": flat(surrogates),
        "02-restoration.csv": flat(restored),
        "02-terms.csv": flat(terms),
        "02-restored-events.csv": flat(events),
    }


def expert_checks():
    rankings, overlaps, curve, compared, paired, context = [], [], [], [], [], []
    for code, section in (("c6d", study("c6d")), ("c6h", study("c6h")["all"])):
        for budget, methods in section["budgets"].items():
            for k, a in methods.items():
                if code == "c6h" and k in {
                    "random",
                    "conf",
                    "c6",
                    "votes",
                    "fraction",
                    "support_alt",
                    "alt_first",
                }:
                    continue
                rankings.append(dict(study=code, budget=budget, method=k, **a))
    i = study("c6i")
    for split in ("annotation", "regex"):
        for r in i[split]["components"]:
            overlaps.append(dict(tokenization=split, **r, positions_text=" ".join(map(str, r["positions"]))))
            del overlaps[-1]["positions"]
    for budget, v in study("c6j")["all"].items():
        for q, a in v["curve"].items():
            curve.append(dict(budget=budget, reserved_empty=q, proportional=int(int(q) == v["empty"]), **a))
    for budget, v in study("c6l")["budgets"].items():
        for name, stats in v["methods"].items():
            compared.append(dict(budget=budget, method=name, **stats))
        for contrast, stats in v["differences"].items():
            for key, info in stats.items():
                a, b = contrast.split("_minus_")
                diff = v["methods"][a][key] - v["methods"][b][key]
                lo, hi = info["ci95"]
                paired.append(
                    dict(
                        budget=budget,
                        comparison=contrast,
                        outcome=key,
                        delta=diff,
                        low95=lo,
                        high95=hi,
                        bootstrap_mean=info["mean"],
                        wins=info["wins"],
                        ties=info["ties"],
                        losses=info["losses"],
                    )
                )
    for region, r in study("c6f").items():
        for budget, costs in r.items():
            for overhead, c in costs.items():
                for method, v in c["methods"].items():
                    context.append(dict(quotas=region, budget=budget, overhead=overhead, method=method, **v))
    return {
        "03-rankings.csv": flat(rankings),
        "03-overlaps.csv": flat(overlaps),
        "03-reserve.csv": flat(curve),
        "03-matched.csv": flat(compared),
        "03-intervals.csv": flat(paired),
        "03-context.csv": flat(context),
    }


def tables():
    from .ten_tables import tables as new_tables

    return {
        **verse_tables(),
        **role_tables(),
        **review_tables(),
        **reference_checks(),
        **role_checks(),
        **expert_checks(),
        **new_tables(study, flat),
    }


def moved_rows(records):
    """Post-run bounds for changed prompts. Identical unresolved answers must cancel."""
    rows = []
    for system in ("b0", "e1", "e2"):
        selected = [r for r in records if r["system"] == system]

        def index(policy):
            slots = [r for r in selected if r["order"] == r[policy]]
            result = {r["id"]: r for r in slots}
            if len(result) != len(slots) or not slots:
                raise ValueError("Check policy coverage")
            return result

        observed, front = index("observed"), index("front")
        if observed.keys() != front.keys():
            raise ValueError("Mismatched policy groups")
        counts = Counter()
        for i, x in observed.items():
            y = front[i]
            if x["order"] == y["order"]:
                continue
            same = x["task_sha256"] == y["task_sha256"]
            if same and x["label"] != y["label"]:
                raise ValueError("Changed judgement for identical output")
            counts[x["label"], y["label"], same] += 1
        for (old, new, same), n in sorted(counts.items()):
            low = int(new == "preserved") - int(old in ("preserved", "unclear"))
            high = int(new in ("preserved", "unclear")) - int(old == "preserved")
            rows.append(
                dict(
                    system=system,
                    before=old,
                    after=new,
                    identical=int(same),
                    n=n,
                    worst_delta=0 if same else low * n,
                    best_delta=0 if same else high * n,
                )
            )
    return rows


def movement_table():
    run = read_json(ROOT / "cpu" / "manifest.json")["c5e"]
    path = ROOT / "mlflow" / "artifacts" / run["run_id"] / "artifacts" / "study"
    if file_sha256(path / "summary.json") != run["summary_sha256"]:
        raise ValueError("C5e summary differs from recorded run")
    return table(moved_rows(list(read_jsonl(path / "ratings.jsonl"))))


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-local-moves",
        action="store_true",
        help="Include C5e transitions and C5o–q paired outcomes from local MLflow",
    )
    args = parser.parse_args()
    outputs = tables()
    if args.with_local_moves:
        from .ten_tables import decisions

        outputs["02-moves.csv"] = movement_table()
        outputs["02-mixed-decisions.csv"] = table(list(decisions()))
    for name, body in outputs.items():
        (CARDS / name).write_text(body, encoding="utf-8")
        print(name)


if __name__ == "__main__":
    main()
