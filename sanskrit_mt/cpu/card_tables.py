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


def tables():
    return {**verse_tables(), **role_tables(), **review_tables()}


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
        "--with-local-moves", action="store_true", help="Include the C5e transition counts from local MLflow"
    )
    args = parser.parse_args()
    outputs = tables()
    if args.with_local_moves:
        outputs["02-moves.csv"] = movement_table()
    for name, body in outputs.items():
        (CARDS / name).write_text(body, encoding="utf-8")
        print(name)


if __name__ == "__main__":
    main()
