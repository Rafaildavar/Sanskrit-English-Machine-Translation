"""Regenerate the public ZIP-card tables from committed aggregates, without raw texts."""

import csv
from io import StringIO

from ..config import PROJECT, read_json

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
    return {"02-minimal-pairs.csv": table(examples), "02-free.csv": table(rows)}


def tables():
    return {**verse_tables(), **role_tables(), **review_tables()}


def main():
    for name, body in tables().items():
        (CARDS / name).write_text(body, encoding="utf-8")
        print(name)


if __name__ == "__main__":
    main()
