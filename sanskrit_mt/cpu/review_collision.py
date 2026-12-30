"""Card 03, C6h. Test a simple unlabeled priority adjustment for competing spans."""

import numpy as np

from .review import MAIN, load
from .review_empty import PRIMARY, bootstrap, count, ranks, records, selected, weights
from .review_fit import split, stratified

METHOD = "shift2"
BUDGETS = (29, 67, 139, 240)


def conflicts(spans, i, stacks):
    others = {j for j, v in spans.items() if j != i and v & spans.get(i, frozenset())}
    outside = {j for j in others if not any({j, i} <= group for group in stacks)}
    return len(others), len(outside)


def adjusted(rows, shift, key="conflict"):
    return np.array([6 * (r["votes"] - shift * int(r[key] > 0)) - r["alt"] for r in rows])


def scores(rows):
    return (
        ranks(rows)
        | {f"shift{n}": adjusted(rows, n) for n in (1, 2, 3)}
        | {
            "outside_stack": adjusted(rows, 2, "outside"),
            "conflict_tie": np.array(
                [2 * s - int(r["conflict"] > 0) for s, r in zip(adjusted(rows, 0), rows, strict=True)]
            ),
        }
    )


def output(rows):
    rankings = scores(rows)
    folds = split(rows)
    return dict(
        n=len(rows),
        errors=sum(r["error"] for r in rows),
        budgets={str(b): {k: count(rows, weights(x, b)) for k, x in rankings.items()} for b in BUDGETS},
        quota={k: count(rows, stratified(x, folds, 67)) for k, x in rankings.items()},
        paired={
            k: bootstrap(rows, rankings, k, 67, primary=METHOD) for k in ("error", "partial", "omission")
        },
    )


def run(study):
    study.params.update(
        shifts=(1, 2, 3),
        primary_shift=2,
        budgets=BUDGETS,
        budget=67,
        draws=5000,
        priority="support minus shift for a collision, then descending alternative support",
    )
    rows = records(study)
    items, _, students = load(study, annotation_tokens=True)
    for r in rows:
        key = r["id"]
        stacks = [set(u["indices"]) for u in items[key]["units"] if u["kind"] == "stack"]
        conflict, outside = conflicts(students[MAIN][key][0], r["word"], stacks)
        if conflict != r["conflict"] or conflict and not r["proposed"]:
            raise ValueError("Inconsistent conflict mark")
        r["outside"] = outside
    study.rows("words", rows)
    chosen = selected(rows, adjusted(rows, 2), 67)
    study.rows(
        "queue",
        ({k: rows[j][k] for k in ("id", "word", "votes", "alt", "conflict", "proposed")} for j in chosen),
    )
    offered = [r for r in rows if r["proposed"]]
    groups = {
        "none": [r for r in offered if not r["conflict"]],
        "stack_only": [r for r in offered if r["conflict"] and not r["outside"]],
        "outside": [r for r in offered if r["outside"]],
    }
    report = {
        "all": output(rows),
        "offered": output(offered),
        "realization": count(rows, np.isin(np.arange(len(rows)), chosen).astype(float)),
        "offered_groups": {
            k: dict(
                n=len(v),
                errors=sum(r["error"] for r in v),
                partial=sum(r["partial"] for r in v),
                unanimous=sum(r["votes"] == 5 for r in v),
                unanimous_errors=sum(r["votes"] == 5 and r["error"] for r in v),
            )
            for k, v in groups.items()
        },
    }
    for name in ("all", "offered"):
        z = report[name]["budgets"]["67"]
        main = z[METHOD]
        study.log(
            {name + "_" + k: v["error"] for k, v in z.items()},
            (
                f"При бюджете 67 среди {report[name]['n']} слов правило C6d даёт {z[PRIMARY]['error']:.2f} находок, "
                f"с поправкой на пересечение {main['error']:.2f}, включая {main['omission']:.2f} пропуска"
            ).replace(".", ",")
            + ".",
        )
    return report
