"""Card 03, C6d. Prioritize both positive alignments and missing proposals."""

from collections import Counter

import numpy as np

from ..config import fingerprint
from .common import SEED, interval
from .review import MAIN, OTHERS, decisions, load

BUDGETS = (8, 29, 48, 67, 96, 139, 192, 240, 360, 480, 559)
PRIMARY = "support_alt"
OUTCOMES = ("error", "partial", "offered_error", "omission", "unresolved_empty", "no_majority", "proposed")


def alternatives(primary, choices):
    """None is an unusable translation. The empty set is an explicit vote for no span."""
    valid = [x for x in choices if x is not None]
    other = Counter(x for x in valid if x != primary)
    return dict(
        votes=valid.count(primary),
        available=len(valid),
        alt=max(other.values(), default=0),
        distinct=len(other),
        empty=valid.count(frozenset()),
        overlap=sum(bool(primary & x) for x in valid),
        mean_width=sum(map(len, valid)) / max(1, len(valid)),
    )


def signals(item, students, i):
    key = item["id"]
    predictions = students[MAIN][key][0]
    primary = predictions.get(i, frozenset())
    other = [None if (v := students[m][key][0]) is None else v.get(i, frozenset()) for m in OTHERS]
    token = next(t for t in item["tokens"] if t["i"] == i)
    stacks = [u for u in item["units"] if u["kind"] == "stack" and i in u["indices"]]
    return {
        **alternatives(primary, other),
        "width": len(primary),
        "stack": int(bool(stacks)),
        "size": len(item["tokens"]),
        "english_size": len(item["en_tokens"]),
        "length": len(token["unsandhied"]),
        "position": i / len(item["tokens"]),
        "conflict": sum(bool(v & primary) for j, v in predictions.items() if j != i),
    }


def records(study):
    items, gold, students = load(study, annotation_tokens=True)
    words = []
    for row in decisions(items, gold, students, annotation_tokens=True):
        info = signals(items[row["id"]], students, row["word"])
        if any(info[k] != row[k] for k in ("votes", "available")) or bool(info["width"]) != row["proposed"]:
            raise ValueError("Annotation tokens changed")
        proposed = row["proposed"]
        words.append(
            {
                **row,
                **info,
                "offered_error": proposed and row["error"],
                "omission": not proposed and not row["no_majority"] and not row["expert_none"],
                "unresolved_empty": not proposed and row["no_majority"],
                "partial": row["partial_error"] if proposed else row["error"],
            }
        )
    if len({(r["id"], r["word"]) for r in words}) != 959 or len(words) != 959:
        raise ValueError("Expected 959 distinct tokens")
    return words


def signals_to_rank(r):
    # Smaller values go first. The secondary count can never override a support difference.
    v = r["votes"]
    return dict(
        random=0,
        conf=r["conf"],
        c6=v if r["proposed"] else 6,
        votes=v,
        fraction=r["fraction"],
        support_alt=6 * v - r["alt"],
        alt_first=v - 6 * r["alt"],
    )


def ranks(rows):
    values = [signals_to_rank(r) for r in rows]
    return {k: np.array([r[k] for r in values]) for k in values[0]}


def weights(scores, budget):
    """Inclusion probabilities under uniform boundary tie breaking."""
    x = np.asarray(scores)
    if x.ndim != 1 or not np.isfinite(x).all() or not 0 <= budget <= len(x):
        raise ValueError("Invalid budget or scores")
    if budget == 0:
        return np.zeros(len(x))
    cutoff = np.partition(x, budget - 1)[budget - 1]
    priority = x < cutoff
    return priority.astype(float) + (x == cutoff) * ((budget - priority.sum()) / (x == cutoff).sum())


def count(rows, prob):
    if len(prob) != len(rows):
        raise ValueError("Expected one probability per word")
    return {field: float(prob @ [r[field] for r in rows]) for field in OUTCOMES}


def compare(rows, budget):
    return {k: count(rows, weights(x, budget)) for k, x in ranks(rows).items()}


def bootstrap(rows, scores, outcome, budget, *, draws=5000, primary=PRIMARY):
    """Rebuild the queue at a fixed absolute cost each time a work is resampled."""
    unique, index = np.unique([r["work"] for r in rows], return_inverse=True)
    rng = np.random.default_rng(SEED)
    multiplicities = rng.multinomial(len(unique), [1 / len(unique)] * len(unique), size=draws)
    hits = {}
    for k, x in scores.items():
        levels, group = np.unique(x, return_inverse=True)
        counts = np.zeros((len(unique), len(levels)))
        errors = np.zeros_like(counts)
        np.add.at(counts, (index, group), 1)
        np.add.at(errors, (index, group), [int(r[outcome]) for r in rows])
        n = multiplicities @ counts
        y = multiplicities @ errors
        positions = n.cumsum(1) - n
        if not (n.sum(1) >= budget).all():
            raise ValueError("Budget exceeds a resampled population")
        hits[k] = np.sum(y * np.clip((budget - positions) / np.maximum(1, n), 0, 1), axis=1)
    return {k: dict(ci95=interval(hits[primary] - v), draws=draws) for k, v in hits.items() if k != primary}


def selected(rows, scores, budget):
    # Stable, label-free shuffle within ties for a single reproducible queue.
    return sorted(
        range(len(rows)), key=lambda i: (scores[i], fingerprint([SEED, rows[i]["id"], rows[i]["word"]]))
    )[:budget]


def run(study):
    study.params.update(
        main=MAIN,
        others=OTHERS,
        dataset="train",
        gold_minimum=2,
        main_rule=PRIMARY,
        budget=67,
        draws=5000,
        tokenization="en_tokens, skip punctuation",
        ties="uniform expectation",
    )
    rows = records(study)
    study.rows("words", rows)
    scores = ranks(rows)
    picks = selected(rows, scores[PRIMARY], 67)
    study.rows(
        "queue",
        ({k: rows[j][k] for k in ("id", "word", "votes", "alt", "available", "proposed")} for j in picks),
    )
    totals = {k: sum(r[k] for r in rows) for k in OUTCOMES}
    if totals["offered_error"] + totals["omission"] + totals["unresolved_empty"] != totals["error"]:
        raise ValueError("Unaccounted error category")
    by_votes = {}
    for flag in (True, False):
        for v in range(6):
            sub = [r for r in rows if r["proposed"] == flag and r["votes"] == v]
            by_votes[("offered" if flag else "empty") + str(v)] = dict(
                n=len(sub),
                errors=sum(r["error"] for r in sub),
                omission=sum(r["omission"] for r in sub),
                alternative_3=sum(r["alt"] >= 3 for r in sub),
            )
    works = sorted({r["work"] for r in rows})
    result = dict(
        n=len(rows),
        sentences=len({r["id"] for r in rows}),
        works=len(works),
        totals=totals,
        by_votes=by_votes,
        budgets={str(b): compare(rows, b) for b in BUDGETS},
        observed=count(rows, np.isin(np.arange(len(rows)), picks).astype(float)),
        no_majority_removed=compare([r for r in rows if not r["no_majority"]], 67),
        offered_only=compare([r for r in rows if r["proposed"]], 67),
        all_available=compare([r for r in rows if r["available"] == 5], 67),
    )
    result["paired"] = {k: bootstrap(rows, scores, k, 67) for k in ("error", "partial", "omission")}
    result["leave_one_out"] = {}
    for work in works:
        trial = compare([r for r in rows if r["work"] != work], 67)
        result["leave_one_out"][work] = {k: v["error"] for k, v in trial.items()}
    for k, rec in result["budgets"]["67"].items():
        study.metrics[k + "_hits"] = rec["error"]
        study.metrics[k + "_omissions"] = rec["omission"]
    core = result["budgets"]["67"][PRIMARY]
    study.notes.append(
        (
            f"Среди {len(rows)} слов из {totals['error']} строгих расхождений за 67 проверок "
            f"ожидается {core['error']:.2f} при учёте совпадающего альтернативного ответа, "
            f"в том числе {core['omission']:.2f} пропусков с непустым большинством экспертов"
        ).replace(".", ",")
        + "."
    )
    return result
