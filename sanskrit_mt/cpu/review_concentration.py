"""Card 03, C6i. Are a few sentences driving the structural review result?"""

from collections import defaultdict

import numpy as np

from .review import MAIN, decisions, load
from .review_empty import PRIMARY, bootstrap, count, ranks, signals, weights
from .review_fit import split
from .review_refit import sensitivity


def components(spans, indices):
    """Connected components of tokens sharing any predicted English position."""
    candidates = {i for i in indices if spans.get(i)}
    while candidates:
        node = min(candidates)
        candidates.remove(node)
        seen = {node}
        pending = [node]
        while pending:
            token = pending.pop()
            linked = {j for j in candidates if spans[j] & spans[token]}
            pending.extend(sorted(linked))
            seen.update(linked)
            candidates -= linked
        if len(seen) > 1:
            yield sorted(seen)


def read(study, annotation):
    items, gold, students = load(study, annotation_tokens=annotation)
    rows = []
    grouped = defaultdict(dict)
    for r in decisions(items, gold, students, annotation_tokens=annotation):
        info = signals(items[r["id"]], students, r["word"])
        s = dict(
            r,
            **info,
            offered_error=r["proposed"] and r["error"],
            omission=not r["proposed"] and not r["no_majority"] and not r["expert_none"],
            unresolved_empty=not r["proposed"] and r["no_majority"],
            partial=r["partial_error"] if r["proposed"] else r["error"],
        )
        rows.append(s)
        grouped[r["id"]][r["word"]] = s
    detail = []
    for name, words in grouped.items():
        for group in components(students[MAIN][name][0], words):
            records = [words[j] for j in group]
            detail.append(
                dict(
                    file=records[0]["work"],
                    row=int(name.rsplit(":", 1)[1]),
                    positions=group,
                    disagreements=sum(r["error"] for r in records),
                    empty_majority=sum(r["expert_none"] for r in records),
                    unanimous=sum(r["votes"] == 5 for r in records),
                )
            )
    if sum(len(r["positions"]) for r in detail) != sum(r["conflict"] > 0 for r in rows):
        raise ValueError("Missing or repeated word in collision graph")
    return rows, detail


def compare(rows, *, detail=False):
    base = ranks(rows)[PRIMARY]
    urgent = base - 50 * np.array([r["conflict"] > 0 for r in rows])
    result = dict(
        n=len(rows),
        errors=sum(r["error"] for r in rows),
        collisions=sum(r["conflict"] > 0 for r in rows),
        collision_errors=sum(r["conflict"] > 0 and r["error"] for r in rows),
        ordinary=count(rows, weights(base, 67)),
        priority=count(rows, weights(urgent, 67)),
    )
    if detail:
        result["paired"] = {
            k: bootstrap(rows, {"ordinary": base, "priority": urgent}, k, 67, primary="priority")["ordinary"]
            for k in ("error", "omission", "partial")
        }
    return result


def investigate(rows, groups, omit):
    selected = [r for r in rows if r["id"] not in omit]
    by_sentence = {}
    for key in sorted(omit):
        r = next(r for r in rows if r["id"] == key)
        label = r["work"] + ":" + key.rsplit(":", 1)[1]
        by_sentence[label] = compare([s for s in rows if s["id"] != key])
    folds = split(rows)
    keep = np.array([r["id"] not in omit for r in rows])
    return dict(
        all=compare(rows, detail=True),
        offered=compare([r for r in rows if r["proposed"]], detail=True),
        components=groups,
        leave_one_out=by_sentence,
        leave_all_out=compare(selected),
        regression=sensitivity(rows, folds),
        regression_without=sensitivity(selected, folds[keep]),
    )


def run(study):
    study.params.update(
        budget=67,
        draws=5000,
        rank="collision first then C6d",
        segmentation=("annotation", "regex"),
        regression="C6e, original block IDs with quotas rebalanced",
    )
    primary, components_all = read(study, True)
    alternative, components_other = read(study, False)
    omit = {r["id"] for r in primary if r["conflict"]}
    if len(omit) != 4:
        raise ValueError("Expected the four C6h sentences")
    result = {"omitted_sentences": len(omit)}
    for label, rows, parts in (
        ("annotation", primary, components_all),
        ("regex", alternative, components_other),
    ):
        result[label] = investigate(rows, parts, omit)
        a = result[label]["all"]
        b = result[label]["regression_without"]
        study.log(
            {
                label + "_urgent": a["priority"]["error"],
                label + "_base": a["ordinary"]["error"],
                label + "_delta_without": b["delta"],
            },
            ("Токены разметки" if label == "annotation" else "Раздельные части слова")
            + (
                f", за 67 проверок с приоритетом пересечений {a['priority']['error']:.2f} находок, "
                f"обычно {a['ordinary']['error']:.2f}"
            ).replace(".", ",")
            + ". "
            + (f"Без четырёх предложений разница модели и правила {b['delta']:+.2f}").replace(".", ",")
            + ".",
        )
    result["changed"] = dict()
    for field in ("conflict", "error", "votes"):
        if any(
            (x["id"], x["word"]) != (y["id"], y["word"]) for x, y in zip(primary, alternative, strict=True)
        ):
            raise ValueError("Unmatched tokens")
        result["changed"][field] = sum(
            x[field] != y[field] for x, y in zip(primary, alternative, strict=True)
        )
    return result
