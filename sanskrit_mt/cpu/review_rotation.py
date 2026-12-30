"""C6m. Rotate each published aligner into the primary role before forming the queue."""

from collections import Counter

import numpy as np

from .paired import DRAWS, bounds, multiplicity, primary
from .review import MAIN, OTHERS, load
from .review_empty import alternatives
from .review_reserve import BUDGETS, OUTCOMES, compare, hits, quota, rules

MODELS = (MAIN, *OTHERS)
GEMMA = "gemma2-9b-mitra"


def words(items, gold, students, main):
    others = [k for k in MODELS if k != main]
    for key, item in items.items():
        prediction, conf = students[main][key]
        if prediction is None:
            continue
        if set(gold[key]) != {"A", "B", "C"}:
            raise ValueError("Missing annotator")
        for u in item["units"]:
            if u["kind"] != "token":
                continue
            i = u["indices"][0]
            term = prediction.get(i, frozenset())
            choices = {
                m: None if (d := students[m][key][0]) is None else d.get(i, frozenset()) for m in others
            }
            info = alternatives(term, choices.values())
            answers = [r[i] for r in gold[key].values()]
            most, n = Counter(answers).most_common(1)[0]
            target = most if n >= 2 else None
            yield dict(
                id=key,
                work=item["file"],
                word=i,
                proposed=bool(term),
                conf=conf,
                **info,
                term=term,
                choices=choices,
                target=target,
                fraction=info["votes"] / max(1, info["available"]),
                conflict=sum(bool(v & term) for j, v in prediction.items() if j != i),
                error=term != target,
                partial=sum(bool(x & term) for x in answers) < 2 if term else term != target,
                offered_error=bool(term) and term != target,
                omission=not term and bool(target),
                no_majority=target is None,
                unresolved_empty=not term and target is None,
            )


def panel(study):
    original = load(study, annotation_tokens=True)
    data = list(words(*original, MAIN))
    if (
        len(data) != 959
        or len({(r["id"], r["word"]) for r in data}) != 959
        or sum(r["error"] for r in data) != 125
    ):
        raise ValueError("Different tokenization or training slice")
    return original, data


def bootstrap(rows, budget, draws=DRAWS):
    offered, ordinary, urgent = rules(rows)
    names, index = np.unique([r["work"] for r in rows], return_inverse=True)
    copies = multiplicity(len(names), draws)
    n = copies @ np.bincount(index)
    q = quota(copies @ np.bincount(index[~offered], minlength=len(names)), n, budget)
    selected = hits(rows, urgent, offered, index, copies, budget - q) + hits(
        rows, ordinary, ~offered, index, copies, q
    )
    base = hits(rows, ordinary, np.ones(len(rows), bool), index, copies, budget)
    return dict(
        works=len(names), **{field: bounds(selected[:, j] - base[:, j]) for j, field in enumerate(OUTCOMES)}
    )


def describe(rows, detail=False):
    collisions = {r["id"] for r in rows if r["conflict"]}
    result = dict(
        n=len(rows),
        sentences=len({r["id"] for r in rows}),
        works=len({r["work"] for r in rows}),
        errors=sum(r["error"] for r in rows),
        omissions=sum(r["omission"] for r in rows),
        disputed=sum(r["no_majority"] for r in rows),
        offered=sum(r["proposed"] for r in rows),
        colliding_sentences=len(collisions),
        colliding=sum(r["conflict"] > 0 for r in rows),
        colliding_errors=sum(r["conflict"] > 0 and r["error"] for r in rows),
        budgets={},
    )
    for b in BUDGETS:
        item = result["budgets"][str(b)] = compare(rows, b)
        if detail:
            item["paired"] = bootstrap(rows, b)
            for k in OUTCOMES:
                item["paired"][k]["delta"] = item["protected"][k] - item["ordinary"][k]
    return result


def run(study):
    study.params.update(
        draws=DRAWS,
        budgets=BUDGETS,
        primary=GEMMA,
        models=MODELS,
        population="all tokens with usable main, plus common sentences",
        ranking="C6j vs C6d",
        tokenization="annotation tokens excluding punctuation",
    )
    original, base = panel(study)
    result = dict(models={})
    for model in MODELS:
        rows = base if model == MAIN else list(words(*original, model))
        common = [r for r in rows if r["available"] == 5]
        no_overlap = {r["id"] for r in rows if r["conflict"]}
        reduced = [r for r in rows if r["id"] not in no_overlap]
        item = result["models"][model] = dict(
            all=describe(rows, True), common=describe(common), without=describe(reduced)
        )
        item["omitted"] = {}
        for w in sorted({r["work"] for r in rows}):
            x = compare([r for r in rows if r["work"] != w], 67)
            item["omitted"][w] = x["protected"]["error"] - x["ordinary"]["error"]
    if len({v["common"]["n"] for v in result["models"].values()}) != 1:
        raise ValueError("Mismatched common population")
    main = result["models"][GEMMA]["all"]
    x = main["budgets"]["67"]
    a, b = x["ordinary"]["error"], x["protected"]["error"]
    result["primary"] = primary(a, b, x["paired"]["error"], higher=True, unit="count")
    study.log(
        dict(words=main["n"], ordinary=a, protected=b, delta=b - a, colliding=main["colliding"]),
        (
            f"Gemma 2 9B MITRA как основная модель, {main['n']} слов и 67 проверок. "
            f"По голосам ожидается {a:.2f} расхождения, при учёте пересечений и резерва {b:.2f}"
        ).replace(".", ",")
        + ".",
    )
    return result
