"""Card 03, C6f. Budget both opening a sentence and reviewing each alignment in it."""

from collections import defaultdict

import numpy as np

from ..config import file_sha256, fingerprint, read_jsonl
from .common import SEED
from .review_fit import quotas

BUDGETS = (67, 139)
OVERHEAD = (0, 1, 2, 4, 8)


def prepare(study):
    def parent(name):
        p = study.base / "c6e" / (name + ".jsonl")
        study.inputs["c6e/" + p.name] = file_sha256(p)
        return list(read_jsonl(p))

    words = parent("words")
    scores = parent("all-holdout")
    if len(words) != 959:
        raise ValueError("Check population")
    for x, s in zip(words, scores, strict=True):
        if any(x[k] != s[k] for k in ("id", "word", "work")) or not 0 <= -s["full"] <= 1:
            raise ValueError("Invalid held-out priority")
        x["fold"] = s["fold"]
        x["risk"] = -s["full"]
        x["tie"] = fingerprint([SEED, x["id"], x["word"]])
    for key in ("work", "id"):
        sets = defaultdict(set)
        for r in words:
            sets[r[key]].add(r["fold"])
        if any(len(s) != 1 for s in sets.values()):
            raise ValueError("A work was split")
    return words


def greedy(rows, budget, overhead, ratio=False):
    """Continue down the ranking if a new opening is too expensive."""
    selected = []
    opened = set()
    choices = list(rows)
    while budget and choices:

        def price(r):
            return 1 + overhead * (r["id"] not in opened)

        affordable = [r for r in choices if price(r) <= budget]
        if not affordable:
            break
        row = min(affordable, key=lambda r: (-r["risk"] / (price(r) if ratio else 1), r["tie"]))
        selected.append(row)
        budget -= price(row)
        opened.add(row["id"])
        choices.remove(row)
    return selected


def optimal(rows, budget, overhead):
    """Within a sentence only its descending risk prefixes can be optimal."""
    if overhead == 0:
        return sorted(rows, key=lambda r: (-r["risk"], r["tie"]))[:budget]
    grouped = defaultdict(list)
    for r in sorted(rows, key=lambda r: (-r["risk"], r["tie"])):
        grouped[r["id"]].append(r)
    # best[cost] is the maximum predicted yield at this exact cost.
    best = {0: (0.0, ())}
    for words in grouped.values():
        prior = best
        best = prior.copy()
        gain = 0.0
        for n, r in enumerate(words, 1):
            gain += r["risk"]
            for cost, (value, taken) in prior.items():
                used = cost + overhead + n
                if used <= budget and (used not in best or value + gain > best[used][0]):
                    best[used] = (value + gain, taken + tuple(words[:n]))
    return list(max(best.values(), key=lambda x: (x[0], len(x[1])))[1])


def summarize(rows, overhead):
    n = len({r["id"] for r in rows})
    if len({(r["id"], r["word"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate review")
    return dict(
        words=len(rows),
        sentences=n,
        cost=len(rows) + overhead * n,
        predicted=sum(r["risk"] for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("error", "offered_error", "omission", "unresolved_empty", "partial")
        },
    )


def compare(rows, budget, overhead, *, pooled=False):
    folds = np.array([0 if pooled else r["fold"] for r in rows])
    methods = {"ranking": greedy, "ratio": lambda *args: greedy(*args, ratio=True), "groups": optimal}
    all_selected = {k: [] for k in methods}
    breakdown = []
    for j, limit in enumerate(quotas(folds, budget)):
        batch = [r for r, k in zip(rows, folds, strict=True) if k == j]
        info = {}
        for name, algorithm in methods.items():
            picked = algorithm(batch, int(limit), overhead)
            all_selected[name].extend(picked)
            info[name] = summarize(picked, overhead)
            if info[name]["cost"] > limit:
                raise ValueError("Quota exceeded")
        if any(info["groups"]["predicted"] + 1e-10 < x["predicted"] for x in info.values()):
            raise ValueError("Lost expected yield")
        breakdown.append({name: r["error"] for name, r in info.items()})
    return dict(
        budget=budget,
        overhead=overhead,
        methods={name: summarize(picked, overhead) for name, picked in all_selected.items()},
        folds=breakdown,
    ), all_selected


def run(study):
    study.params.update(
        budgets=BUDGETS,
        prices=OVERHEAD,
        primary_price=2,
        priority="C6e full out-of-file risk",
        cost="1 per word plus fixed first opening of sentence within fold",
    )
    rows = prepare(study)
    result = {}
    for name in ("folds", "pooled"):
        result[name] = {}
        for b in BUDGETS:
            result[name][str(b)] = {}
            for price in OVERHEAD:
                details, picks = compare(rows, b, price, pooled=name == "pooled")
                result[name][str(b)][str(price)] = details
                if name == "folds" and price == 2:
                    study.rows(
                        f"selected-{b}",
                        (
                            {"id": r["id"], "word": r["word"], "risk": r["risk"], "fold": r["fold"]}
                            for r in picks["groups"]
                        ),
                    )
    for b in BUDGETS:
        main = result["folds"][str(b)]["2"]["methods"]
        a, g = main["ranking"], main["groups"]
        study.log(
            {f"budget{b}_{k}": v["error"] for k, v in main.items()},
            f"Бюджет {b} условных единиц. Если открыть предложение стоит как проверить два слова, "
            f"обычная очередь проверяет {a['words']} слов и находит {a['error']} расхождений. "
            f"Проверка группами охватывает {g['words']} слов и находит {g['error']}.",
        )
    return result
