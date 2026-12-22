"""Card 03, C6c. Replay the queue under ties and the loss of each supporting model."""

from collections import Counter

import numpy as np

from .common import SEED
from .review import MAIN, OTHERS, compare, decisions, expected, load

REPEATS = 10000


def simulate(scores, errors, budget, rng, draws=REPEATS):
    """Shuffle the cutoff tie uniformly. Earlier ties cannot change the hit count."""
    target = expected(scores, errors, budget)
    if not budget or draws < 1:
        raise ValueError("Positive budget and number of draws required")
    scores, errors = np.asarray(scores), np.asarray(errors, int)
    if scores.shape != errors.shape or scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("One finite score per decision required")
    cutoff = np.partition(scores, budget - 1)[budget - 1]
    below = scores < cutoff
    base = int(errors[below].sum())
    tied = errors[scores == cutoff]
    take = budget - int(below.sum())
    counts = np.fromiter((base + rng.permutation(tied)[:take].sum() for _ in range(draws)), int)
    return {
        "exact": target,
        "before": int(below.sum()),
        "ties": len(tied),
        "take": take,
        "possible": [base + max(0, take - int((1 - tied).sum())), base + min(take, int(tied.sum()))],
        "mean": float(counts.mean()),
        "p025_p975": np.quantile(counts, [0.025, 0.975], method="inverted_cdf").tolist(),
        "histogram": {str(k): int(n) for k, n in sorted(Counter(counts).items())},
    }


def support(r, students, names):
    key, i = r["id"], r["word"]
    spans = students[MAIN][key][0][i]
    available = [students[name][key][0] for name in names if students[name][key][0] is not None]
    votes = sum(other.get(i, frozenset()) == spans for other in available)
    return {
        **r,
        "votes": votes,
        "available": len(available),
        "fraction": votes / len(available) if available else 0,
    }


def discrepancy(r, students, gold):
    key, i = r["id"], r["word"]
    model = students[MAIN][key][0][i]
    experts = [a[i] for a in gold[key].values()]
    exact = sum(g == model for g in experts)
    overlap = sum(bool(g & model) for g in experts)
    empty = sum(not g for g in experts)
    if exact >= 2 or not model or (overlap < 2) != r["partial_error"]:
        raise ValueError("Inconsistent error definition")
    return {
        "id": key,
        "word": i,
        "en_positions": sorted(model),
        "experts_exact": exact,
        "experts_overlap": overlap,
        "experts_empty": empty,
        "category": "empty" if empty >= 2 else "boundary" if overlap >= 2 else "other",
    }


def run(study):
    study.params.update(
        main=MAIN,
        others=OTHERS,
        thresholds=[1, 2, 3, 4, 5, 6],
        budget=67,
        ties="uniform random permutation without replacement",
        draws=REPEATS,
        gold_minimum=2,
        tokenization="en_tokens, skip punctuation",
    )
    items, gold, students = load(study, annotation_tokens=True)
    words = list(decisions(items, gold, students, annotation_tokens=True))
    rows = [r for r in words if r["proposed"]]
    budget = study.params["budget"]
    if sum(r["votes"] < 3 for r in rows) != budget or any(support(r, students, OTHERS) != r for r in rows):
        raise ValueError("Could not reproduce the original queue")
    cases = [discrepancy(r, students, gold) for r in rows if r["votes"] == len(OTHERS) and r["error"]]
    study.rows("unanimous", cases)
    strict = compare(rows, budget)
    result = {
        "sentences": len(items),
        "tokens": len(words),
        "strict": strict,
        "unanimous_discrepancies": cases,
        "by_category": dict(Counter(c["category"] for c in cases)),
        "missing_votes": dict(sorted(Counter(str(len(OTHERS) - r["available"]) for r in rows).items())),
        "thresholds": {},
        "omit": {},
        "simulation": {},
    }
    rng = np.random.default_rng(SEED)
    for outcome in ("error", "partial_error"):
        errors = [r[outcome] for r in rows]
        result["simulation"][outcome] = {
            k: simulate([r[k] if k != "random" else 0 for r in rows], errors, budget, rng)
            for k in ("votes", "conf", "random")
        }
    for k in study.params["thresholds"]:
        size = sum(r["votes"] < k for r in rows)
        result["thresholds"][str(k)] = {
            "strict": compare(rows, size),
            "overlap": compare(rows, size, "partial_error"),
        }
    for name in OTHERS:
        retained = [who for who in OTHERS if who != name]
        rest = [support(r, students, retained) for r in rows]
        result["omit"][name] = {
            "strict": compare(rest, budget),
            "overlap": compare(rest, budget, "partial_error"),
            "budget_if_lt3": sum(r["votes"] < 3 for r in rest),
            "unavailable": sum(r["available"] < len(retained) for r in rest),
            "simulation": simulate([r["votes"] for r in rest], [r["error"] for r in rest], budget, rng),
        }
    counts = [v["strict"]["hits"]["votes"] for v in result["omit"].values()]
    sim = result["simulation"]["error"]
    study.log(
        {
            "n": len(rows),
            "budget": budget,
            "unanimous_errors": len(cases),
            "omit_min": min(counts),
            "omit_max": max(counts),
            **{k + "_sim": v["mean"] for k, v in sim.items()},
        },
        f"При {budget} проверках получено {sim['votes']['mean']:.2f} расхождения по голосам, "
        f"{sim['conf']['mean']:.2f} по уверенности и {sim['random']['mean']:.2f} при случайном отборе "
        f"за {REPEATS} повторов. С четырьмя дополнительными вариантами ожидание по голосам "
        f"от {min(counts):.2f} до {max(counts):.2f}. При полном согласии осталось {len(cases)} расхождений.",
    )
    return result
