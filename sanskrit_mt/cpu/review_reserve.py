"""Card 03, C6j. Protect the share of empty proposals while prioritizing overlaps."""

import numpy as np

from .common import SEED, interval
from .review_empty import PRIMARY, count, ranks, records, selected, weights

OUTCOMES = ("error", "omission", "offered_error", "partial")
BUDGETS = (67, 139)


def quota(empty, n, budget):
    """Round half up using integer counts, including in file bootstrap draws."""
    return (2 * empty * budget + n) // (2 * n)


def rules(rows):
    base = ranks(rows)[PRIMARY]
    offered = np.array([r["proposed"] for r in rows], bool)
    collisions = np.array([r["conflict"] > 0 for r in rows])
    return offered, base, base - 50 * collisions


def reserve(scores, offered, budget, empty):
    p = np.zeros(len(scores))
    p[offered] = weights(scores[offered], budget - empty)
    p[~offered] = weights(scores[~offered], empty)
    return p


def concrete(rows, scores, offered, budget, empty):
    positions = []
    for mask, cost in ((offered, budget - empty), (~offered, empty)):
        index = np.flatnonzero(mask)
        picks = selected([rows[i] for i in index], scores[mask], cost)
        positions.extend(index[picks].tolist())
    if len(set(positions)) != budget or sum(not offered[i] for i in positions) != empty:
        raise ValueError("A word was duplicated or a quota was missed")
    return positions


def hits(rows, scores, mask, idx, copies, cost):
    """Exact expectations at tied ranks, with one quota per resampled population."""
    levels, group = np.unique(scores[mask], return_inverse=True)
    loc = idx[mask], group
    size = np.zeros((copies.shape[1], len(levels)))
    np.add.at(size, loc, 1)
    n = copies @ size
    before = n.cumsum(axis=1) - n
    w = np.clip((np.asarray(cost).reshape(-1, 1) - before) / np.maximum(1, n), 0, 1)
    if not np.allclose((w * n).sum(axis=1), cost):
        raise ValueError("Too few words in a resampled stratum")
    result = []
    for field in OUTCOMES:
        y = np.zeros_like(size)
        np.add.at(y, loc, np.array([r[field] for r in rows], int)[mask])
        result.append((w * (copies @ y)).sum(axis=1))
    return np.array(result).T


def bootstrap(rows, budget, draws=5000):
    offered, base, urgent = rules(rows)
    names, idx = np.unique([r["work"] for r in rows], return_inverse=True)
    rng = np.random.default_rng(SEED)
    copies = rng.multinomial(len(names), [1 / len(names)] * len(names), size=draws)
    n = copies @ np.bincount(idx, minlength=len(names))
    n_empty = copies @ np.bincount(idx[~offered], minlength=len(names))
    q = quota(n_empty, n, budget)

    def score(scores, mask, cost):
        return hits(rows, scores, mask, idx, copies, cost)

    all_words = np.ones(len(rows), bool)
    base_empty = score(base, ~offered, q)
    primary = base_empty + score(urgent, offered, budget - q)
    other = dict(
        ordinary=score(base, all_words, budget),
        priority=score(urgent, all_words, budget),
        split=base_empty + score(base, offered, budget - q),
    )
    result = dict(draws=draws, groups=len(names), empty_ci=interval(q), vs={})
    for k, data in other.items():
        delta = primary - data
        result["vs"][k] = dict(
            ci95={outcome: interval(delta[:, i]) for i, outcome in enumerate(OUTCOMES)},
            both=int(((delta[:, 0] > 1e-8) & (delta[:, 1] >= -1e-8)).sum()),
        )
    return result


def compare(rows, budget, *, detail=False):
    offered, base, urgent = rules(rows)
    q = int(quota(int((~offered).sum()), len(rows), budget))
    result = dict(
        n=len(rows),
        budget=budget,
        empty=q,
        errors=sum(r["error"] for r in rows),
        ordinary=count(rows, weights(base, budget)),
        priority=count(rows, weights(urgent, budget)),
        split=count(rows, reserve(base, offered, budget, q)),
        protected=count(rows, reserve(urgent, offered, budget, q)),
    )
    if detail:
        result["curve"] = {
            str(k): count(rows, reserve(urgent, offered, budget, k)) for k in range(budget + 1)
        }
        result["paired"] = bootstrap(rows, budget)
    return result


def run(study):
    study.params.update(
        budgets=BUDGETS,
        primary=67,
        empty="round(share*budget), half up",
        ranking="C6i within offered + C6d within empty",
        draws=5000,
        ties="uniform, separate hash queue",
    )
    rows = records(study)
    removed = {r["id"] for r in rows if r["conflict"]}
    smaller = [r for r in rows if r["id"] not in removed]
    if len(removed) != 4 or len(smaller) != 913:
        raise ValueError("Unexpected C6i exclusion")
    result = {"all": {}, "without": {}}
    for b in BUDGETS:
        result["all"][str(b)] = compare(rows, b, detail=True)
        result["without"][str(b)] = compare(smaller, b)
    core = result["all"]["67"]
    offered, _, urgent = rules(rows)
    picks = concrete(rows, urgent, offered, 67, core["empty"])
    study.rows(
        "queue",
        (
            {k: rows[j][k] for k in ("id", "word", "votes", "alt", "available", "proposed", "conflict")}
            for j in picks
        ),
    )
    result["observed"] = count(rows, np.isin(np.arange(len(rows)), picks).astype(float))
    result["contexts"] = len({rows[j]["id"] for j in picks})
    result["by_file"] = {}
    for name in sorted({r["work"] for r in rows}):
        reduced = compare([r for r in rows if r["work"] != name], 67)
        result["by_file"][name] = {k: reduced["protected"][k] - reduced["ordinary"][k] for k in OUTCOMES}
    primary = core["protected"]
    study.log(
        {
            "expected": primary["error"],
            "omissions": primary["omission"],
            "empty": core["empty"],
            "observed": result["observed"]["error"],
            "observed_omissions": result["observed"]["omission"],
        },
        (
            f"При резерве {core['empty']} из 67 мест для пустых ответов ожидается {primary['error']:.2f} расхождения, "
            f"в том числе {primary['omission']:.2f} подтверждённого пропуска"
        ).replace(".", ",")
        + f". В конкретной очереди {result['observed']['error']:.0f} расхождений, пропусков {result['observed']['omission']:.0f}.",
    )
    return result
