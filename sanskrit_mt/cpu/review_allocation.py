"""Card 03, C6l. Separate the number of empty slots from ranking within each pool."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..config import file_sha256, read_json, read_jsonl
from .common import SEED, interval
from .review_empty import records, weights
from .review_fit import quotas, split
from .review_matched import Review, OUTCOMES
from .review_refit import DRAWS, resample_blocks
from .review_reserve import quota, reserve

BUDGETS = (67, 139)
METHODS = ("full", "protected", "as_model", "half", "two_thirds")
MEASURES = (*OUTCOMES, "empty")
PAIRS = (
    ("full", "protected"),
    ("as_model", "protected"),
    ("full", "as_model"),
    ("full", "half"),
    ("full", "two_thirds"),
)


def shares(base, offered, budget, number):
    """Match expected slots by mixing the two nearest feasible integer allocations."""
    low = max(0, budget - int(offered.sum()))
    high = min(budget, int((~offered).sum()))
    q = min(float(high), max(float(low), float(number)))
    floor = int(q)
    p = reserve(base, offered, budget, floor)
    if floor == q:
        return p
    return p + (q - floor) * (reserve(base, offered, budget, floor + 1) - p)


def allocation(urgent, offered, risk, limit):
    model = weights(-risk, limit)
    empty = model[~offered].sum()
    wishes = [
        quota(int((~offered).sum()), len(offered), limit),
        empty,
        quota(1, 2, limit),
        quota(2, 3, limit),
    ]
    matrix = np.stack([model, *(shares(urgent, offered, limit, t) for t in wishes)])
    if not np.allclose(matrix.sum(1), limit) or not np.isclose(matrix[2, ~offered].sum(), empty):
        raise ValueError("Mismatched total cost or number of missing proposals")
    return matrix


def compare(d, blocks, limits):
    totals = np.zeros((len(BUDGETS), len(METHODS), len(MEASURES)))
    empty = []
    for j, valid in enumerate(blocks):
        train = np.concatenate([v for i, v in enumerate(blocks) if i != j])
        if not set(d.work[train]).isdisjoint(d.work[valid]):
            raise ValueError("Work overlap")
        scale = StandardScaler().fit(d.x[train])
        fit = LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs")
        fit.fit(scale.transform(d.x[train]), d.y[train, 0])
        risk = fit.predict_proba(scale.transform(d.x[valid]))[:, 1]
        offered = d.offered[valid]
        outcomes = np.column_stack([d.y[valid], ~offered])
        counts = []
        for i, k in enumerate(limits):
            w = allocation(d.urgent[valid], offered, risk, int(k[j]))
            values = w @ outcomes
            counts.append(values[:2, -1].tolist())
            totals[i] += values
        empty.append(counts)
    return totals, empty


def report(scores):
    return {k: dict(zip(MEASURES, v.tolist(), strict=True)) for k, v in zip(METHODS, scores, strict=True)}


def analyze(samples):
    result = {}
    for a, b in PAIRS:
        delta = samples[:, METHODS.index(a)] - samples[:, METHODS.index(b)]
        result[a + "_minus_" + b] = {
            k: dict(
                ci95=interval(v),
                mean=float(v.mean()),
                wins=int((v > 1e-8).sum()),
                ties=int((abs(v) <= 1e-8).sum()),
                losses=int((v < -1e-8).sum()),
            )
            for k, v in zip(MEASURES, delta.T, strict=True)
        }
    return result


def run(study):
    d = Review(records(study))
    folds = split(d.rows)
    limits = [quotas(folds, b) for b in BUDGETS]
    study.params.update(
        folds=5, budgets=BUDGETS, primary=139, methods=METHODS, measures=MEASURES, draws=DRAWS
    )
    point, counts = compare(d, [np.flatnonzero(folds == j) for j in range(5)], limits)
    parent = study.base / "c6k" / "summary.json"
    previous = study.base / "c6k" / "paired.jsonl"
    study.inputs["c6k-point"] = file_sha256(parent)
    study.inputs["c6k-draws"] = file_sha256(previous)
    fixed = read_json(parent)["all"]
    for i, b in enumerate(BUDGETS):
        for j, k in enumerate(METHODS[:2]):
            if not np.allclose(point[i, j, :4], [fixed[str(b)]["methods"][k][v] for v in OUTCOMES]):
                raise ValueError("Not the same point estimate as C6k")
    rng = np.random.default_rng(SEED)
    values = []
    for i, rec in enumerate(read_jsonl(previous)):
        blocks = resample_blocks(folds, d.work, rng)
        draws, _ = compare(d, blocks, limits)
        if (
            i != rec["replicate"]
            or sum(map(len, blocks)) != rec["n"]
            or not np.allclose(draws[0, :2, :4], np.array(rec["totals"])[[3, 2]], rtol=0, atol=1e-8)
        ):
            raise ValueError(f"Different draw from C6k at {i}")
        values.append(draws)
        if (i + 1) % 500 == 0:
            print("Matched draws", i + 1, flush=True)
    if len(values) != DRAWS:
        raise ValueError("Incomplete bootstrap")
    study.rows("paired", (dict(replicate=i, totals=v.tolist()) for i, v in enumerate(values)))
    array = np.stack(values)
    result = dict(draws=DRAWS, models=5 * DRAWS, budgets={})
    for i, b in enumerate(BUDGETS):
        cuts = dict(
            fold_budgets=limits[i].tolist(),
            fold_empty=[v[i] for v in counts],
            methods=report(point[i]),
            differences=analyze(array[:, i]),
        )
        result["budgets"][str(b)] = cuts
        m = cuts["methods"]
        study.log(
            {k + str(b) + "_omissions": v["omission"] for k, v in m.items()},
            (
                f"За {b} проверок пропусков у правила с пропорциональным резервом {m['protected']['omission']:.2f}, "
                f"у того же правила с числом мест от регрессии {m['as_model']['omission']:.2f}, "
                f"у самой регрессии {m['full']['omission']:.2f}"
            ).replace(".", ",")
            + ".",
        )
    return result
