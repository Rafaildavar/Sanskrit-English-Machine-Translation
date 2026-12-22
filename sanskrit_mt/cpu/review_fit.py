"""Card 03, C6e. Group-held-out review ranking with matched per-fold quotas."""

from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import SEED, interval
from .review_empty import PRIMARY, count, ranks, records, weights

VOTES = ("votes", "available", "alt", "distinct", "empty", "overlap", "fraction", "proposed", "mean_width")
STRUCTURAL = ("width", "stack", "size", "english_size", "length", "position", "conflict")
FEATURES = {"vote_fit": VOTES, "structure": VOTES + STRUCTURAL, "full": VOTES + STRUCTURAL + ("conf",)}
REPEATS = 20
BUDGETS = (29, 67, 139)


def split(rows, seed=None, n=5):
    """Use only the file ID and token count. The first run balances largest works first."""
    counts = Counter(r["work"] for r in rows)
    files = sorted(counts, key=lambda k: (-counts[k], k))
    if len(files) < n:
        raise ValueError("Not enough groups")
    if seed is not None:
        np.random.default_rng(seed).shuffle(files)
    loads = [0] * n
    assigned = {}
    for k in files:
        j = int(np.argmin(loads))
        assigned[k] = j
        loads[j] += counts[k]
    return np.array([assigned[r["work"]] for r in rows])


def quotas(folds, budget):
    if not 0 <= budget <= len(folds):
        raise ValueError("Invalid budget")
    counts = np.bincount(folds)
    if not counts.all():
        raise ValueError("Empty fold")
    base = counts * budget // len(folds)
    extra = np.argsort(-(counts * budget % len(folds)), kind="stable")
    base[extra[: budget - int(base.sum())]] += 1
    return base


def fit(rows, folds, keys):
    """Only listed fields enter X. Train and normalize on the other works."""
    x = np.array([[r[k] for k in keys] for r in rows], float)
    y = np.array([r["error"] for r in rows], int)
    prob = np.full(len(x), np.nan)
    for j in np.unique(folds):
        mask = folds == j
        work = {r["work"] for r, m in zip(rows, mask, strict=True) if m}
        if any(r["work"] in work for r, m in zip(rows, mask, strict=True) if not m):
            raise ValueError("Overlapping train and validation files")
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000))
        model.fit(x[~mask], y[~mask])
        prob[mask] = model.predict_proba(x[mask])[:, 1]
    if not np.isfinite(prob).all():
        raise ValueError("Missing out-of-fold probability")
    return -prob


def stratified(scores, folds, budget):
    result = np.zeros(len(folds))
    for j, n in enumerate(quotas(folds, budget)):
        mask = folds == j
        result[mask] = weights(scores[mask], int(n))
    if not np.isclose(result.sum(), budget):
        raise ValueError("Unequal spend")
    return result


def conditional(rows, scores, folds, budget, draws=5000):
    """Resample whole files inside blocks. Predictions remain out-of-fold and fixed."""
    rng = np.random.default_rng(SEED)
    values = {k: np.zeros(draws) for k in scores}
    for j, quota in enumerate(quotas(folds, budget)):
        mask = folds == j
        works, idx = np.unique([r["work"] for r, v in zip(rows, mask, strict=True) if v], return_inverse=True)
        sampled = rng.multinomial(len(works), [1 / len(works)] * len(works), size=draws)
        for k, raw in scores.items():
            x = raw[mask]
            levels, g = np.unique(x, return_inverse=True)
            sizes = np.zeros((len(works), len(levels)))
            hits = np.zeros_like(sizes)
            np.add.at(sizes, (idx, g), 1)
            np.add.at(hits, (idx, g), [r["error"] for r, v in zip(rows, mask, strict=True) if v])
            n = sampled @ sizes
            take = np.clip((quota - (n.cumsum(1) - n)) / np.maximum(1, n), 0, 1)
            if not np.allclose((take * n).sum(1), quota):
                raise ValueError("Too few tokens for a bootstrap fold")
            values[k] += np.sum(take * (sampled @ hits), 1)
    return {k: interval(values["full"] - v) for k, v in values.items() if k != "full"}


def evaluate(rows, seed=None, *, save=None):
    folds = split(rows, seed)
    scores = ranks(rows) | {k: fit(rows, folds, keys) for k, keys in FEATURES.items()}
    y = np.array([r["error"] for r in rows])
    if seed is not None:
        return {k: float(stratified(s, folds, 67) @ y) for k, s in scores.items()}
    if save is not None:
        save(
            [
                dict(
                    id=r["id"],
                    work=r["work"],
                    word=r["word"],
                    fold=int(folds[i]),
                    **{k: float(v[i]) for k, v in scores.items()},
                )
                for i, r in enumerate(rows)
            ]
        )
    report = dict(
        n=len(rows),
        errors=int(y.sum()),
        budget=67,
        folds=[],
        scores={k: dict(ap=float(average_precision_score(y, -v))) for k, v in scores.items()},
        budgets={
            str(b): {k: count(rows, stratified(v, folds, b)) for k, v in scores.items()} for b in BUDGETS
        },
        pooled={k: count(rows, weights(v, 67)) for k, v in scores.items()},
    )
    for k in FEATURES:
        report["scores"][k]["brier"] = float(brier_score_loss(y, -scores[k]))
    for j, n in enumerate(quotas(folds, 67)):
        mask = folds == j
        report["folds"].append(
            dict(
                fold=j,
                words=int(mask.sum()),
                budget=int(n),
                errors=int(y[mask].sum()),
                works=sorted({r["work"] for r, m in zip(rows, mask, strict=True) if m}),
                hits={k: float(weights(v[mask], int(n)) @ y[mask]) for k, v in scores.items()},
            )
        )
    report["paired_full_minus"] = conditional(rows, scores, folds, 67)
    return report


def run(study):
    study.params.update(
        folds=5,
        features=FEATURES,
        regularization_C=0.1,
        model="standardized logistic regression",
        quota="largest remainder by number of tokens",
        budgets=BUDGETS,
        primary=67,
        split="largest file first",
        repeats=REPEATS,
        draws=5000,
    )
    words = records(study)
    study.rows("words", words)
    result = {}
    for name, pool in (("all", words), ("offered", [r for r in words if r["proposed"]])):
        info = evaluate(pool, save=lambda rows: study.rows(name + "-holdout", rows))
        repeats = [evaluate(pool, SEED + j) for j in range(REPEATS)]
        info["replicates"] = repeats
        info["repeat_summary"] = {}
        for k in repeats[0]:
            diff = [r["full"] - r[k] for r in repeats]
            info["repeat_summary"][k] = dict(
                mean=float(np.mean([r[k] for r in repeats])),
                full_wins=sum(d > 1e-8 for d in diff),
                full_losses=sum(d < -1e-8 for d in diff),
                full_delta=[min(diff), float(np.median(diff)), max(diff)],
            )
        result[name] = info
        baseline = info["budgets"]["67"]
        study.log(
            {name + "_" + k: v["error"] for k, v in baseline.items()},
            (
                f"При пяти блоках по произведениям и бюджете 67 среди {len(pool)} слов "
                f"логистическая регрессия в среднем находит {baseline['full']['error']:.2f} расхождений, "
                f"правило с альтернативой {baseline[PRIMARY]['error']:.2f}, приоритет альтернативы {baseline['alt_first']['error']:.2f}"
            ).replace(".", ",")
            + ".",
        )
    return result
