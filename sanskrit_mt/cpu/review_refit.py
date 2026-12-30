"""Card 03, C6g. Refit preprocessing and review risk on bootstrap work samples."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .common import SEED, interval
from .review_empty import PRIMARY, ranks, records, weights
from .review_fit import FEATURES, STRUCTURAL, fit, quotas, split, stratified

DRAWS = 5000


def resample_blocks(folds, works, rng):
    parts = []
    for j in np.unique(folds):
        idx = np.flatnonzero(folds == j)
        keys = np.unique(works[idx])
        sample = rng.choice(keys, size=len(keys), replace=True)
        parts.append(np.concatenate([idx[works[idx] == k] for k in sample]))
    return parts


def comparison(blocks, limits, x, y, rule):
    """Replicate each file's words literally, preserving its original fold."""
    total = np.zeros(3)
    for j, valid in enumerate(blocks):
        train = np.concatenate([v for i, v in enumerate(blocks) if i != j])
        if len(valid) < limits[j]:
            raise ValueError("Insufficient words for a fold quota")
        scaler = StandardScaler().fit(x[train])
        model = LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs")
        model.fit(scaler.transform(x[train]), y[train])
        risk = model.predict_proba(scaler.transform(x[valid]))[:, 1]
        baseline = weights(rule[valid], limits[j])
        chosen = weights(-risk, limits[j])
        total += np.array([chosen @ y[valid], baseline @ y[valid], len(valid)])
    return total


def refit(rows, folds, study):
    rng = np.random.default_rng(SEED)
    keys = FEATURES["full"]
    x = np.array([[r[k] for k in keys] for r in rows], float)
    y = np.array([r["error"] for r in rows], int)
    work = np.array([r["work"] for r in rows])
    rule = ranks(rows)[PRIMARY]
    limits = quotas(folds, 67)
    point = comparison([np.flatnonzero(folds == j) for j in range(len(limits))], limits, x, y, rule)
    out = []
    for i in range(DRAWS):
        out.append(comparison(resample_blocks(folds, work, rng), limits, x, y, rule))
        if (i + 1) % 500 == 0:
            print("Work bootstrap", i + 1, flush=True)
    full, base, n = np.array(out).T
    diff = full - base
    study.rows(
        "refits",
        (
            {"replicate": i, "full": float(a), "rule": float(b), "n": int(size)}
            for i, (a, b, size) in enumerate(out)
        ),
    )
    return dict(
        n=int(point[2]),
        full=float(point[0]),
        rule=float(point[1]),
        delta=float(point[0] - point[1]),
        ci95=interval(diff),
        median=float(np.median(diff)),
        mean=float(np.mean(diff)),
        full_range=interval(full),
        rule_range=interval(base),
        sample_size=interval(n),
        wins=int(sum(diff > 1e-8)),
        losses=int(sum(diff < -1e-8)),
        ties=int(sum(np.abs(diff) <= 1e-8)),
    )


def sensitivity(rows, folds, keys=FEATURES["full"]):
    y = np.array([r["error"] for r in rows])
    estimated = fit(rows, folds, keys)
    rule = ranks(rows)[PRIMARY]
    full = float(stratified(estimated, folds, 67) @ y)
    base = float(stratified(rule, folds, 67) @ y)
    return dict(n=len(rows), full=full, rule=base, delta=full - base)


def run(study):
    study.params.update(
        folds=5,
        features=FEATURES["full"],
        budget=67,
        draws=DRAWS,
        scheme="resample complete files inside original folds, refit StandardScaler + logistic C=0.1",
    )
    rows = records(study)
    folds = split(rows)
    core = refit(rows, folds, study)
    whole = sensitivity(rows, folds)
    if any(not np.isclose(v, core[k]) for k, v in whole.items()):
        raise ValueError("Out-of-fold point estimate differs from C6e")
    omit = {}
    for file in sorted({r["work"] for r in rows}):
        keep = np.array([r["work"] != file for r in rows])
        sample = [r for r, use in zip(rows, keep, strict=True) if use]
        omit[file] = sensitivity(sample, folds[keep])
    drop = {
        k: sensitivity(rows, folds, [v for v in FEATURES["full"] if k != v]) for k in (*STRUCTURAL, "conf")
    }
    lo, hi = core["ci95"]
    study.log(
        {"delta": core["delta"], "lower": lo, "upper": hi, "wins": core["wins"], "draws": DRAWS},
        f"За 67 проверок модель нашла {core['full']:.0f} расхождений. "
        + (
            f"Разница к правилу {core['delta']:+.2f}, при повторном обучении "
            f"95%-й интервал [{lo:+.2f}, {hi:+.2f}]"
        ).replace(".", ",")
        + ".",
    )
    return dict(refit=core, leave_one_out=omit, remove_feature=drop)
