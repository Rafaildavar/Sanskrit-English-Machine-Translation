"""Card 03, C6k. Refit and compare review rankings within identical work blocks."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..config import file_sha256, read_jsonl
from .common import SEED, interval
from .review_empty import records, weights
from .review_fit import FEATURES, REPEATS, quotas, split
from .review_refit import DRAWS, resample_blocks
from .review_reserve import OUTCOMES, quota, reserve, rules

METHODS = ("ordinary", "priority", "protected", "full", "reserved_fit")
CHECKS = (
    ("full", "ordinary"),
    ("full", "protected"),
    ("reserved_fit", "protected"),
    ("protected", "priority"),
)


def policies(offered, base, urgent, fitted, budget):
    q = int(quota(int((~offered).sum()), len(offered), budget))
    return q, np.stack(
        [
            weights(base, budget),
            weights(urgent, budget),
            reserve(urgent, offered, budget, q),
            weights(fitted, budget),
            reserve(fitted, offered, budget, q),
        ]
    )


class Review:
    def __init__(self, rows):
        self.rows = rows
        self.work = np.array([r["work"] for r in rows])
        self.x = np.array([[r[k] for k in FEATURES["full"]] for r in rows], float)
        self.y = np.array([[r[k] for k in OUTCOMES] for r in rows], int)
        self.offered, self.base, self.urgent = rules(rows)

    def evaluate(self, blocks, limits):
        totals = np.zeros((len(METHODS), len(OUTCOMES)))
        reserved = []
        for j, valid in enumerate(blocks):
            train = np.concatenate([v for i, v in enumerate(blocks) if i != j])
            if not set(self.work[train]).isdisjoint(self.work[valid]):
                raise ValueError("A work was used for both training and scoring")
            scaler = StandardScaler().fit(self.x[train])
            model = LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs")
            model.fit(scaler.transform(self.x[train]), self.y[train, 0])
            risk = model.predict_proba(scaler.transform(self.x[valid]))[:, 1]
            q, selection = policies(
                self.offered[valid], self.base[valid], self.urgent[valid], -risk, int(limits[j])
            )
            if not np.allclose(selection.sum(1), limits[j]):
                raise ValueError("Unequal fold budgets")
            totals += selection @ self.y[valid]
            reserved.append(q)
        return totals, reserved

    def summary(self, budget, folds=None):
        if folds is None:
            folds = split(self.rows)
        limits = quotas(folds, budget)
        blocks = [np.flatnonzero(folds == j) for j in range(len(limits))]
        totals, reserved = self.evaluate(blocks, limits)
        return dict(
            n=len(self.rows),
            budget=budget,
            limits=limits.tolist(),
            reserved=reserved,
            methods={
                k: dict(zip(OUTCOMES, vals.tolist(), strict=True))
                for k, vals in zip(METHODS, totals, strict=True)
            },
        )

    def paired(self, study):
        path = study.base / "c6g" / "refits.jsonl"
        study.inputs["c6g-refits"] = file_sha256(path)
        prior = list(read_jsonl(path))
        folds = split(self.rows)
        limits = quotas(folds, 67)
        rng = np.random.default_rng(SEED)
        draws = []
        ancillary = []
        if len(prior) != DRAWS:
            raise ValueError("Wrong number of C6g draws")
        for i, rec in enumerate(prior):
            blocks = resample_blocks(folds, self.work, rng)
            scores, reserve_counts = self.evaluate(blocks, limits)
            n = sum(len(v) for v in blocks)
            if (
                i != rec["replicate"]
                or n != rec["n"]
                or not np.allclose(scores[[3, 0], 0], [rec["full"], rec["rule"]], rtol=0, atol=1e-8)
            ):
                raise ValueError(f"Different draw from C6g at replicate {i}")
            draws.append(scores)
            ancillary.append(dict(replicate=i, n=n, empty=sum(reserve_counts), totals=scores.tolist()))
            if (i + 1) % 500 == 0:
                print("Verified against C6g", i + 1, flush=True)
        study.rows("paired", ancillary)
        scores = np.array(draws)
        diffs = {}
        for a, b in CHECKS:
            delta = scores[:, METHODS.index(a)] - scores[:, METHODS.index(b)]
            diffs[a + "_minus_" + b] = {}
            for k, values in zip(OUTCOMES, delta.T, strict=True):
                diffs[a + "_minus_" + b][k] = dict(
                    ci95=interval(values),
                    mean=float(values.mean()),
                    wins=int((values > 1e-8).sum()),
                    ties=int((abs(values) <= 1e-8).sum()),
                    losses=int((values < -1e-8).sum()),
                )
        return dict(
            draws=len(prior),
            models=5 * len(prior),
            verified=len(draws),
            empty_ci=interval([r["empty"] for r in ancillary]),
            differences=diffs,
        )


def run(study):
    study.params.update(
        folds=5,
        features=FEATURES["full"],
        budgets=(67, 139),
        primary="C6e vs C6j, matched folds",
        repeats=REPEATS,
        draws=DRAWS,
        methods=METHODS,
        outcomes=OUTCOMES,
    )
    rows = records(study)
    d = Review(rows)
    folds = split(rows)
    omit = {r["id"] for r in rows if r["conflict"]}
    keep = np.array([r["id"] not in omit for r in rows])
    filtered = Review([r for r in rows if r["id"] not in omit])
    repeats = [d.summary(67, split(rows, SEED + j)) for j in range(REPEATS)]
    means = {k: {v: float(np.mean([r["methods"][k][v] for r in repeats])) for v in OUTCOMES} for k in METHODS}
    result = dict(
        all={str(b): d.summary(b, folds) for b in (67, 139)},
        without={str(b): filtered.summary(b, folds[keep]) for b in (67, 139)},
        repeats=repeats,
        means=means,
        refits=d.paired(study),
    )
    primary = result["all"]["67"]["methods"]
    a, b = (primary[k]["error"] for k in ("full", "protected"))
    lo, hi = result["refits"]["differences"]["full_minus_protected"]["error"]["ci95"]
    study.log(
        {k: v["error"] for k, v in primary.items()} | dict(delta=a - b, lower=lo, upper=hi),
        (
            f"На одних пяти блоках за 67 проверок регрессия нашла {a:.0f} расхождений, "
            f"правило с резервом в среднем {b:.2f}"
        ).replace(".", ",")
        + ". "
        + (f"Разница после 5 000 пересборок с обучением имеет 95%-й интервал [{lo:+.2f}, {hi:+.2f}]").replace(
            ".", ","
        )
        + ".",
    )
    return result
