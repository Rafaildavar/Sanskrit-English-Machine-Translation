"""C3e. Exhaustive ordering and work-held-out calibration of the C3c cascade."""

from itertools import permutations

import numpy as np
from sacrebleu.metrics import CHRF

from .common import groups
from .postprocess import cascade, collapse, repetition
from .routing import paired_work_chrf, score, statistics

ORDER = [(s, k) for k in (384, 512, 256, 128) for s in ("e1", "e2")]
THRESHOLDS = (0, 0.05, 0.10, 0.20)
POLICIES = ("fixed", "tune_threshold", "tune_order", "joint", "budgeted")


def corpus_scores(counts):
    """Vectorized SacreBLEU chrF2 on rows of 6 x (hypothesis, reference, matches)."""
    h, r, m = np.moveaxis(counts.reshape(len(counts), 6, 3), -1, 0)
    ok = (h > 0) & (r > 0)
    n = np.maximum(1, ok.sum(axis=1))
    p = (m / np.maximum(h, 1) * ok).sum(axis=1) / n
    q = (m / np.maximum(r, 1) * ok).sum(axis=1) / n
    return np.divide(500 * p * q, 4 * p + q, out=np.zeros(len(p)), where=p + q > 0)


def totals(risks, matrices, threshold, orders):
    """Evaluate every ordering without allocating a dense permutation-by-input table.

    A row belongs to the first qualifying candidate. If none qualify, assign
    it to the first minimum instead and charge the full number of candidates.
    Group rows by the bit mask of possible winners. Sum over submasks of the
    remaining candidates to exclude every row already served by the prefix.
    """
    k, n = risks.shape
    if not 1 <= k <= 8 or matrices.shape != (k, n, 18) or orders.shape[1] != k:
        raise ValueError("Check risk, order and chrF dimensions")
    eligible = risks <= threshold + 1e-14
    early = eligible.any(axis=0)
    winners = np.where(early, eligible, risks == risks.min(axis=0))
    masks = (1 << np.arange(k)) @ winners
    lookup = np.zeros((1 << k, k, 19), dtype=np.int64)
    for j in range(k):
        take = winners[j]
        np.add.at(lookup[:, j, :-1], masks[take], matrices[j, take])
        np.add.at(lookup[:, j, -1], masks[take], early[take])
    for bit in range(k):
        blocks = lookup.reshape(-1, 2, 1 << bit, k, 19)
        blocks[:, 1] += blocks[:, 0]
    available = np.full(len(orders), (1 << k) - 1)
    result = np.zeros((len(orders), 18), dtype=np.int64)
    calls = np.full(len(orders), k * int((~early).sum()))
    for position, col in enumerate(orders.T, 1):
        chosen = lookup[available, col]
        result += chosen[:, :-1]
        calls += position * chosen[:, -1]
        available ^= 1 << col
    if np.any(available) or np.any(calls < n) or np.any(calls > n * k):
        raise ValueError("Unexpected permutation or query count")
    return result, calls


def select(scores, costs):
    """Maximize quality, then minimize calls, threshold and permutation index."""
    fixed = len(scores) - 1, 0
    candidate = np.ones_like(scores, dtype=bool)

    def best(mask):
        mask = mask & (scores == np.max(scores[mask]))
        mask &= costs == np.min(costs[mask])
        return tuple(int(i) for i in np.unravel_index(mask.argmax(), mask.shape))

    return {
        "fixed": fixed,
        "tune_threshold": best(candidate & (np.arange(scores.shape[1]) == 0)),
        "tune_order": best(candidate & (np.arange(len(scores))[:, None] == fixed[0])),
        "joint": best(candidate),
        "budgeted": best(costs <= costs[fixed]),
    }


def folds(rows):
    by_work = groups([r["work"] for r in rows])
    for book, ids in by_work.items():
        seen = {rows[i]["deva"] for i in ids}
        excluded = [i for i, r in enumerate(rows) if r["deva"] in seen]
        if len(excluded) == len(rows):
            raise ValueError("Need calibration inputs outside each held-out work")
        yield book, ids, excluded


def distribution(values):
    return dict(
        zip(("min", "p05", "median", "p95", "max"), np.quantile(values, [0, 0.05, 0.5, 0.95, 1]).tolist())
    )


def grid(rows, risks, matrices, orders):
    splits = list(folds(rows))
    shape = len(THRESHOLDS), len(splits) + 1, len(orders)
    scores, costs = np.empty(shape), np.empty(shape, dtype=np.int64)
    for t, threshold in enumerate(THRESHOLDS):
        print(f"Checking {len(orders)} orders at {threshold:.0%}", flush=True)
        sums, calls = totals(risks, matrices, threshold, orders)
        scores[t, 0], costs[t, 0] = corpus_scores(sums), calls
        for f, (_, _, exclude) in enumerate(splits, 1):
            # Integer counts are additive. Subtract held-out works and duplicated
            # inputs before applying the nonlinear score, including for tuning.
            left, omitted = totals(risks[:, exclude], matrices[:, exclude], threshold, orders)
            scores[t, f], costs[t, f] = corpus_scores(sums - left), calls - omitted
    return splits, scores, costs


def run(study):
    orders = np.array(list(permutations(range(len(ORDER)))), dtype=np.int64)
    study.params.update(
        order=ORDER,
        thresholds=THRESHOLDS,
        permutations=len(orders),
        draws=2000,
        split="hold out whole file and remove matching Devanagari inputs from calibration",
        tie_break="fewer calls, lower threshold, lexical permutation of C3c indices",
    )
    rows = study.validation
    files = [study.predictions(s, k) for s, k in ORDER]
    labels = [r["work"] for r in rows]
    refs = [r["en"] for r in rows]
    risks = np.array([list(map(repetition, texts)) for texts in files])
    matrices = np.stack([statistics(list(map(collapse, texts)), refs) for texts in files])
    splits, scores, costs = grid(rows, risks, matrices, orders)
    n = len(rows)
    names = [f"{s}_{k}" for s, k in ORDER]

    def specification(t, idx, fold=0):
        return {
            "threshold": THRESHOLDS[t],
            "order": [names[i] for i in orders[idx]],
            "chrf": float(scores[t, fold, idx]),
            "calls": int(costs[t, fold, idx]),
        }

    overall = select(scores[:, 0], costs[:, 0])
    diff = scores[-1, 0] - scores[0, 0]
    summary = {
        "n": n,
        "permutations": len(orders),
        "p20_minus_p0": {
            "delta": distribution(diff),
            "positive": int(np.sum(diff > 1e-10)),
            "negative": int(np.sum(diff < -1e-10)),
            "tied": int(np.sum(np.abs(diff) <= 1e-10)),
            "saved_calls": distribution(costs[0, 0] - costs[-1, 0]),
            "by_first": {name: distribution(diff[orders[:, 0] == j]) for j, name in enumerate(names)},
        },
        "thresholds": {},
        "in_sample_best": specification(*overall["joint"]),
        "folds": {},
        "held_out": {},
    }

    def replay(ids, t, idx):
        chosen, calls = [], 0
        order = orders[idx]
        for i in ids:
            _, j, count = cascade((files[c][i] for c in order), THRESHOLDS[t])
            chosen.append(int(order[j]))
            calls += count
        return chosen, calls

    def verify(ids, t, idx, fold):
        chosen, calls = replay(ids, t, idx)
        value = score(matrices[chosen, ids])
        if calls != costs[t, fold, idx] or abs(value - scores[t, fold, idx]) > 1e-10:
            raise ValueError("Permutation table disagrees with direct cascade")

    for t, threshold in enumerate(THRESHOLDS):
        quality = scores[t, 0]
        summary["thresholds"][str(round(100 * threshold))] = {
            "original": specification(t, 0),
            "chrf": distribution(quality),
            "calls": distribution(costs[t, 0]),
            "better_than_original": int((quality > quality[0] + 1e-10).sum()),
            "by_first": {name: distribution(quality[orders[:, 0] == j]) for j, name in enumerate(names)},
        }
        for j in {0, len(orders) - 1, int(quality.argmax()), int(quality.argmin())}:
            verify(list(range(n)), t, j, 0)

    detail = [{"id": r["id"], "work": r["work"]} for r in rows]
    for f, (book, ids, excluded) in enumerate(splits, 1):
        fit = sorted(set(range(n)).difference(excluded))
        variants = select(scores[:, f], costs[:, f])
        report = {"fit_n": len(fit), "held_out_n": len(ids), "excluded_extra": len(excluded) - len(ids)}
        cache = {}
        for label, (t, idx) in variants.items():
            if (t, idx) not in cache:
                verify(fit, t, idx, f)
                cache[t, idx] = replay(ids, t, idx)
            chosen, calls = cache[t, idx]
            report[label] = {
                "calibration": specification(t, idx, f),
                "chrf": score(matrices[chosen, ids]),
                "calls": calls,
            }
            for i, j in zip(ids, chosen, strict=True):
                detail[i][label] = j
        summary["folds"][book] = report
    study.rows("choices", detail)
    metric = CHRF()

    def sentence(table):
        return np.array([metric._compute_score_from_stats(row).score for row in table])

    def selected(label):
        return matrices[[r[label] for r in detail], np.arange(n)]

    base = selected("fixed")
    baseline = sentence(base)
    for label in POLICIES:
        table = selected(label)
        steps = sentence(table) - baseline
        result = {
            "chrf": score(table),
            "calls": sum(b[label]["calls"] for b in summary["folds"].values()),
            "vs_fixed": paired_work_chrf(base, table, labels),
            "wins": int(np.sum(steps > 1e-10)),
            "losses": int(np.sum(steps < -1e-10)),
            "changed_selections": sum(r[label] != r["fixed"] for r in detail),
            "works_improved": sum(
                b[label]["chrf"] > b["fixed"]["chrf"] + 1e-10 for b in summary["folds"].values()
            ),
        }
        summary["held_out"][label] = result
        study.metrics[label + "_chrf"] = result["chrf"]
        study.metrics[label + "_calls"] = result["calls"]
    joint = summary["held_out"]["joint"]
    study.notes.append(
        f"При переходе с 0% к 20% выиграли {summary['p20_minus_p0']['positive']} из {len(orders)} "
        f"порядков. При выборе порядка и порога по другим произведениям получили {joint['chrf']:.4f} chrF2, "
        f"разница с C3c {joint['vs_fixed']['delta']:+.4f} на {n} строках при {joint['calls']} запросах."
    )
    return summary
