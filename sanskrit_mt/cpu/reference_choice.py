"""C4m. Rank usable outside references on other chapters before looking at a new verse."""

from collections import Counter

import numpy as np

from ..config import file_sha256, read_jsonl
from .common import SEED
from .paired import DRAWS, bounds, multiplicity, primary
from .reference_budget import CALIBRATION, PANEL, percent, selection, source


def load(study):
    original = source(study)
    matches, exclude = selection(original)
    expected = {(i, j) for i, j, _ in matches if not exclude[i]}
    path = study.base / "c4f" / "comparisons.jsonl"
    study.inputs["c4f-comparisons"] = file_sha256(path)
    rows = []
    for r in read_jsonl(path):
        i = r["pair"]
        if exclude[i]:
            continue
        a, b = r["target"], r["other"]
        if (
            (min(a, b), max(a, b)) not in expected
            or min(a, b) != i
            or original[a]["chapter"] != original[b]["chapter"]
        ):
            raise ValueError("Changed pair or chapter")
        rows.append(dict(**r, chapter=original[i]["chapter"]))
    if Counter(r["pair"] for r in rows) != Counter({i: 40 for i, j in expected}) or len(
        {(r["target"], r["good"], r["foil"]) for r in rows}
    ) != len(rows):
        raise ValueError("A pair must contain both directions and all 20 version pairs")
    return rows


def gaps(rows):
    x = np.full((len(rows), len(PANEL)), np.nan)
    for i, r in enumerate(rows):
        # The two candidate versions are unordered information at decision time.
        for j, k in enumerate(PANEL):
            if k not in (r["good"], r["foil"]):
                x[i, j] = r["margins"][k]
    if not (np.isfinite(x).sum(axis=1) == 3).all():
        raise ValueError("Expected three outside references per task")
    return x


def loss(a):
    return (a < 0).astype(float) + 0.5 * (a == 0)


def rank(x):
    obs = np.isfinite(x).sum(0)
    if np.any(obs == 0):
        raise ValueError("Missing version")
    rates = loss(x).sum(0) / obs
    return np.argsort(rates, kind="stable"), rates


def available(x, order):
    """Filter a previously chosen ranking by candidate IDs only."""
    a = x[:, order]
    left, right = np.nonzero(np.isfinite(a))
    return a[left, right].reshape(-1, 3), np.asarray(order)[right].reshape(-1, 3)


def outcomes(x, order):
    y, choices = available(x, order)
    return dict(
        first=loss(y[:, 0]),
        last=loss(y[:, -1]),
        random=loss(y).mean(1),
        first_two=loss(y[:, 0] + y[:, 1]),
        random_two=loss(y + np.roll(y, 1, axis=1)).mean(1),
    ), choices[:, 0]


def describe(x, order):
    rates, picks = outcomes(x, order)
    _, by_version = rank(x)
    cost = rates["first"] - rates["random"]
    return dict(
        n=len(x),
        rates={k: float(v.mean()) for k, v in rates.items()},
        errors={k: float(v.sum()) for k, v in rates.items()},
        fixes=float(np.maximum(-cost, 0).sum()),
        losses=float(np.maximum(cost, 0).sum()),
        by_version={
            v: dict(
                available=int(np.isfinite(x[:, i]).sum()),
                rate=float(by_version[i]),
                selected=int((picks == i).sum()),
                errors=float(rates["first"][picks == i].sum()),
            )
            for i, v in enumerate(PANEL)
        },
    )


def bootstrap(train, test, calibration, evaluation, draws=DRAWS):
    """Re-estimate reference rankings and independently resample the evaluation side."""
    rng = np.random.default_rng(SEED)
    c, dev = np.unique(calibration, return_inverse=True)
    t, idx = np.unique(evaluation, return_inverse=True)
    weights = multiplicity(len(c), draws, rng)
    eval_weights = multiplicity(len(t), draws, rng)
    active = np.zeros((len(c), len(PANEL)))
    errors = np.zeros_like(active)
    np.add.at(active, dev, np.isfinite(train))
    np.add.at(errors, dev, loss(train))
    ranks = np.argsort((weights @ errors) / (weights @ active), axis=1, kind="stable")
    unique, where, counts = np.unique(ranks, axis=0, return_inverse=True, return_counts=True)
    diff = np.empty(draws)
    n = eval_weights @ np.bincount(idx)
    for i, order in enumerate(unique):
        rates, _ = outcomes(test, order)
        table = np.bincount(idx, weights=rates["first"] - rates["random"])
        mask = where == i
        diff[mask] = (eval_weights[mask] @ table) / n[mask]
    fixed, _ = outcomes(test, rank(train)[0])
    shift = fixed["first"] - fixed["random"]
    fixed_draw = (eval_weights @ np.bincount(idx, weights=shift)) / n
    return dict(
        calibration=len(c),
        evaluation=len(t),
        delta=float(shift.mean()),
        **bounds(diff),
        fixed_rank=bounds(fixed_draw),
        unique_orders=len(unique),
        first={k: int((ranks[:, 0] == i).sum()) for i, k in enumerate(PANEL)},
        same_order=int(np.all(ranks == rank(train)[0], axis=1).sum()),
    )


def run(study):
    study.params.update(
        draws=DRAWS,
        calibration=CALIBRATION,
        versions=PANEL,
        metric="chrF2",
        priority="calibration errors asc, ID asc",
        cost="one outside version",
        ties="half",
    )
    rows = load(study)
    train = [r for r in rows if r["chapter"] in CALIBRATION]
    test = [r for r in rows if r["chapter"] not in CALIBRATION]
    if len(train) != 4400 or len(test) != 8160:
        raise ValueError("Unexpected clean C4f population")
    a, b = gaps(train), gaps(test)
    order, _ = rank(a)
    report = dict(
        order=[PANEL[i] for i in order], calibration=describe(a, order), evaluation=describe(b, order)
    )
    tags = np.array([r["chapter"] for r in test])
    report["matched"] = describe(b[[r["length"] and r["no_address"] for r in test]], order)
    rates, picks = outcomes(b, order)
    report["paired"] = {
        k: bootstrap(a, b, [r[k] for r in train], [r[k] for r in test]) for k in ("pair", "chapter")
    }
    report["omit_chapter"] = {
        str(int(ch)): float((rates["first"] - rates["random"])[tags != ch].mean()) for ch in np.unique(tags)
    }
    report["by_chapter"] = {
        str(int(ch)): dict(
            n=int((tags == ch).sum()), **{k: float(v[tags == ch].mean()) for k, v in rates.items()}
        )
        for ch in np.unique(tags)
    }
    study.rows(
        "choices",
        (
            {**r, "pick": PANEL[picks[i]], **{k: float(v[i]) for k, v in rates.items()}}
            for i, r in enumerate(test)
        ),
    )
    x = report["evaluation"]["rates"]
    report["primary"] = primary(
        x["random"], x["first"], report["paired"]["pair"], higher=False, unit="rate", scale=100
    )
    study.log(
        {
            "selected": x["first"],
            "random": x["random"],
            "delta": x["first"] - x["random"],
            "first_two": x["first_two"],
        },
        f"На 204 парах стихов один случайный внешний эталон даёт {percent(x['random'])} ошибок. "
        f"При выборе по главам 5–11 получено {percent(x['first'])}. "
        f"Порядок версий по калибровке {' → '.join(report['order'])}.",
    )
    return report
