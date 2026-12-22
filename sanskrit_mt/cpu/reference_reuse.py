"""Card 01, C4h. Buy a second translation per verse, then reuse it across checkpoints."""

import numpy as np

from ..config import file_sha256, read_jsonl
from .common import SEED, interval
from .reference_budget import percent
from .reference_transfer import STEPS, VERSIONS, decisions, error

QUOTA = 46


def priority(gap, different, weight):
    """Weighted reverse percentile (midrank); identical outputs get zero priority."""
    x = np.abs(gap)
    levels, group = np.unique(x[different], return_inverse=True)
    by_value = np.zeros((len(weight), len(levels)))
    np.add.at(by_value.T, group, weight[:, different].T)
    total = by_value.sum(1, keepdims=True)
    order = 1 - (by_value.cumsum(1) - by_value / 2) / np.maximum(total, 1)
    result = np.zeros(weight.shape)
    result[:, different] = order[:, group]
    return result


def quota(scores, weight, places):
    """Take a fixed count including replicated verses; integrate boundary ties."""
    if np.any(places < 1) or np.any(places > weight.sum(1)):
        raise ValueError("Invalid number of verses")
    order = np.argsort(-scores, axis=1)
    cumul = np.take_along_axis(weight, order, axis=1).cumsum(1)
    pos = np.argmax(cumul >= places[:, None], axis=1)
    cutoff = scores[np.arange(len(scores)), order[np.arange(len(scores)), pos]][:, None]
    better = scores > cutoff
    tied = scores == cutoff
    prob = (places - (weight * better).sum(1)) / (weight * tied).sum(1)
    result = better.astype(float) + tied * prob[:, None]
    if not np.allclose((result * weight).sum(1), places):
        raise ValueError("Quota exceeded")
    return result


def read(study):
    inputs = []
    expected = None
    for step in STEPS:
        path = study.base / "c4g" / f"gaps-{step}.jsonl"
        study.inputs[path.name] = file_sha256(path)
        rows = [r for r in read_jsonl(path) if r["clean"]]
        ids = [(r["i"], r["chapter"], r["verse"]) for r in rows]
        if len(ids) != 183 or len(set(ids)) != 183 or (expected is not None and ids != expected):
            raise ValueError("Changed aligned C4g sample")
        inputs.append(rows)
        expected = ids
    return inputs


def arrays(rows):
    n = len(rows[0])
    names = len(VERSIONS)
    gap = np.array([[[r["gaps"][k] for k in VERSIONS] for r in sample] for sample in rows])
    different = np.array([[not r["identical"] for r in sample] for sample in rows])
    by_id = {r["i"]: i for i, r in enumerate(rows[0])}
    # Each first version has four possible second versions. None enters the priority.
    totals = np.zeros((len(rows), names, n, 5))
    for j, sample in enumerate(rows):
        for d in decisions(sample):
            if d["target"] == 0:
                continue
            a, b = error(np.array([d["initial"], d["double"]]), np.repeat(d["target"], 2))
            totals[j, VERSIONS.index(d["first"]), by_id[d["i"]]] += (1, a, b, max(0, a - b), max(0, b - a))
    return gap, different, totals


def measure(data, weights, *, detail=False):
    gap, different, totals = data
    places = np.rint(weights.sum(1) * QUOTA / len(weights[0])).astype(int)
    rate = places / weights.sum(1)
    raw = {}
    for v, label in enumerate(VERSIONS):
        priorities = [priority(gap[j, :, v], different[j], weights) for j in range(len(STEPS))]
        for name, keys, indices in (
            ("shared", range(4), range(4)),
            ("early", [0, 1], [2, 3]),
            ("current", [2, 3], [2, 3]),
        ):
            score = sum(priorities[j] for j in keys) / len(keys)
            p = quota(score, weights, places)
            n, one, two, fix, loss = totals[list(indices), v].sum(0).T
            general = weights @ np.stack([n, one, two], axis=1)
            picked = (weights * p) @ np.stack([n, fix, loss], axis=1)
            counts = np.concatenate([general, picked], axis=1)
            raw.setdefault(name, {})[label] = counts

    def metrics(x):
        n, a, b, extra, fixed, loss = x.T
        return dict(
            n=n,
            one=a / n,
            two=b / n,
            random=(a + (b - a) * rate) / n,
            shared=(a - fixed + loss) / n,
            active=extra,
            fixed=fixed,
            loss=loss,
        )

    out = {}
    for k, states in raw.items():
        total = metrics(sum(states.values()))
        if detail:

            def single(vals):
                return {name: float(x[0]) for name, x in vals.items()}

            out[k] = {**single(total), "by_version": {s: single(metrics(x)) for s, x in states.items()}}
        else:
            out[k] = {f"vs_{v}": total["shared"] - total[v] for v in ("one", "random", "two")}
    if not detail:
        out["early"]["vs_current"] = out["early"]["vs_random"] - out["current"]["vs_random"]
    return out


def bootstrap(data, labels, draws=5000):
    keys, g = np.unique(labels, return_inverse=True)
    rng = np.random.default_rng(SEED)
    values = []
    for start in range(0, draws, 100):
        weight = rng.multinomial(len(keys), [1 / len(keys)] * len(keys), size=min(draws - start, 100))[:, g]
        values.append(measure(data, weight))
    return {
        k: {name: interval(np.concatenate([v[k][name] for v in values])) for name in matches}
        for k, matches in values[0].items()
    }


def run(study):
    study.params.update(
        steps=STEPS,
        panel=VERSIONS,
        quota=QUOTA,
        draws=5000,
        cost="per distinct verse",
        priority="mean reverse midrank if outputs differ",
    )
    rows = read(study)
    data = arrays(rows)
    n = len(rows[0])
    result = measure(data, np.ones((1, n)), detail=True)
    result["n"] = n
    result["verses"] = QUOTA
    result["intervals"] = {k: bootstrap(data, [r[k] for r in rows[0]]) for k in ("i", "chapter")}
    for label in ("shared", "early", "current"):
        r = result[label]
        study.metrics.update({label + "_" + v: r[v] for v in ("one", "two", "random", "shared")})
    main = result["shared"]
    study.notes.append(
        f"Для {QUOTA} из {n} стихов запросили вторую версию один раз на четыре сравнения. "
        f"Доля расхождений с тремя контрольными версиями {percent(main['shared'])}, "
        f"при случайной покупке {percent(main['random'])}. "
        f"При выборе по двум ранним шагам для двух поздних получили {percent(result['early']['shared'])}."
    )
    return result
