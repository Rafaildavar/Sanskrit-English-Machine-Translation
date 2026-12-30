"""Common uncertainty summaries for the ten contrasts registered in decision 0035."""

import numpy as np

from .common import SEED

DRAWS = 10000


def bounds(samples):
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite scalar contrasts")
    a, b, c, d = np.quantile(x, [0.0025, 0.025, 0.975, 0.9975]).tolist()
    return dict(draws=len(x), ci95=[b, c], ci995=[a, d])


def multiplicity(n, draws=DRAWS, rng=None):
    if n < 1:
        raise ValueError("Empty cluster sample")
    return (np.random.default_rng(SEED) if rng is None else rng).multinomial(n, [1 / n] * n, size=draws)


def contrast(diffs, labels, draws=DRAWS):
    """Resample whole clusters, keeping the original observation-level estimand."""
    d = np.asarray(diffs, float)
    if len(d) != len(labels) or not len(labels) or d.ndim != 1:
        raise ValueError("Need one cluster label per difference")
    unique, idx = np.unique(labels, return_inverse=True)
    wt = multiplicity(len(unique), draws)
    samples = (wt @ np.bincount(idx, weights=d)) / (wt @ np.bincount(idx))
    return dict(n=len(d), clusters=len(unique), delta=float(d.mean()), **bounds(samples))


def binary(after, before, labels, draws=DRAWS):
    if len(after) != len(before) or not all(v in (0, 1) for v in [*before, *after]):
        raise ValueError("Expected paired binary outcomes")
    d = np.asarray(after, int) - np.asarray(before, int)
    return dict(
        **contrast(d, labels, draws),
        before=int(sum(before)),
        after=int(sum(after)),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
    )


def primary(before, after, spread, *, higher, unit, scale=1):
    """Keep the original units. The multiplier is applied only by report readers."""
    if unit not in {"rate", "count"} or scale != (100 if unit == "rate" else 1):
        raise ValueError("Unexpected primary unit or display scale")
    if spread["draws"] != DRAWS or not np.isclose(after - before, spread["delta"], rtol=0, atol=1e-10):
        raise ValueError("Reported contrast and resampled estimand disagree")
    return dict(
        before=float(before),
        after=float(after),
        higher=higher,
        unit=unit,
        scale=scale,
        **{k: spread[k] for k in ("delta", "ci95", "ci995", "draws")},
    )
