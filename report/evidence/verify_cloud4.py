# Adapted from history/cloud4-reproduce.md in the project archive.
"""Reproduce H4 corpus scores and paired effects from anonymous group totals."""

import json
from pathlib import Path

import numpy as np


def score(stats, name, w, n):
    """Pool sufficient statistics before computing corpus scores."""
    key = "chrfpp" if name == "chrf" else name
    x = w @ np.asarray(stats[key])
    if name in ("bleurt", "comet", "metricx"):
        return x / (w @ n)
    if name == "bleu":
        out, ref, hits, den = x[:, 0], x[:, 1], x[:, 2:6], x[:, 6:]
        smooth = 0.5 ** np.cumsum(hits == 0, axis=1)
        p = np.where(hits > 0, hits, smooth) / np.maximum(1, den)
        bp = np.exp(np.minimum(0.0, 1 - ref / np.maximum(1, out)))
        return 100 * bp * p.prod(1) ** 0.25 * (hits.sum(1) > 0) * (den[:, 3] > 0)
    assert name in ("chrf", "chrfpp")
    x = x[:, : 18 if name == "chrf" else 24]
    hyp, ref, hits = x[:, 0::3], x[:, 1::3], x[:, 2::3]
    assert (hyp > 0).all() and (ref > 0).all()
    p, r = (hits / hyp).mean(1), (hits / ref).mean(1)
    return 500 * p * r / (4 * p + r)


def estimates(panel):
    """Use identical work-level draws for every comparison in a panel."""
    n = np.asarray(panel["n"])
    k = len(n)
    assert k > 1 and n.min() > 0
    draws = np.random.default_rng(42).multinomial(k, [1 / k] * k, size=10000)
    w = np.vstack([np.ones(k, int), 1 - np.eye(k, dtype=int), draws])

    def summary(v):
        assert np.isfinite(v).all()
        lo, hi = np.quantile(v[1 + k :], [0.0125, 0.9875])
        omit = v[1 : 1 + k]
        return [float(x) for x in (v[0], lo, hi, omit.min(), omit.max())]

    report = {}
    for m in panel["metrics"]:
        y = {a: score(s, m, w, n) for a, s in panel["totals"].items()}
        sign = -1 if m == "metricx" else 1
        effects = {
            a + "-" + b: summary(sign * (y[a] - y[b])) for a, b in panel["pairs"]
        }
        for key, (a, b, c, d) in panel.get("contrasts", {}).items():
            effects[key] = summary(sign * ((y[a] - y[b]) - (y[c] - y[d])))
        if m in ("bleurt", "comet", "metricx"):
            for a, p in panel["budget"].items():
                random = (1 - p) * y["nllb"] + p * y["direct"]
                effects[a + "-expected"] = summary(sign * (y[a] - random))
        report[m] = dict(scores={a: summary(v) for a, v in y.items()}, effects=effects)
    return report


def reproduce(folder):
    """Reconstruct every stored score, interval, and leave-one-group-out range."""
    obs = json.loads((folder / "cloud4-totals.json").read_bytes())
    paper = json.loads((folder / "cloud4-results.json").read_bytes())
    assert obs["draws"] == 10000 and obs["seed"] == 42
    expected = {"H2.1": (400, 20), "H3": (340, 17), "V400": (400, 12)}
    assert set(obs["panels"]) == set(expected) == set(paper["panels"])
    total = 0
    expected.update({"draft": (240, 20)})
    for name, p in (obs["panels"] | {"draft": obs["draft"]}).items():
        assert (sum(p["n"]), len(p["n"])) == expected[name]
        assert set(p["metrics"]) == {
            "bleurt",
            "comet",
            "metricx",
            "chrf",
            "chrfpp",
            "bleu",
        }
        got = estimates(p)
        trial = name == "draft"
        want = (paper["draft"] if trial else paper["panels"][name])["estimates"]
        assert set(got) == set(want)
        for m, r in got.items():
            for kind in ("scores", "effects"):
                assert r[kind].keys() == want[m][kind].keys()
                for key, values in r[kind].items():
                    np.testing.assert_allclose(
                        values, want[m][kind][key], atol=1e-8, rtol=0
                    )
                    total += 1
        for arm in ["edit", "direct"] if trial else ["direct"]:
            v = got["bleurt"]["scores"][arm]
            print(
                name,
                arm,
                f"BLEURT-20 {v[0]:.6f} [{v[1]:.6f}, {v[2]:.6f}]",
                "mean > 0.50",
                v[0] > 0.50,
            )
        if trial:
            print("Edit vs direct", got["bleurt"]["effects"]["edit-direct"][:3])
        else:
            assert got["bleurt"]["scores"]["direct"][0] > 0.50
    for name, p in obs["specificity"].items():
        got = estimates(p)["bleurt"]["effects"]
        check = paper["panels"][name]["diagnostics"]["control"]
        for key in ("nllb", "direct", "interaction"):
            r = check[key]
            np.testing.assert_allclose(
                got[key], [r["delta"], *r["ci975"], *r["leave"]], atol=1e-8, rtol=0
            )
            total += 1
    # A separate diagnostic uses the reference to bound choice within fixed lists.
    limits = paper["selection_limit"]["panels"]
    assert set(limits) == set(obs["selection_limit"]) == {"H2.1", "H3"}
    for name, p in obs["selection_limit"].items():
        cap = limits[name]
        assert sum(p["n"]) == cap["n"] == expected[name][0]
        got = estimates(p)["bleurt"]
        for kind in ("scores", "effects"):
            assert got[kind].keys() == cap["estimates"][kind].keys()
            for a, v in got[kind].items():
                np.testing.assert_allclose(
                    v, cap["estimates"][kind][a], atol=1e-8, rtol=0
                )
                total += 1
        for width, counts in p["possible"].items():
            assert sum(counts) == cap["possible"][width]
            wins = p["exceeds"][width]
            assert sum(wins) == cap["exceeds"][width]
            assert all(0 <= c <= n for c, n in zip(wins, p["n"], strict=True))
            assert all(0 <= c <= n for c, n in zip(counts, p["n"], strict=True))
            best = got["scores"]["max" + width][0]
            print(name, width, f"reference upper bound {best:.6f}")
    print(total, "estimates with intervals and omission ranges reproduced")


if __name__ == "__main__":
    reproduce(Path(__file__).resolve().parent)
