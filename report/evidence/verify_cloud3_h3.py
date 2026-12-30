# Adapted from history/cloud3-h3-reproduce.md in the project archive.
import json
from pathlib import Path
import numpy as np

def load(stem):
    return json.loads(Path(__file__).with_name("cloud3-" + stem + ".json").read_bytes())

obs, paper = load("h3-family-totals"), load("h3")
n = np.array(obs["n"])
k = len(n)
assert k == 17 and np.all(n == 20) and n.sum() == paper["n"]
assert obs["draws"] == paper["draws"] == 10000
assert obs["seed"] == paper["seed"] == 42
rng = np.random.default_rng(obs["seed"])
sample = rng.multinomial(k, [1 / k] * k, size=obs["draws"])
# Original panel, the 17 omissions, then the 10,000 paired draws.
weights = np.vstack([np.ones(k, int), 1 - np.eye(k, dtype=int), sample])

def score(s, name):
    if name in ("bleurt", "comet", "metricx"):
        return (weights @ s[name]) / (weights @ n)
    if name == "bleu":
        x = weights @ s["bleu"]
        length, ref = x[:, 0], x[:, 1]
        hits, totals = x[:, 2:6], x[:, 6:]
        assert (length > 0).all() and (totals > 0).all()
        smooth = 0.5 ** np.cumsum(hits == 0, axis=1)
        p = np.where(hits > 0, hits, smooth) / totals
        penalty = np.exp(np.minimum(0, 1 - ref / length))
        return 100 * penalty * p.prod(1) ** 0.25 * (hits.sum(1) > 0)
    width = 18 if name == "chrf" else 24
    x = weights @ np.asarray(s["chrfpp"])[:, :width]
    hyp, ref, common = x[:, 0::3], x[:, 1::3], x[:, 2::3]
    assert (hyp > 0).all() and (ref > 0).all()
    p, r = (common / hyp).mean(1), (common / ref).mean(1)
    return 500 * p * r / (4 * p + r)

def check(diff, reported):
    lo, hi = np.quantile(diff[1 + k:], [0.0125, 0.9875])
    omit = diff[1:1 + k]
    got = [diff[0], lo, hi, omit.min(), omit.max()]
    want = [reported["delta"], *reported["ci975"],
            reported["leave_min"], reported["leave_max"]]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-8)
    return lo

pairs = [p for p in paper["comparisons"] if p["role"] != "diagnostic"]
assert len(pairs) == 5
support = {p["candidate"]: [] for p in pairs if p["role"] == "primary"}
for name in ("comet", "metricx", "bleurt", "chrf", "chrfpp", "bleu"):
    y = {a: score(s, name) for a, s in obs["totals"].items()}
    for a in y:
        reported = paper["systems"][a]["metrics"][name]
        np.testing.assert_allclose(y[a][0], reported, rtol=0, atol=1e-8)
    sign = -1 if name == "metricx" else 1
    for p in pairs:
        a, b = p["control"], p["candidate"]
        change = sign * (y[b] - y[a])
        lo = check(change, p["metrics"][name])
        if p["role"] == "primary" and name in ("comet", "metricx"):
            support[b].append(lo > 0)
            print(a, "to", b, name, round(float(change[0]), 6))
    interaction = (y["B2"] - y["B3"]) - (y["A2"] - y["A3"])
    check(sign * interaction, paper["interaction"][name])

for p in pairs:
    if p["role"] == "primary":
        b = p["candidate"]
        assert len(support[b]) == 2
        passed = all(support[b])
        assert passed == (p["status"] == "joint_improvement")
        print(b, "meets both criteria" if passed else "joint gain unconfirmed")
