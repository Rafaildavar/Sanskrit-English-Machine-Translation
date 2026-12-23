# Recompute the paired estimates without the model

The [replication study](cloud3-h3.md) compares four translation methods on the same 340 passages. The [group totals](cloud3-h3-family-totals.json) are sufficient to recompute the 24 main scores, 30 pairwise effects and six interactions. This includes the reported 97.5% intervals and the range from omitting each work family in turn.

The calculation needs Python and NumPy only. Use the root of the research branch as the working directory. We tested the example with Python 3.12.9 and NumPy 2.5.5. The second input is the [results file](cloud3-h3.json). Its estimates are used for checks only. The estimates themselves are rebuilt from the group totals. No network connection, model weights or text files from the corpus are required after checkout.

## What one observation represents

The independent sampling unit is a work family. Each list has 17 aligned positions, each representing **20 paired passages**. The first position refers to the same group in all four systems and all metrics. The ordering is essential for reproducing the seeded draws. No work names, example identifiers, translations or individual ratings are included.

| Key | Stored per work family |
|:--|:--|
| `n` | Number of passages, shared by every system |
| `bleurt`, `comet`, `metricx` | Sum of scores for those 20 passages in the original metric direction |
| `chrfpp` | Eight triples of counts, ordered by character n-grams of orders 1 to 6 and word n-grams of orders 1 and 2. Each triple contains hypothesis, reference and matching counts. The first 18 numbers suffice for chrF2. |
| `bleu` | Hypothesis length, reference length, four clipped matching counts and four total counts in order from unigrams to four-grams |

We use the same draw of 17 groups for every system. Summing counts before scoring matters. Averaging the BLEU or chrF scores of individual books would change the target quantity. The conversion below implements the selected SacreBLEU settings for this sample, including exponential smoothing for BLEU. The positive-count checks are specific to these pooled counts.

## Executable check

```python
import json
from pathlib import Path
import numpy as np

def load(stem):
    return json.loads(Path("history", "cloud3-" + stem + ".json").read_bytes())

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
```

A successful run checks all six metrics and prints the two primary contrasts, with a positive value denoting an improvement. The reduction in MetricX loss is positive when the candidate has a lower loss. The two primary criteria must hold on the same contrast. The remaining estimates provide context for those decisions.

## What a successful check establishes

This verifies the arithmetic from the group statistics through the reported decisions. It cannot verify the generations, the individual evaluator scores or the qualitative readings. Recalculating those requires access to the private inputs. The [protocol](cloud3-methods.md) describes the sampling, translation, scoring and qualitative checks. The [paired tables](cloud3-h3-effects.tsv) also include six additional comparisons against ranking or first-candidate controls outside this four-system example.
