"""Card 01, C4k. Spend the same 25 extra references per 100 decisions in two stages."""

from itertools import permutations

import numpy as np

from ..config import file_sha256, read_jsonl
from .common import SEED, interval
from .reference_budget import percent
from .references import VERSIONS

PLANS = {"flat": (25, 0), "staged": (20, 5), "deeper": (15, 10)}


def verses(rows, metric):
    for row in rows:
        rest = [v[metric] for k, v in row["margins"].items() if k != row["foil"]]
        if len(rest) != 3:
            raise ValueError("Both candidate versions must be excluded")
        for a, b, c in permutations(rest):
            yield row["pair"], row["chapter"], a, b, c, 1.0


def machines(rows):
    for row in rows:
        if row["identical"] or not row["clean"]:
            continue
        scores = row["gaps"]
        if scores.keys() != set(VERSIONS) or len(scores) != 5:
            raise ValueError("Five distinct references required")
        for a, b, c in permutations(VERSIONS, 3):
            # Two references stay outside every possible request for this decision.
            held = [scores[k] for k in VERSIONS if k not in (a, b, c)]
            yield row["i"], row["chapter"], scores[a], scores[b], scores[c], sum(held) / 2


def spend(priority, mass, budget):
    """Allocate divisible mass from lowest rank, sharing boundary ties proportionally."""
    if budget < 0 or budget > mass.sum() + 1e-8 or (mass < 0).any():
        raise ValueError("Overspend or invalid population")
    sizes = np.bincount(priority, weights=mass)
    before = sizes.cumsum() - sizes
    portions = np.clip((budget - before) / np.where(sizes > 0, sizes, 1), 0, 1)
    return mass * portions[priority]


class Comparison:
    def __init__(self, rows):
        data = np.asarray(list(rows), dtype=float)
        if data.ndim != 2 or data.shape[1] != 6 or not np.isfinite(data).all():
            raise ValueError("Expected finite scores and cluster keys")
        unit, chapter, a, b, c, target = data.T
        self.labels = {"unit": unit, "chapter": chapter}
        self.valid = (target != 0).astype(float)
        # Ranks use the first reference only, then the first two, never a held direction.
        self.first = np.unique(abs(a), return_inverse=True)[1]
        self.second = np.unique(abs(a + b), return_inverse=True)[1]

        def miss(x):
            return ((np.sign(x) != np.sign(target)).astype(float) - 0.5 * (x == 0)) * self.valid

        self.one, self.two, self.three = map(miss, (a, a + b, a + b + c))
        self.diff2, self.diff3 = self.two - self.one, self.three - self.two

    def requests(self, copies, plan):
        b, c = PLANS[plan]
        n = copies.sum()
        second = spend(self.first, copies, b * n / 100)
        third = spend(self.second, second, c * n / 100) if c else np.zeros_like(second)
        return second, third

    def report(self):
        copies = np.ones_like(self.one)
        n = len(copies)
        valid = int(self.valid.sum())
        fixed = {
            name: float(v.sum() / valid)
            for name, v in zip(("one", "two", "three"), (self.one, self.two, self.three), strict=True)
        }
        policies = {}
        for plan, (b, c) in PLANS.items():
            s, t = self.requests(copies, plan)
            if not np.all((s <= copies) & (t <= s)) or not np.allclose(
                [s.sum(), t.sum()], [b * n / 100, c * n / 100]
            ):
                raise ValueError("Incorrect cost or missing second reference")
            loss = self.one + s * self.diff2 + t * self.diff3
            policies[plan] = dict(
                second=float(s.sum()),
                third=float(t.sum()),
                spent=float(s.sum() + t.sum()),
                target_tie_cost=float((s + t) @ (1 - self.valid)),
                errors=float(loss.sum()),
                rate=float(loss.sum() / valid),
                random=float((self.one + (b * self.diff2 + c * self.diff3) / 100).sum() / valid),
                fixed2=float(s @ np.maximum(-self.diff2, 0)),
                introduced2=float(s @ np.maximum(self.diff2, 0)),
                fixed3=float(t @ np.maximum(-self.diff3, 0)),
                introduced3=float(t @ np.maximum(self.diff3, 0)),
            )
        return dict(decisions=n, n=valid, target_ties=n - valid, fixed=fixed, policies=policies)

    def changes(self, copies):
        valid = copies @ self.valid
        if not valid:
            raise ValueError("No direction in this sample")
        s, t = self.requests(copies, "staged")
        u, _ = self.requests(copies, "flat")
        effect = s @ self.diff2 + t @ self.diff3
        return (
            np.array(
                [
                    effect - u @ self.diff2,
                    effect - copies @ (0.2 * self.diff2 + 0.05 * self.diff3),
                    effect - copies @ self.diff2,
                    effect,
                ]
            )
            / valid
        )

    def bootstrap(self, key, draws):
        groups, idx = np.unique(self.labels[key], return_inverse=True)
        rng = np.random.default_rng(SEED)
        sample = rng.multinomial(len(groups), [1 / len(groups)] * len(groups), size=draws)
        obs = self.changes(np.ones_like(self.valid))
        lo, hi = interval([self.changes(row[idx].astype(float)) for row in sample])
        names = ("flat", "random", "always_two", "one")
        return {
            "clusters": len(groups),
            "draws": draws,
            "staged_minus": {k: dict(delta=float(obs[i]), ci95=[lo[i], hi[i]]) for i, k in enumerate(names)},
        }

    def evaluate(self, draws=5000):
        report = self.report()
        report["paired"] = {k: self.bootstrap(k, draws) for k in self.labels}
        h = self.labels["chapter"]
        report["omit_chapter"] = {
            str(int(ch)): float(self.changes((h != ch).astype(float))[0]) for ch in np.unique(h)
        }
        return report


def run(study):
    def prior(code, stem):
        path = study.base / code / (stem + ".jsonl")
        study.inputs[code + "-" + stem] = file_sha256(path)
        return list(read_jsonl(path))

    study.params.update(
        plans=PLANS,
        primary="chrf, 20+5 vs 25+0",
        extras_per_100=25,
        ties="half, held ties excluded after spend",
        draws=5000,
        step=384,
    )
    rows = prior("c4i", "contrasts")
    steps = prior("c4g", "gaps-384")
    panels = {"chrf": verses(rows, "chrf"), "chrfpp": verses(rows, "chrfpp"), "e1_e2": machines(steps)}
    results = {}
    for name, panel in panels.items():
        comp = Comparison(panel)
        if len(comp.valid) != (9420 if name == "e1_e2" else 48960):
            raise ValueError("Unexpected C4g or C4i coverage")
        r = comp.evaluate()
        results[name] = r
        flat, staged = (r["policies"][k]["rate"] for k in ("flat", "staged"))
        label = {
            "chrf": "Стихи, chrF2",
            "chrfpp": "Стихи, chrF++",
            "e1_e2": "E1 и E2, два контрольных эталона",
        }[name]
        study.log(
            {name + "_flat": flat, name + "_staged": staged, name + "_delta": staged - flat},
            f"{label}. На 100 сравнений добавляем 25 эталонов. Доля расхождений при 25 вторых {percent(flat)}, "
            f"при 20 вторых и 5 третьих {percent(staged)}.",
        )
    return results
