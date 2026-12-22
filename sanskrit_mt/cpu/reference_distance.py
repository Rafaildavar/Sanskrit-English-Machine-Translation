"""C4n. Normalize a first-reference gap by the distance between two real candidates."""

import numpy as np
from sacrebleu.metrics import CHRF

from ..config import file_sha256, read_jsonl
from .paired import DRAWS, bounds, multiplicity, primary
from .reference_budget import percent
from .reference_stages import spend
from .reference_transfer import STEPS, decisions, error


def separation(metric, a, b):
    if a == b:
        return 0.0
    distance = 100 - (metric.sentence_score(a, [b]).score + metric.sentence_score(b, [a]).score) / 2
    return 0.0 if abs(distance) < 1e-10 else distance


def ranks(initial, distance):
    d = np.asarray(distance, float)
    if not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Invalid candidate distance")
    abs_gap = abs(np.asarray(initial, float))
    adjusted = np.divide(abs_gap, d, out=np.full_like(abs_gap, np.inf), where=d > 0)
    return {k: np.unique(x, return_inverse=True)[1] for k, x in (("raw", abs_gap), ("relative", adjusted))}


class Budget:
    def __init__(self, items, distances):
        self.items = items
        first, second, held = np.array(
            [[r[k] for r in items] for k in ("initial", "double", "target")], float
        )
        d = np.asarray([distances[r["i"]] for r in items])
        self.rank = ranks(first, d)
        self.valid = ok = held != 0
        self.one, self.two = [np.zeros(len(items)) for _ in range(2)]
        self.one[ok] = error(first[ok], held[ok])
        self.two[ok] = error(second[ok], held[ok])
        self.diff = self.two - self.one
        self.distance = d

    def requests(self, copies):
        return {k: spend(priority, copies, copies.sum() / 4) for k, priority in self.rank.items()}

    def change(self, copies):
        ask = self.requests(copies)
        valid = copies @ self.valid
        if not valid:
            raise ValueError("Missing scored decisions")
        return float((ask["relative"] - ask["raw"]) @ self.diff / valid)

    def bootstrap(self, field, draws=DRAWS):
        keys, idx = np.unique([r[field] for r in self.items], return_inverse=True)
        weights = multiplicity(len(keys), draws)
        sample = [self.change(row[idx].astype(float)) for row in weights]
        return dict(clusters=len(keys), delta=self.change(np.ones(len(idx))), **bounds(sample))

    def report(self, draws=DRAWS):
        n = int(self.valid.sum())
        size = len(self.items)
        policies = self.requests(np.ones(size))
        policies.update(one=np.zeros(size), two=np.ones(size), random=np.full(size, 0.25))
        result = dict(
            decisions=size,
            n=n,
            target_ties=size - n,
            zero_distance=int((self.distance == 0).sum()),
            policies={},
        )
        for k, ask in policies.items():
            v = self.one + ask * self.diff
            if k in self.rank and not np.isclose(ask.sum(), size / 4):
                raise ValueError("Reference budget mismatch")
            result["policies"][k] = dict(
                queries=float(ask.sum()),
                on_ties=float(ask[~self.valid].sum()),
                errors=float(v.sum()),
                rate=float(v.sum() / n),
                fixes=float(ask @ np.maximum(-self.diff, 0)),
                losses=float(ask @ np.maximum(self.diff, 0)),
                unscorable_queries_at_zero_distance=float(ask[(self.distance == 0) & ~self.valid].sum()),
                mean_distance_requested=float(ask @ self.distance / ask.sum()) if ask.sum() > 0 else None,
            )
        shifts = policies["relative"] - policies["raw"]
        delta = shifts * self.diff
        result["moves"] = dict(
            shifted=float(np.abs(shifts).sum() / 2),
            fixed=float(np.maximum(-delta, 0).sum()),
            introduced=float(np.maximum(delta, 0).sum()),
            gained_on_new=float(-np.maximum(shifts, 0) @ self.diff),
            gained_on_dropped=float(np.maximum(-shifts, 0) @ self.diff),
        )
        result["paired"] = {k: self.bootstrap(k, draws) for k in ("i", "chapter")}
        chapters = np.array([r["chapter"] for r in self.items])
        result["omit_chapter"] = {
            str(int(ch)): self.change((chapters != ch).astype(float)) for ch in np.unique(chapters)
        }
        return result


def run(study):
    study.params.update(
        draws=DRAWS,
        primary=384,
        steps=STEPS,
        metric="chrF2",
        cost=0.25,
        priority="abs(gap)/(100 - symmetric chrF2), zero distance last",
        control="other three references",
    )
    metric = CHRF()
    report = {"steps": {}}
    for step in STEPS:
        path = study.base / "c4g" / f"gaps-{step}.jsonl"
        study.inputs[path.name] = file_sha256(path)
        panel = [r for r in read_jsonl(path) if r["clean"]]
        a, b = (study.predictions(s, step) for s in ("e1", "e2"))
        if len(panel) != 183 or any(r["identical"] != (a[r["i"]] == b[r["i"]]) for r in panel):
            raise ValueError("Different C4g translations")
        d = {r["i"]: separation(metric, a[r["i"]], b[r["i"]]) for r in panel if not r["identical"]}
        items = list(decisions(panel))
        if len(items) != 20 * len(d):
            raise ValueError("Expected 20 ordered pairs per unequal output")
        comp = Budget(items, d)
        z = report["steps"][str(step)] = comp.report()
        study.rows(f"distances-{step}", (dict(i=i, distance=x) for i, x in d.items()))
        k = z["policies"]
        study.metrics.update({f"step{step}_{name}": r["rate"] for name, r in k.items()})
    main = report["steps"]["384"]
    x = main["policies"]
    a, b = x["raw"]["rate"], x["relative"]["rate"]
    report["primary"] = primary(a, b, main["paired"]["i"], higher=False, unit="rate", scale=100)
    study.notes.append(
        f"Шаг 384. Из {main['decisions']} решений на {main['n']} есть контрольное направление. "
        f"При {x['raw']['queries']:.0f} вторых эталонах доля расхождений по модулю разницы {percent(a)}, "
        f"с поправкой на сходство переводов {percent(b)}."
    )
    return report
