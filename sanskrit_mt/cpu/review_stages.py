"""C6o. Request the last three votes on the most disputed quarter of sentences."""

from collections import Counter, defaultdict

import numpy as np

from ..config import fingerprint
from .common import SEED
from .paired import DRAWS, bounds, multiplicity, primary
from .review import MAIN, OTHERS
from .review_empty import alternatives, count
from .review_reserve import BUDGETS, concrete, quota, reserve
from .review_rotation import GEMMA, panel

FIRST = (GEMMA, "qwen35-2b-mitra")
REST = tuple(x for x in OTHERS if x not in FIRST)
FIELDS = ("error", "omission", "offered_error", "partial")


def order(rows):
    # No last-stage votes and no human labels used for this ranking.
    disputed = defaultdict(list)
    for r in rows:
        disputed[r["id"]].append(any(r["choices"][k] != r["term"] for k in FIRST))
    rates = {s: sum(v) / len(v) for s, v in disputed.items()}
    return sorted(rates, key=lambda s: (-rates[s], fingerprint([SEED, s]))), rates


def signal(r, voters):
    x = alternatives(r["term"], [r["choices"][k] for k in voters])
    # Units of one tenth of the requested votes. One support step dominates any alternative.
    step = 10 // len(voters)
    return step * (11 * x["votes"] - x["alt"]) - 200 * int(r["conflict"] > 0)


def upgrade(copies):
    """Integer copies of already ranked sentences. Refill the quarter in each sample."""
    scaled = np.asarray(copies)
    total = (scaled.sum(1, keepdims=True) + 3) // 4
    before = scaled.cumsum(1) - scaled
    return np.clip(total - before, 0, scaled)


class Queue:
    def __init__(self, rows):
        self.rows = rows
        self.ids, self.rates = order(rows)
        group = {s: i for i, s in enumerate(self.ids)}
        self.idx = np.array([group[r["id"]] for r in rows], int)
        self.offered = np.array([r["proposed"] for r in rows])
        self.two = np.array([signal(r, FIRST) for r in rows])
        self.five = np.array([signal(r, OTHERS) for r in rows])
        self.k = (len(group) + 3) // 4
        self.staged = np.where(self.idx < self.k, self.five, self.two)
        self.tables = {p: self.table(p) for p in (False, True)}

    def table(self, proposed):
        mask = self.offered == proposed
        levels = np.union1d(self.two[mask], self.five[mask])

        def compile_scores(scores):
            data = np.zeros((len(self.ids), len(levels), len(FIELDS) + 1))
            dst = (self.idx[mask], np.searchsorted(levels, scores[mask]))
            np.add.at(data[:, :, 0], dst, 1)
            for i, k in enumerate(FIELDS, 1):
                np.add.at(data[:, :, i], dst, np.asarray([r[k] for r in self.rows], int)[mask])
            return data.reshape(len(self.ids), -1)

        return compile_scores(self.two), compile_scores(self.five)

    def estimate(self, copies, extra, budgets=BUDGETS):
        """Integrate token ties from per-sentence tables, separately for both strata."""
        if np.any(extra > copies) or np.any(extra < 0):
            raise ValueError("Invalid upgrade")
        data = {}
        for p, (small, large) in self.tables.items():
            raw = (copies - extra) @ small + extra @ large
            data[p] = raw.reshape(len(copies), -1, len(FIELDS) + 1)
        n = {p: v[:, :, 0].sum(1) for p, v in data.items()}
        result = {}
        for b in budgets:
            q = quota(n[False], n[False] + n[True], b)
            hits = np.zeros((len(copies), len(FIELDS)))
            for p, cost in ((False, q), (True, b - q)):
                size = data[p][:, :, 0]
                before = size.cumsum(1) - size
                prob = np.clip((cost[:, None] - before) / np.maximum(1, size), 0, 1)
                if not np.allclose((prob * size).sum(1), cost):
                    raise ValueError("Failed to fill the queue")
                hits += np.einsum("ij,ijk->ik", prob, data[p][:, :, 1:])
            result[b] = hits
        return result

    def paired(self, draws=DRAWS):
        by_id = {r["id"]: r["work"] for r in self.rows}
        names, index = np.unique([by_id[s] for s in self.ids], return_inverse=True)
        draws_by_work = multiplicity(len(names), draws)
        rng = np.random.default_rng(SEED)
        store = {b: defaultdict(list) for b in BUDGETS}
        for start in range(0, draws, 256):
            c = draws_by_work[start : start + 256, index]
            for k, chosen in (("two", np.zeros_like(c)), ("staged", upgrade(c)), ("five", c)):
                for b, scores in self.estimate(c, chosen).items():
                    store[b][k].append(scores)
            # Fixed 80 sentences, random extra panels only. This distribution is not a work bootstrap.
            uniform = np.ones_like(c)
            rnd = np.argsort(rng.random(c.shape), axis=1) < self.k
            for b, scores in self.estimate(uniform, rnd).items():
                store[b]["random"].append(scores)
        result = {}
        for b in BUDGETS:
            z = {k: np.concatenate(v) for k, v in store[b].items()}
            result[b] = dict(works=len(names), draws=draws)
            for k in ("two", "five"):
                result[b][k] = {f: bounds(z["staged"][:, i] - z[k][:, i]) for i, f in enumerate(FIELDS)}
            result[b]["random"] = {
                f: dict(mean=float(z["random"][:, i].mean()), **bounds(z["random"][:, i]))
                for i, f in enumerate(FIELDS)
            }
        return result

    def report(self, draws=DRAWS):
        paired = self.paired(draws)
        report = {}
        m = np.ones((1, len(self.ids)), int)
        for b in BUDGETS:
            q = int(quota(int((~self.offered).sum()), len(self.rows), b))
            z = report[str(b)] = dict(empty=q, paired=paired[b])
            for k, scores, u in (
                ("two", self.two, m * 0),
                ("staged", self.staged, upgrade(m)),
                ("five", self.five, m),
            ):
                z[k] = count(self.rows, reserve(scores, self.offered, b, q))
                if not np.allclose(self.estimate(m, u, [b])[b][0], [z[k][f] for f in FIELDS]):
                    raise ValueError("Two ways of calculating expected hits disagree")
            for k in ("two", "five"):
                for f in FIELDS:
                    z["paired"][k][f]["delta"] = z["staged"][f] - z[k][f]
        return report


def run(study):
    study.params.update(
        draws=DRAWS,
        main=MAIN,
        first=FIRST,
        extra=REST,
        budgets=BUDGETS,
        request="ceil(n_sentences/4) by non-unanimity",
        rank="overlaps, support fraction, alternate fraction",
        random_control="fixed sample, redraw the quarter",
        cost="requested predictions beyond primary",
    )
    _, rows = panel(study)
    queue = Queue(rows)
    budgets = queue.report()
    n = len(queue.ids)
    lengths = Counter(r["id"] for r in rows)
    spend = dict(two=2 * n, staged=2 * n + 3 * queue.k, five=5 * n)
    main = budgets["67"]
    picks = concrete(rows, queue.staged, queue.offered, 67, main["empty"])
    observed = count(rows, np.isin(np.arange(len(rows)), picks).astype(float))
    report = dict(
        sentences=n,
        expanded=queue.k,
        requested=spend,
        budgets=budgets,
        observed=observed,
        contexts=len({rows[i]["id"] for i in picks}),
        expanded_words=int((queue.idx < queue.k).sum()),
        by_rank=[
            dict(rank=j + 1, escalate=j < queue.k, words=lengths[s], disagreement=queue.rates[s])
            for j, s in enumerate(queue.ids)
        ],
    )
    study.rows(
        "queue",
        (
            dict(id=rows[i]["id"], word=rows[i]["word"], requested=5 if queue.idx[i] < queue.k else 2)
            for i in picks
        ),
    )
    a, b = main["two"]["error"], main["staged"]["error"]
    report["primary"] = primary(a, b, main["paired"]["two"]["error"], higher=True, unit="count")
    study.log(
        dict(
            two=a, staged=b, five=main["five"]["error"], observed=observed["error"], requested=spend["staged"]
        ),
        (
            f"На 67 мест два голоса дают {a:.2f} находки, три дополнительных на {queue.k} предложениях дают "
            f"{b:.2f}, пять на всех предложениях дают {main['five']['error']:.2f}"
        ).replace(".", ",")
        + ". "
        f"Расход {spend['two']}, {spend['staged']} и {spend['five']} ответов соответственно.",
    )
    return report
