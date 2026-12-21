"""C3c. Simulate request costs on aligned archives and test exact early stopping."""

from collections import Counter

import numpy as np
from sacrebleu.metrics import CHRF

from .common import SEED, groups, interval
from .postprocess import cascade, collapse, repetition
from .routing import components, paired_work_chrf, score, statistics


def random_allocations(prefixes, counts, books, trials):
    """Shuffle the depth of the search within each book, preserving its exact cost."""
    rng = np.random.default_rng(SEED)
    ids = np.arange(len(counts))
    grouped = groups(books)
    trials_chrf = []
    for _ in range(trials):
        budget = counts.copy()
        for idx in grouped.values():
            budget[idx] = rng.permutation(budget[idx])
        trials_chrf.append(score(prefixes[budget - 1, ids]))
    return {"mean": float(np.mean(trials_chrf)), "range95": interval(trials_chrf), "trials": trials}


def run(study):
    order = [(s, k) for k in (384, 512, 256, 128) for s in ("e1", "e2")]
    thresholds = (0, 0.05, 0.1, 0.2)
    trials = 250
    study.params.update(
        {"order": order, "thresholds": thresholds, "caps": list(range(1, 9)), "trials": trials, "draws": 2000}
    )
    books = [r["work"] for r in study.validation]
    refs = [r["en"] for r in study.validation]
    files = [study.predictions(s, k) for s, k in order]
    risk = np.array([list(map(repetition, texts)) for texts in files])
    matrices = []
    for i, texts in enumerate(files):
        print(f"Score candidate {i + 1}/{len(files)}", flush=True)
        matrices.append(statistics(list(map(collapse, texts)), refs))
    matrices = np.stack(matrices)
    ids = np.arange(len(refs))
    best = [risk[: n + 1].argmin(axis=0) for n in range(len(order))]
    prefixes = np.stack([matrices[idx, ids] for idx in best])
    base = statistics(files[0], refs)
    metric = CHRF()
    full_scores = np.array([metric._compute_score_from_stats(x).score for x in prefixes[-1]])
    strata = groups(books)
    rows = [{"id": r["id"], "work": r["work"]} for r in study.validation]
    result = {
        "n": len(rows),
        "order": [f"{s}_{k}" for s, k in order],
        "static": {str(k + 1): score(p) for k, p in enumerate(prefixes)},
        "policies": {},
    }
    for cap, threshold in [(i, 0) for i in range(1, 9)] + [(8, t) for t in thresholds[1:]]:
        tag = f"n{cap}_p{int(100 * threshold)}"
        cost, indices = [], []
        for i in ids:
            text, chosen, count = cascade((f[i] for f in files[:cap]), threshold)
            if chosen != best[count - 1][i] or text != collapse(files[chosen][i]):
                raise ValueError("Invalid choice for prefix")
            if not threshold and chosen != best[cap - 1][i]:
                raise ValueError("Exact early stopping changed the selection")
            cost.append(count)
            indices.append(chosen)
            rows[i][tag] = {"calls": count, "selected": chosen}
        counts = np.asarray(cost)
        actual = prefixes[counts - 1, ids]
        requests = int(counts.sum())
        delta = np.array([metric._compute_score_from_stats(x).score for x in actual]) - full_scores
        stats = {
            "chrf": score(actual),
            "calls": requests,
            "calls_per_row": requests / len(ids),
            "max_calls": cap,
            "saved": 1 - requests / (len(ids) * cap),
            "distribution": dict(sorted(Counter(cost).items())),
            "changed_selections": int((np.asarray(indices) != best[cap - 1]).sum()),
            "vs_eight": paired_work_chrf(prefixes[-1], actual, books),
            "vs_e1": paired_work_chrf(base, actual, books),
            "overlap": components(actual),
            "wins_vs_eight": int((delta > 1e-10).sum()),
            "losses_vs_eight": int((delta < -1e-10).sum()),
            "work": {w: score(actual[idx]) for w, idx in strata.items()},
            "random_within_work": random_allocations(prefixes, counts, books, trials),
        }
        result["policies"][tag] = stats
        study.metrics[tag + "_requests"] = requests
        study.metrics[tag + "_chrf"] = stats["chrf"]
        print(tag, requests, stats["chrf"], flush=True)
    study.rows("choices", rows)
    full = result["policies"]["n8_p0"]
    study.notes.append(
        f"На {len(refs)} строках выбор идентичен полному перебору. "
        f"Моделирование по архиву дало {full['calls']} запросов вместо {len(refs) * 8}, "
        f"в среднем {full['calls_per_row']:.2f} на строку, при {full['chrf']:.4f} chrF2. "
        "Время работы и стоимость переключения адаптеров здесь не измерялись."
    )
    soft = result["policies"]["n8_p20"]
    study.notes.append(
        f"При остановке на доле повторов ≤ 20% получено {soft['chrf']:.4f} chrF2 "
        f"за {soft['calls']} запросов. Это дополнительный порог на том же validation."
    )
    return result
