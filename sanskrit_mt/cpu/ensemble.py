"""Exploratory extension of C3 with 2, 4 and 8 frozen prediction files."""

from collections import Counter
import random

import numpy as np
from sacrebleu.metrics import CHRF

from ..experiments.scores import paired_chrf
from .common import SEED, gita, groups, interval
from .postprocess import choose
from .routing import components, score, statistics


def review_sheet(study, rows, books, sources):
    """Deduplicate identical responses within each task and keep the system key private."""
    rng = random.Random(SEED)
    extra = set(rng.sample(list(books), 100 % len(books)))
    selected = [
        i for name, idx in books.items() for i in rng.sample(idx, 100 // len(books) + int(name in extra))
    ]
    rng.shuffle(selected)
    tasks, keys = [], []
    for task, i in enumerate(selected):
        choices = list(dict.fromkeys(source[i] for source in sources.values()))
        rng.shuffle(choices)
        for j, text in enumerate(choices):
            tasks.append(
                {
                    "task": task,
                    "option": j,
                    "sanskrit": rows[i]["sa"],
                    "reference": rows[i]["en"],
                    "translation": text,
                    "adequacy_0_4": None,
                    "uncertain": False,
                    "reviewer": "",
                }
            )
            keys.append(
                {
                    "task": task,
                    "option": j,
                    "id": rows[i]["id"],
                    "systems": [k for k, v in sources.items() if v[i] == text],
                }
            )
    study.rows("blind", tasks)
    study.rows("key", keys)
    return {"segments": len(selected), "distinct_options": len(tasks), "systems": list(sources)}


def run(study):
    """Compare reference-free candidate choice and sensitivity to ensemble size."""
    rows = study.validation
    refs = [row["en"] for row in rows]
    books = groups([row["work"] for row in rows])
    order = [(s, k) for k in (384, 512, 256, 128) for s in ("e1", "e2")]
    study.params.update(
        {
            "order": order,
            "copies": 3,
            "max_period": 12,
            "draws": 2000,
            "rules": ["repeat", "consensus", "weighted"],
        }
    )
    files = [study.predictions(s, k) for s, k in order]
    tags = [f"{s}_{k}" for s, k in order]
    base = statistics(files[0], refs)
    base_by_work = np.stack([base[idx].sum(0) for idx in books.values()])
    sample = np.random.default_rng(SEED).integers(len(books), size=(2000, len(books)))
    base_draws = np.array([score(base_by_work[idx]) for idx in sample])
    report = {"n": len(rows), "order": tags, "reference_e1_384": score(base), "systems": {}}
    combined_draws = None
    review = {"e1": files[0], "e2": files[1]}
    metric = CHRF()
    base_sent = np.array([metric._compute_score_from_stats(row).score for row in base])
    for n in (2, 4, 8):
        for rule in ("repeat",) if n == 2 else ("repeat", "consensus", "weighted"):
            key = f"{rule}_{n}"
            outputs = [choose(batch, rule) for batch in zip(*files[:n], strict=True)]
            texts = [x for x, _ in outputs]
            by_model = Counter(tags[i] for _, i in outputs)
            matrix = statistics(texts, refs)
            by_work = np.stack([matrix[idx].sum(0) for idx in books.values()])
            sampled = np.array([score(by_work[idx]) for idx in sample])
            if combined_draws is None:
                combined_draws = sampled
            deltas = np.array([metric._compute_score_from_stats(row).score for row in matrix]) - base_sent
            report["systems"][key] = {
                "chrf": score(matrix),
                "overlap": components(matrix),
                "from": dict(by_model),
                "mean_sentence": float((deltas + base_sent).mean()),
                "wins": int((deltas > 1e-10).sum()),
                "losses": int((deltas < -1e-10).sum()),
                "delta_vs_e1_ci95": interval(sampled - base_draws),
                "delta_vs_repeat_2_ci95": interval(sampled - combined_draws),
                "work": {w: score(matrix[idx]) for w, idx in books.items()},
            }
            study.metrics[key] = score(matrix)
            if key in {"repeat_2", "repeat_8", "weighted_8"}:
                review[key] = texts
            if key == "repeat_8":
                simple_draws = sampled
            if key == "weighted_8":
                report["weighted_minus_repeat_8_ci95"] = interval(sampled - simple_draws)
            if n == 8:
                study.rows(
                    key,
                    (
                        {"id": r["id"], "prediction": text, "selected": tags[index]}
                        for r, (text, index) in zip(rows, outputs, strict=True)
                    ),
                )
    report["blind"] = review_sheet(study, rows, books, review)
    subset = gita(study)
    report["reference_sensitivity"] = {
        tag: paired_chrf(
            [files[0][r["i"]] for r in subset],
            [review["repeat_8"][r["i"]] for r in subset],
            [r["versions"][tag] for r in subset],
        )
        for tag in subset[0]["versions"]
    }
    study.notes.append(
        f"На {len(rows)} строках validation вариант с двумя ответами дал "
        f"{study.metrics['repeat_2']:.4f} chrF2. С восемью ответами выбор по повторам "
        f"дал {study.metrics['repeat_8']:.4f}, по согласию с поправкой на повторы — "
        f"{study.metrics['weighted_8']:.4f}. Это дополнительное сравнение после C3."
    )
    return report
