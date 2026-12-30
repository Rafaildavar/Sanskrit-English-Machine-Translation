"""C3. Out-of-work difficulty prediction and reference-free repairs of frozen outputs."""

from collections import Counter
import math
import re

import numpy as np
from sacrebleu.metrics import CHRF
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor

from ..metrics import corpus_chrf
from .common import SEED, check, groups, interval, paired_mean

from .postprocess import collapse, repetition


def options(a, b):
    # No references or estimated quality labels in this selection rule.
    switched = [y if repetition(y) < repetition(x) else x for x, y in zip(a, b, strict=True)]
    return {
        "e1": a,
        "e2": b,
        "collapse": list(map(collapse, a)),
        "switch": switched,
        "both": list(map(collapse, switched)),
    }


def statistics(hyps, refs):
    if len(hyps) != len(refs):
        raise ValueError("Mismatched translations")
    metric = CHRF()
    return np.asarray(metric._extract_corpus_statistics(hyps, [refs]), dtype=np.int64)


def score(stats):
    metric = CHRF()
    return float(metric._compute_score_from_stats(stats.sum(0)).score)


def paired_work_chrf(base, alternative, labels, draws=2000):
    """Paired corpus delta with each resampled work contributing all of its rows."""
    if len(labels) != len(base) or base.shape != alternative.shape or len(base) == 0:
        raise ValueError("Need aligned chrF2 statistics and work labels")
    grouped = groups(labels)
    sample = np.random.default_rng(SEED).integers(len(grouped), size=(draws, len(grouped)))

    def rescore(matrix):
        sums = np.stack([matrix[idx].sum(0) for idx in grouped.values()])
        return np.array([score(sums[idx]) for idx in sample])

    return {
        "delta": score(alternative) - score(base),
        "ci95": interval(rescore(alternative) - rescore(base)) if len(grouped) > 1 else None,
        "works": len(grouped),
        "n": len(base),
    }


def components(matrix):
    """Unpack the six orders of SacreBLEU chrF2 counts."""
    hyp, ref, match = matrix.sum(0).reshape(-1, 3).T
    return {
        "precision": float(np.mean(match / hyp)),
        "recall": float(np.mean(match / ref)),
        "character_length_ratio": float(hyp[0] / ref[0]),
    }


def evaluate_outputs(study, step):
    rows = study.validation
    refs = [row["en"] for row in rows]
    books = groups([row["work"] for row in rows])
    variants = options(study.predictions("e1", step), study.predictions("e2", step))
    baseline = variants["e1"]
    stats = {k: statistics(h, refs) for k, h in variants.items()}
    metric = CHRF()
    sentence = {k: np.array([metric._compute_score_from_stats(x).score for x in s]) for k, s in stats.items()}
    results = {}
    for key, hyps in variants.items():
        matrix = stats[key]
        changed = np.array([a != b for a, b in zip(baseline, hyps, strict=True)])
        delta = sentence[key] - sentence["e1"]
        overall = score(matrix)
        by_book = np.stack([matrix[idx].sum(0) for idx in books.values()])
        # Identical samples for each method and the baseline.
        sample = np.random.default_rng(SEED).integers(len(books), size=(2000, len(books)))
        sampled = np.array([score(by_book[idx]) for idx in sample])
        if key == "e1":
            base_draws = sampled
        low, high = interval(sampled - base_draws)
        results[key] = {
            "chrf": overall,
            "delta": overall - score(stats["e1"]),
            "work_ci95": [low, high],
            "changed": int(changed.sum()),
            "wins": int((delta > 1e-10).sum()),
            "losses": int((delta < -1e-10).sum()),
            "empty": sum(not h.strip() for h in hyps),
            "mean_sentence": float(sentence[key].mean()),
            "mean_repetition": float(np.mean(list(map(repetition, hyps)))),
            "words": sum(len(h.split()) for h in hyps),
            "overlap": components(matrix),
            "work": {w: score(matrix[idx]) for w, idx in books.items()},
            "breakdown": {
                w: {
                    **components(matrix[idx]),
                    "n": len(idx),
                    "wins": int((delta[idx] > 1e-10).sum()),
                    "losses": int((delta[idx] < -1e-10).sum()),
                }
                for w, idx in books.items()
            },
        }
        study.metrics[f"{key}_{step}_chrf"] = overall
    # Extra paired segment interval on the combined strategy. Work interval is primary.
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(len(rows), size=len(rows))
        diffs.append(score(stats["both"][idx]) - score(stats["e1"][idx]))
    results["both"]["segment_ci95"] = interval(diffs)
    results["raw_oracle_sentence_mean"] = float(np.maximum(sentence["e1"], sentence["e2"]).mean())
    results["signature"] = corpus_chrf(baseline, refs)["signature"]
    results["switched_to_e2"] = sum(x != y for x, y in zip(baseline, variants["switch"], strict=True))
    results["total"] = len(rows)
    results["references_changed_by_collapse"] = sum(collapse(x) != x for x in refs)
    study.rows(
        f"paired-{step}",
        (
            {
                "id": r["id"],
                "work": r["work"],
                "prediction": variants["both"][i],
                "switched": variants["switch"][i] != baseline[i],
                "collapsed": variants["both"][i] != variants["switch"][i],
                "scores": {k: float(s[i]) for k, s in sentence.items()},
            }
            for i, r in enumerate(rows)
        ),
    )
    return results, sentence, variants


def features(study):
    """Use only the Sanskrit side and catalog. Learn token rarity from eligible train only."""
    from tokenizers import Tokenizer

    model = study.config["model"]
    path = study.work / "model" / model["revision"] / "tokenizer.json"
    tok = Tokenizer.from_file(str(check(path, model["tokenizer_sha256"])))
    study.inputs["tokenizer"] = model["tokenizer_sha256"]
    counts = Counter()
    with study.corpus.connect() as db:
        rows = db.execute(
            "SELECT model_source FROM examples WHERE split='train' "
            "AND eligible_train=1 AND row_idx%13=0 ORDER BY row_idx"
        )
        for (text,) in rows:
            counts.update(tok.encode(text, add_special_tokens=False).ids)
    x = []
    for r in study.validation:
        src = r["sa"]
        words = re.findall(r"[^\W\d_]+", src)
        ids = tok.encode(r["deva"], add_special_tokens=False).ids
        n = max(1, len(words))
        x.append(
            [
                len(src),
                len(ids),
                n,
                len(ids) / n,
                len(src) / n,
                max(map(len, words), default=0),
                len(set(words)) / n,
                sum(counts[i] <= 5 for i in ids) / max(1, len(ids)),
                sum(math.log1p(counts[i]) for i in ids) / max(1, len(ids)),
                int("/" in src or "|" in src),
                sum(c.isdigit() for c in src),
                sum(c in "āīūṛḷṃḥṇ" for c in src) / max(1, len(src)),
            ]
        )
    return np.asarray(x)


def difficulty(study, sentence, variants):
    """Compare equal per-work budgets, with whole works held out including repeated sources."""
    x = features(study)
    rows = study.validation
    books = groups([r["work"] for r in rows])
    tags = np.array([r["deva"].casefold() for r in rows])
    genre = np.array([r["genre"] for r in rows])
    period = np.array([r["period"] for r in rows])
    meta = np.column_stack([col == level for col in (genre, period) for level in sorted(set(col))])
    matrices = {"length": x[:, :1], "source": x, "metadata": np.column_stack([x, meta])}
    out = {}
    records = [{"id": r["id"], "work": r["work"]} for r in rows]
    for system in ("e1", "e2"):
        y = sentence[system]
        predicted = {name: np.zeros(len(rows)) for name in matrices}
        for idx in books.values():
            train = ~np.isin(tags, tags[idx])
            for name, matrix in matrices.items():
                model = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=20, random_state=SEED, n_jobs=1)
                model.fit(matrix[train], y[train])
                predicted[name][idx] = model.predict(matrix[idx])
        # Post-translation diagnostic, unavailable to the source-only systems.
        predicted["repetition_after"] = -np.array(list(map(repetition, variants[system])))
        system_out = {}
        for name, pred in predicted.items():
            n = hits = 0
            per_book = {}
            rng = np.random.default_rng(SEED)
            for book, idx in books.items():
                size = math.ceil(0.20 * len(idx))
                chosen = np.lexsort((rng.random(len(idx)), pred[idx]))[:size]
                hard = np.lexsort((rng.random(len(idx)), y[idx]))[:size]
                found = len(set(hard).intersection(chosen))
                n += size
                hits += found
                per_book[book] = {
                    "n": len(idx),
                    "budget": size,
                    "found": found,
                    "recall": found / size,
                    "mean_chrf": float(y[idx].mean()),
                }
                for j, i in enumerate(idx):
                    records[i][system + "_" + name] = float(pred[i])
                    records[i][system + "_hard"] = bool(j in hard)
            system_out[name] = {
                "budget": n,
                "found": hits,
                "recall": hits / n,
                "spearman": float(spearmanr(pred, y).statistic),
                "work": per_book,
            }
            study.metrics[system + "_" + name + "_recall"] = hits / n
        for name in ("source", "metadata", "repetition_after"):
            system_out[name]["macro_recall_delta_vs_length"] = paired_mean(
                [
                    system_out[name]["work"][book]["recall"] - system_out["length"]["work"][book]["recall"]
                    for book in books
                ]
            )
        out[system] = system_out
    study.rows("out-of-work", records)
    return out


def run(study):
    study.params.update(
        {
            "steps": [384, 512],
            "copies": 3,
            "max_period": 12,
            "risk": "trigram_fraction",
            "budget_per_work": 0.20,
            "train_mod": 13,
            "trees": 64,
            "min_leaf": 20,
            "draws": 2000,
            "selection": "lower risk, E1 on ties",
        }
    )
    results = {}
    for step in (384, 512):
        print(f"Scoring validation at step {step}", flush=True)
        systems, scores, variants = evaluate_outputs(study, step)
        results[str(step)] = systems
        if step == 384:
            results["difficulty"] = difficulty(study, scores, variants)
            d = results["difficulty"]["e1"]
            study.notes.append(
                f"Отбор трудных строк E1. При бюджете {d['source']['budget']} проверок "
                f"по исходнику найдено {d['source']['found']}, по длине — {d['length']['found']}."
            )
        study.notes.append(
            f"Шаг {step}, {systems['total']} строк. E1 дал {systems['e1']['chrf']:.4f} chrF2. "
            f"Выбор и свёртка дали {systems['both']['chrf']:.4f}. "
            f"Изменено {systems['both']['changed']} строк."
        )
    return results
