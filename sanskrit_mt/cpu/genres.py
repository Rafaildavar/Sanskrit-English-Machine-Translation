"""C7. Work-disjoint classification and a paired check on thematic stability."""

from collections import Counter, defaultdict
import random

import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, normalized_mutual_info_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ..corpus import normalize
from .common import SEED, gita, groups, paired_mean
from .references import VERSIONS, pairs


def reservoir(study, cap=150):
    """Uniform sample per catalog work. Filter repeated texts globally after sampling."""
    pools, hits = defaultdict(list), Counter()
    rng = random.Random(SEED)
    for row, link in zip(study.corpus.rows("train"), study.links("train"), strict=True):
        if link["id"] != study.corpus.id(row):
            raise ValueError("Train metadata order mismatch")
        if not (row["eligible_train"] and link["work_id"] and link["catalog"]):
            continue
        work, meta = link["work_id"], link["catalog"]
        hits[work] += 1
        i = hits[work] - 1 if hits[work] <= cap else rng.randrange(hits[work])
        if i >= cap:
            continue
        entry = {
            "id": link["id"],
            "work": work,
            "genre": meta["category"],
            "period": meta["period"],
            "translator": meta["Translator"].strip(),
            "sa": normalize(row["sanskrit"]),
            "en": normalize(row["english"]),
            "hash": row["source_hash"],
        }
        if len(pools[work]) < cap:
            pools[work].append(entry)
        else:
            pools[work][i] = entry
    rows = [r for work in sorted(pools) for r in pools[work]]
    rng.shuffle(rows)
    unique, sources, targets = [], set(), set()
    for r in rows:
        if r["hash"] in sources or r["en"].casefold() in targets:
            continue
        unique.append(r)
        sources.add(r["hash"])
        targets.add(r["en"].casefold())
    return unique, len(rows)


def work_folds(works, labels, folds=5):
    """Spread each class across folds before allocating the next class."""
    rng = random.Random(SEED)
    assigned, start = {}, 0
    for indices in groups(labels).values():
        books = sorted({works[i] for i in indices})
        if len(books) < 2:
            raise ValueError("A label needs at least two works")
        rng.shuffle(books)
        for j, work in enumerate(books):
            if work in assigned:
                raise ValueError("Nonunique label for a book")
            assigned[work] = (start + j) % folds
        start = (start + len(books)) % folds
    split = np.array([assigned[work] for work in works])
    for n in range(folds):
        train, held = np.where(split != n)[0], np.where(split == n)[0]
        if len(held):
            yield train, held


def labels_for(rows, target):
    works = defaultdict(set)
    for r in rows:
        works[r[target]].add(r["work"])
    return [r for r in rows if len(works[r[target]]) >= 2]


def predict(rows, target, grouped, channels=None):
    labels = np.array([r[target] for r in rows])
    works = np.array([r["work"] for r in rows])
    if channels is None:
        channels = ["en"] if target == "translator" else ["sa", "en"]
    names = sorted(set(labels))
    top = defaultdict(lambda: defaultdict(Counter))
    answers = {k: np.full(len(rows), "", dtype=object) for k in ("majority", "length", *channels)}
    splits = (
        work_folds(works, labels)
        if grouped
        else StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(works, works)
    )
    folds = np.full(len(rows), -1)
    for fold, (train, test) in enumerate(splits):
        if grouped and set(works[train]) & set(works[test]):
            raise ValueError("A work occurs on both sides")
        if set(labels[train]) != set(labels):
            raise ValueError("Missing training label")
        folds[test] = fold
        answers["majority"][test] = Counter(labels[train]).most_common(1)[0][0]
        for channel in [*channels, "length"]:
            if channel == "length":
                raw = np.array(
                    [
                        [
                            len(r[channels[0]]),
                            len(r[channels[0]].split()),
                            len(r[channels[0]]) / max(1, len(r[channels[0]].split())),
                        ]
                        for r in rows
                    ]
                )
                vect = StandardScaler().fit(raw[train])
                x, z = vect.transform(raw[train]), vect.transform(raw[test])
            else:
                vect = TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=18000,
                    sublinear_tf=True,
                    dtype=np.float32,
                )
                x = vect.fit_transform(rows[i][channel] for i in train)
                z = vect.transform(rows[i][channel] for i in test)
            clf = LogisticRegression(
                solver="lbfgs",
                random_state=SEED,
                max_iter=500,
                tol=1e-5,
                C=4,
                class_weight="balanced",
            )
            clf.fit(x, labels[train])
            if clf.n_iter_.max() >= clf.max_iter:
                raise ValueError("Classifier failed to converge")
            if grouped and channel != "length":
                terms = vect.get_feature_names_out()
                for label, coef in zip(clf.classes_, clf.coef_, strict=True):
                    top[channel][label].update(terms[coef.argsort()[-20:]].tolist())
            answers[channel][test] = clf.predict(z)
    if (folds < 0).any():
        raise ValueError("Not all rows were held out")
    result = {}
    for channel, preds in answers.items():
        result[channel] = {
            "macro_f1": float(f1_score(labels, preds, average="macro")),
            "accuracy": float((preds == labels).mean()),
            "confusion": confusion_matrix(labels, preds, labels=names).tolist(),
        }
        if channel in top:
            result[channel]["top20_in_folds"] = {
                name: dict(sorted(values.items(), key=lambda t: (-t[1], t[0]))[:5])
                for name, values in top[channel].items()
            }
    return result, answers, folds


def grouped_delta(records, channel):
    """Stratified work bootstrap, reusing out-of-fold predictions in both splits."""
    labels = sorted({r["label"] for r in records})
    counts, classes = [], []
    for idx in groups([r["work"] for r in records]).values():
        counts.append(
            [
                confusion_matrix(
                    [records[i]["label"] for i in idx],
                    [records[i][split][channel] for i in idx],
                    labels=labels,
                )
                for split in ("random", "grouped")
            ]
        )
        classes.append(records[idx[0]]["label"])
    rng = np.random.default_rng(SEED)
    by_label = groups(classes)
    selected = np.hstack([rng.choice(v, size=(2000, len(v)), replace=True) for v in by_label.values()])
    tables = np.asarray(counts)[selected].sum(axis=1)
    f1 = 2 * np.diagonal(tables, axis1=-2, axis2=-1) / (tables.sum(-2) + tables.sum(-1))
    score = f1.mean(-1)
    return np.quantile(score[:, 1] - score[:, 0], [0.025, 0.975]).tolist()


def topics(rows, aligned, n_topics=10, seed=SEED):
    """Learn English topics from train and compare matched readings outside that fit."""
    vectorizer = CountVectorizer(stop_words="english", min_df=3, max_features=6000)
    train = vectorizer.fit_transform(r["en"] for r in rows)
    model = LatentDirichletAllocation(
        n_components=n_topics, max_iter=10, random_state=seed, learning_method="batch", n_jobs=1
    )
    labels = model.fit_transform(train).argmax(1)
    nmi = {
        key: float(normalized_mutual_info_score([r[key] for r in rows], labels))
        for key in ("work", "genre", "period", "translator")
    }
    readings = [(r["i"], v, r["versions"][v]) for r in aligned for v in VERSIONS]
    bow = vectorizer.transform(t for _, _, t in readings)
    dist = model.transform(bow)
    by_key = {(i, v): x for (i, v, _), x in zip(readings, dist, strict=True)}
    contrasts, changes = [], []
    for i, j, _ in pairs(aligned):
        same_verse, same_version, flips = [], [], []
        for v in VERSIONS:
            same_version.append(jensenshannon(by_key[i, v], by_key[j, v], base=2))
            for u in VERSIONS:
                if u != v:
                    for k in (i, j):
                        same_verse.append(jensenshannon(by_key[k, v], by_key[k, u], base=2))
                        flips.append(by_key[k, v].argmax() != by_key[k, u].argmax())
        contrasts.append([np.mean(same_verse), np.mean(same_version)])
        changes.append(np.mean(flips))
    distances = np.asarray(contrasts)
    terms = vectorizer.get_feature_names_out()
    return {
        "n_topics": n_topics,
        "seed": seed,
        "train_distribution": {
            key: {
                name: np.bincount(labels[idx], minlength=n_topics).tolist()
                for name, idx in groups([r[key] for r in rows]).items()
            }
            for key in ("period", "genre")
        },
        "train_nmi": nmi,
        "top_words": [terms[weights.argsort()[::-1][:6]].tolist() for weights in model.components_],
        "gita_empty": int((bow.getnnz(axis=1) == 0).sum()),
        "gita_readings": len(readings),
        "pairs": len(distances),
        "same_verse": float(distances[:, 0].mean()),
        "same_version": float(distances[:, 1].mean()),
        "flip_rate": float(np.mean(changes)),
        "flip_ci95": paired_mean(changes)["ci95"],
        "js_delta": paired_mean(distances[:, 0] - distances[:, 1]),
    }


def run(study):
    study.params.update(
        {
            "cap_per_work": 150,
            "folds": 5,
            "char_ngrams": "3-5",
            "max_features": 18000,
            "min_df": 3,
            "C": 4,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "tol": 1e-5,
            "draws": 2000,
            "lda_topics": 10,
            "lda_iterations": 10,
            "lda_sensitivity": [(5, 42), (10, 73), (20, 42)],
        }
    )
    rows, before = reservoir(study)
    result = {"n_before_dedup": before, "n": len(rows), "works": len({r["work"] for r in rows})}
    for target in ("period", "genre", "translator"):
        eligible = labels_for(rows, target)
        labels = sorted({r[target] for r in eligible})
        summary = {
            "n": len(eligible),
            "labels": labels,
            "works": len({r["work"] for r in eligible}),
            "works_per_label": {k: len({r["work"] for r in eligible if r[target] == k}) for k in labels},
        }
        records = [{"id": r["id"], "work": r["work"], "label": r[target]} for r in eligible]
        for split in ("random", "grouped"):
            print(f"{target} {split} {len(eligible)}", flush=True)
            metrics, predictions, folds = predict(eligible, target, split == "grouped")
            summary[split] = metrics
            for i, record in enumerate(records):
                record[split] = {"fold": int(folds[i]), **{key: val[i] for key, val in predictions.items()}}
            for channel, stats in metrics.items():
                study.metrics[f"{target}_{split}_{channel}"] = stats["macro_f1"]
        study.rows(target, records)
        summary["delta_ci95"] = {ch: grouped_delta(records, ch) for ch in summary["grouped"]}
        result[target] = summary
        side = "en" if target == "translator" else "sa"
        study.notes.append(
            f"{target} ({len(eligible)} строк, {summary['works']} произведений). Macro-F1 {side} "
            f"при разбиении строк {summary['random'][side]['macro_f1']:.3f}, "
            f"на других произведениях {summary['grouped'][side]['macro_f1']:.3f}."
        )
    aligned = gita(study)
    result["topics"] = topics(rows, aligned)
    result["topic_sensitivity"] = []
    for k, seed in study.params["lda_sensitivity"]:
        print(f"LDA {k}, seed {seed}", flush=True)
        d = topics(rows, aligned, k, seed)
        result["topic_sensitivity"].append(
            {
                key: d[key]
                for key in (
                    "n_topics",
                    "seed",
                    "train_nmi",
                    "same_verse",
                    "same_version",
                    "flip_rate",
                    "js_delta",
                )
            }
        )
    study.metrics["topic_switch_rate"] = result["topics"]["flip_rate"]
    study.notes.append(
        f"При 10 темах в {study.metrics['topic_switch_rate']:.1%} сравнений разных "
        "английских версий одного стиха самая вероятная тема меняется."
    )
    return result
