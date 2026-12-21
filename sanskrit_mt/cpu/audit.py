"""C8. Exact thresholded passage overlaps and paired controlled noise detection."""

from collections import Counter, defaultdict
from functools import lru_cache
import random
import re
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

from ..config import DEFAULT_CONFIG, PROJECT, file_sha256, fingerprint, load_config, read_json, write_json
from ..experiments.scores import paired_chrf
from ..experiments.data import train_schedule
from .postprocess import choose
from ..corpus import normalize
from .common import SEED, ascii_text, chrf, groups, paired_mean
from .routing import paired_work_chrf, statistics


@lru_cache(maxsize=4096)
def letter(c):
    return unicodedata.category(c)[0] in "LM"


def grams(text):
    """Five Unicode code points, after removing non-letter/non-mark characters."""
    s = "".join(c for c in normalize(text).casefold() if letter(c))
    return {s[i : i + 5] for i in range(len(s) - 4)} if len(s) >= 40 else set()


class PassageIndex:
    """Sparse intersections on validation vocabulary, full set sizes for both denominators."""

    def __init__(self, passages):
        self.vocab = {g: i for i, g in enumerate(sorted(set().union(*passages)))}
        self.sizes = np.array([len(p) for p in passages])
        self.columns = self.matrix(passages).T.tocsr()

    def matrix(self, passages):
        offsets, indices = [0], []
        for obj in passages:
            indices.extend(self.vocab[g] for g in obj if g in self.vocab)
            offsets.append(len(indices))
        return csr_matrix(
            (np.ones(len(indices), dtype=np.int32), indices, offsets), shape=(len(passages), len(self.vocab))
        )

    def matches(self, other, threshold=0.60):
        shared = (self.matrix(other) @ self.columns).tocoo()
        size = np.array([len(s) for s in other])
        similarities = shared.data / (size[shared.row] + self.sizes[shared.col] - shared.data)
        return sorted(
            (int(shared.row[i]), int(shared.col[i]), float(similarities[i]))
            for i in np.flatnonzero(similarities >= threshold)
        )


def build(study, validation):
    passages = [grams(r["deva"]) for r in validation]
    lookup = PassageIndex(passages)
    intra = [
        {
            "left": validation[i]["i"],
            "right": validation[j]["i"],
            "sim": score,
            "same": validation[i]["work"] == validation[j]["work"],
        }
        for i, j, score in lookup.matches(passages)
        if i < j
    ]
    overlaps, sample = [], []
    ratios = defaultdict(list)
    batch = []
    raw_hits = Counter()
    held = {r["deva"].casefold() for r in validation}
    total = used = indexed = 0

    def flush():
        nonlocal indexed
        blocks = [grams(x["deva"]) for x in batch]
        indexed += sum(map(bool, blocks))
        for i, j, sim in lookup.matches(blocks):
            a, b = batch[i], validation[j]
            overlaps.append(
                {
                    "train": a["i"],
                    "validation": b["i"],
                    "sim": sim,
                    "train_work": a["work"],
                    "val_work": b["work"],
                }
            )
        batch.clear()

    for row, link in zip(study.corpus.rows("train"), study.links("train"), strict=True):
        if link["id"] != study.corpus.id(row):
            raise ValueError("Train link mismatch")
        total += 1
        if row["model_source"].casefold() in held:
            raw_hits[row["source_hash"]] += 1
            if row["eligible_train"]:
                raise ValueError("An exact overlap survived preprocessing")
        if not row["eligible_train"]:
            continue
        entry = {
            "i": row["row_idx"],
            "work": link["work_id"] or "unknown",
            "genre": (link["catalog"] or {}).get("category", "unknown"),
            "deva": row["model_source"],
            "sa": normalize(row["sanskrit"]),
            "en": normalize(row["english"]),
        }
        ratios[entry["genre"]].append(len(entry["deva"]) / len(entry["en"]))
        if entry["i"] % 53 == 0:
            sample.append(entry)
        batch.append(entry)
        used += 1
        if len(batch) == 512:
            flush()
            if used % 32768 == 0:
                print(f"Passages {used}, matches {len(overlaps)}", flush=True)
    if batch:
        flush()
    bounds = {k: np.quantile(v, [0.01, 0.99]).tolist() for k, v in ratios.items()}
    bounds["unknown"] = np.quantile([x for vs in ratios.values() for x in vs], [0.01, 0.99]).tolist()
    removed = sum(not bounds[k][0] <= x <= bounds[k][1] for k, vs in ratios.items() for x in vs)
    if removed != 7818 or used != 390579 or len(raw_hits) != 429 or sum(raw_hits.values()) != 470:
        raise ValueError("Train counts differ from the original audit or E1")
    return {
        "train_rows": total,
        "eligible": used,
        "indexed_train": indexed,
        "indexed_validation": sum(map(bool, passages)),
        "raw_overlap_rows": sum(raw_hits.values()),
        "raw_overlap_keys": len(raw_hits),
        "e1_removed": removed,
        "bounds": bounds,
        "overlaps": overlaps,
        "within_val": intra,
        "sample": sample,
    }


def variants(rows, seed=SEED):
    """Two within-file selection rules. Each replacement differs from the original."""
    rng = random.Random(seed)
    near, far = {}, {}
    for idx in groups([r["work"] for r in rows]).values():
        if len(idx) < 2:
            raise ValueError("Need at least two rows per work")
        ordered = sorted(idx, key=lambda i: len(rows[i]["en"]))
        for pos, i in enumerate(ordered):
            text = rows[i]["en"]
            left = next((j for j in reversed(ordered[:pos]) if rows[j]["en"] != text), None)
            right = next((j for j in ordered[pos + 1 :] if rows[j]["en"] != text), None)
            if left is None and right is None:
                raise ValueError("A work has no distinct target to substitute")
            near[i] = min(
                (j for j in (left, right) if j is not None), key=lambda j: abs(len(rows[j]["en"]) - len(text))
            )
            j = rng.choice(idx)
            while rows[j]["en"] == rows[i]["en"]:
                j = rng.choice(idx)
            far[i] = j
    for i, r in enumerate(rows):
        en = r["en"]
        yield {
            "untouched": en,
            "same_work": rows[far[i]]["en"],
            "close_length": rows[near[i]]["en"],
            "cut": en[: max(1, len(en) // 2)],
            "noise": "".join(rng.choice("0#?§") if rng.random() < 0.12 else c for c in en),
            "note": en + f" [{rng.randrange(10, 100)}] See also the preceding verse.",
        }


def features(row, english):
    src = row["sa"]
    left, right = ascii_text(src).lower(), ascii_text(english).lower()

    def substr(s):
        return {s[i : i + 4] for i in range(len(s) - 3) if s[i : i + 4].isalpha()}

    a, b = substr(left), substr(right)
    digits = set(re.findall(r"\d+", left))
    return [
        len(row["deva"]) / max(1, len(english)),
        len(left) / max(1, len(right)),
        len(left.split()) / max(1, len(right.split())),
        len(a & b) / max(1, len(a | b)),
        len(a & b) / max(1, len(b)),
        len(digits.symmetric_difference(re.findall(r"\d+", right))),
        len(right),
        len(left),
        int(right[-1:] in ".!?"),
        right.count("["),
        sum(not c.isalpha() and not c.isspace() for c in right) / max(1, len(right)),
        len(set(right.split())) / max(1, len(right.split())),
    ]


def fair_alarms(original, scores, allowed):
    """Alarm probabilities with random ties at a fixed budget on untouched examples."""
    if not 0 <= allowed <= len(original):
        raise ValueError("Invalid flag budget")
    if allowed == 0:
        return np.zeros_like(scores, dtype=float)
    cut = np.sort(original)[-allowed]
    share = (allowed - (original > cut).sum()) / (original == cut).sum()
    return (scores > cut).astype(float) + share * (scores == cut)


def detect_noise(study, samples, bounds):
    counts = Counter(r["work"] for r in samples)
    train = [r for r in samples if counts[r["work"]] >= 5]
    train_x, train_y = [], []
    rng = random.Random(SEED)
    for row, altered in zip(train, variants(train), strict=True):
        key = rng.choice([k for k in altered if k != "untouched"])
        train_x.extend([features(row, altered[k]) for k in ("untouched", key)])
        train_y.extend([0, 1])
    model = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=8, random_state=SEED, n_jobs=1)
    model.fit(train_x, train_y)
    validation = study.validation
    altered = list(variants(validation))
    # Different severity, layout and punctuation from the training corruption templates.
    for row in altered:
        source = row["untouched"]
        row["cut_20pct_period"] = source[: max(1, round(0.8 * len(source)))].rstrip(". ") + "."
        row["note_no_digits"] = source + " The reading in some manuscripts is different."
        row["sparse_noise"] = "".join(rng.choice("!%&") if rng.random() < 0.03 else c for c in source)
    predictions = {}
    for key in altered[0]:
        texts = [a[key] for a in altered]
        x = [features(r, t) for r, t in zip(validation, texts, strict=True)]
        predictions[key] = {
            "features": model.predict_proba(x)[:, 1],
            "e1": np.array(
                [
                    float(not bounds[row["genre"]][0] <= vec[0] <= bounds[row["genre"]][1])
                    for vec, row in zip(x, validation, strict=True)
                ]
            ),
        }
    result = {
        "train": len(train),
        "per_condition": len(validation),
        "unchanged_after_operation": {
            key: sum(x[key] == x["untouched"] for x in altered) for key in altered[0] if key != "untouched"
        },
        "systems": {},
    }
    decisions = defaultdict(dict)
    for method in ("e1", "features"):
        original = predictions["untouched"][method]
        fp = int((original >= 0.5).sum())
        stats = {"unchanged_flagged": fp}
        for key, preds in predictions.items():
            if key == "untouched":
                continue
            scores = preds[method]
            tp = int((scores >= 0.5).sum())
            # Compare at the unchanged flag budget of the E1 filter too.
            allowed = int(predictions["untouched"]["e1"].sum())
            fair = fair_alarms(original, scores, allowed)
            decisions[method][key] = fair
            stats[key] = {
                "recall_same_flag_budget": float(fair.mean()),
                "tp": tp,
                "recall": tp / len(scores),
                "precision": tp / max(1, tp + fp),
                "f1": 2 * tp / (len(scores) + tp + fp),
                "auc": float(roc_auc_score([0] * len(scores) + [1] * len(scores), np.r_[original, scores])),
            }
            study.metrics[f"{method}_{key}_recall"] = stats[key]["recall"]
        result["systems"][method] = stats
    result["paired_at_same_budget"] = {
        key: paired_mean(vec - decisions["e1"][key], [r["work"] for r in validation])
        for key, vec in decisions["features"].items()
    }
    study.rows(
        "flags",
        (
            {
                "id": r["id"],
                "scores": {
                    key: {m: float(v[i]) for m, v in methods.items()} for key, methods in predictions.items()
                },
            }
            for i, r in enumerate(validation)
        ),
    )
    flagged = predictions["untouched"]["features"] >= 0.5
    high = np.argsort(predictions["untouched"]["features"], kind="stable")[-100:]
    rest = sorted(set(range(len(validation))) - set(high))
    review = np.r_[high, rng.sample(rest, 100)].tolist()
    rng.shuffle(review)
    study.rows(
        "blind",
        (
            {"task": j, "sa": validation[i]["sa"], "en": validation[i]["en"], "label": "", "reviewer": ""}
            for j, i in enumerate(review)
        ),
    )
    study.rows(
        "key",
        (
            {"task": j, "id": validation[i]["id"], "top100": i in high, "flagged": bool(flagged[i])}
            for j, i in enumerate(review)
        ),
    )
    return result


def exposure(study, overlaps):
    """Distinguish possible overlap from actual exposure in the archived schedules."""
    recipe = load_config(DEFAULT_CONFIG, PROJECT / "configs" / "experiments.toml")["experiments"]
    study.inputs["recipe"] = file_sha256(PROJECT / "configs" / "experiments.toml")
    links = next(
        p
        for p in (study.work / "metadata").glob("*/work_links.jsonl")
        if file_sha256(p) == study.inputs["links_train"]
    )
    seen, report = {}, {}
    for model in ("e1", "e2"):
        plan, _ = train_schedule(study.corpus, model, recipe, links, recipe["extended_steps"])
        for step in (384, 512):
            selected = plan[: step * recipe["effective_batch"]]
            seen[model, step] = set(selected)
            report[f"{model}_{step}"] = {
                "ids_sha256": fingerprint(selected),
                "presentations": len(selected),
                "unique": len(seen[model, step]),
            }
    if report["e2_512"]["ids_sha256"] != "8142111776c64f8baba90f347c2e3047129b432eec392b67f4c10ef6158f2c3f":
        raise ValueError("E2 schedule does not match the archived replay")
    files = [study.predictions(model, k) for k in (384, 512, 256, 128) for model in ("e1", "e2")]
    processed = [choose(batch)[0] for batch in zip(*files, strict=True)]
    for threshold in (0.6, 0.8):
        pairs = [x for x in overlaps if x["sim"] >= threshold]
        targets = {x["validation"] for x in pairs}
        keep = [i for i in range(len(study.validation)) if i not in targets]
        refs = [study.validation[i]["en"] for i in keep]
        base, alt = ([seq[i] for i in keep] for seq in (files[0], processed))
        comparison = paired_chrf(base, alt, refs)
        work_comparison = paired_work_chrf(
            statistics(base, refs), statistics(alt, refs), [study.validation[i]["work"] for i in keep]
        )
        union = seen["e1", 512] | seen["e2", 512]
        report[str(threshold)] = {
            "actual_targets": {
                f"{m}_{s}": len({x["validation"] for x in pairs if x["train"] in ids})
                for (m, s), ids in seen.items()
            },
            "either_512": len({x["validation"] for x in pairs if x["train"] in union}),
            "without_all_potential": comparison,
            "without_all_potential_work": work_comparison,
        }
    return report


def run(study):
    study.params.update(
        {
            "min_letters_marks": 40,
            "n": 5,
            "thresholds": [0.60, 0.80, 0.90, 1.0],
            "train_mod": 53,
            "trees": 64,
            "min_leaf": 8,
            "threshold": 0.5,
        }
    )
    validation = study.validation
    manifest = study.corpus.manifest
    next(study.links("train"))
    key = fingerprint([2, manifest["fingerprint"], study.inputs, study.params])
    path = study.base / f"passages-{key[:16]}.json"
    if not path.exists():
        data = build(study, validation)
        data["train_links"] = study.inputs["links_train"]
        write_json(path, data)
    data = read_json(path)
    study.inputs["links_train"] = data["train_links"]
    sample, overlaps, within = (data.pop(k) for k in ("sample", "overlaps", "within_val"))
    study.rows("overlaps", overlaps)
    study.rows("within", within)
    predictions = study.predictions("e1")
    data["thresholds"] = {}
    for threshold in study.params["thresholds"]:
        close = [x for x in overlaps if x["sim"] >= threshold]
        targets = {x["validation"] for x in close}
        same = sum(x["train_work"] == x["val_work"] for x in close)
        subset = [r for r in validation if r["i"] in targets]
        far = [r for r in validation if r["i"] not in targets and grams(r["deva"])]

        def measure(rows):
            return chrf([predictions[r["i"]] for r in rows], [r["en"] for r in rows]) if rows else None

        stats = {
            "pairs": len(close),
            "targets": len(targets),
            "same_work_pairs": same,
            "cross_work_pairs": sum(x["train_work"] not in ("unknown", x["val_work"]) for x in close),
            "within_validation": sum(x["sim"] >= threshold for x in within),
            "e1_near": measure(subset),
            "e1_far": measure(far),
            "n_far": len(far),
            "by_work": dict(Counter(r["work"] for r in subset)),
        }
        data["thresholds"][str(threshold)] = stats
        study.metrics[f"targets_{int(100 * threshold)}"] = len(targets)
    data["exposure"] = exposure(study, overlaps)
    data["noise"] = detect_noise(study, sample, data["bounds"])
    count = study.metrics["targets_80"]
    exp = data["exposure"]["0.8"]
    study.metrics["overlap_either_512"] = exp["either_512"]
    study.metrics["delta_without_near"] = exp["without_all_potential"]["delta"]
    study.notes.append(
        f"Из {data['indexed_validation']} длинных сегментов validation у {count} есть "
        f"сосед с Jaccard ≥ 0,80 среди {data['indexed_train']} допущенных длинных train-строк. "
        f"В расписаниях до шага 512 найдено совпадение для {exp['either_512']} из них. "
        f"После исключения всех {count} выигрыш C3b над E1 составил "
        f"{study.metrics['delta_without_near']:+.4f} chrF2. "
        "Проверка шума использует синтетические искажения на неизменной выборке."
    )
    return data
