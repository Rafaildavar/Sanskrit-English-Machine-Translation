"""C4. Contrastive verse identity, perturbations and reference sensitivity."""

from collections import defaultdict
from itertools import combinations, permutations
import re
from statistics import mean

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

from ..experiments.scores import paired_chrf
from .common import gita, paired_mean

VERSIONS = ("M", "16", "18", "19", "21")
ADDRESS = re.compile(r"\b(?:[Oo] [A-ZĀĪŚṚḌṬṢ]|[Ss]aid\b|[Ss]poke\b)")
NOT = re.compile(r"\bnot\b(?!\s+(?:only|merely|just)\b)\s*", re.IGNORECASE)


def pairs(rows):
    """Greedily match disjoint, similar verses, without viewing any English."""
    grams = {}
    for row in rows:
        s = row["sa"].casefold()
        grams[row["i"]] = {s[i : i + 3] for i in range(len(s) - 2)}
    edges = []
    for a, b in combinations(rows, 2):
        if a["chapter"] != b["chapter"]:
            continue
        x, y = grams[a["i"]], grams[b["i"]]
        sim = len(x & y) / len(x | y)
        if sim < 0.8:
            edges.append((-sim, a["i"], b["i"]))
    used = set()
    for neg, i, j in sorted(edges):
        if i not in used and j not in used:
            used.update([i, j])
            yield i, j, -neg


def status(first, second):
    return int(first < second) + 0.5 * (first == second)


def contrasts(metric, rows, matched, versions=VERSIONS):
    for i, j, _ in matched:
        for correct, distractor in ((i, j), (j, i)):
            a, b = rows[correct]["versions"], rows[distractor]["versions"]
            scores = {}
            for ref in versions:
                for v in versions:
                    if v != ref:
                        scores[ref, v, True] = metric.sentence_score(a[v], [a[ref]]).score
                    scores[ref, v, False] = metric.sentence_score(b[v], [a[ref]]).score
            for u, v in permutations(versions, 2):
                active = [k for k in versions if k not in (u, v)]
                margins = {k: scores[k, u, True] - scores[k, v, False] for k in [v, *active]}
                ratio = len(a[u]) / len(b[v])
                yield {
                    "pair": i,
                    "target": correct,
                    "other": distractor,
                    "good": u,
                    "foil": v,
                    "length": 0.8 <= ratio <= 1.25,
                    "no_address": not ADDRESS.search(a[u] + " " + b[v]),
                    "margins": margins,
                }


def summarize(data, omitted=None, detail=False):
    """Keep denominators for single vs paired independent-reference decisions."""
    by_pair = defaultdict(list)
    for x in data:
        if omitted in (x["good"], x["foil"]):
            continue
        own = x["margins"][x["foil"]]
        neutral = [m for name, m in x["margins"].items() if name not in (omitted, x["foil"])]
        two = [(a + b) / 2 for a, b in combinations(neutral, 2)]
        mixed = [(a + own) / 2 for a in neutral]
        by_pair[x["pair"]].append(([own], neutral, two, mixed))
    if not by_pair:
        return None
    all_rows = [row for rows in by_pair.values() for row in rows]
    names = ("same", "one", "two", "mixed")
    result = {}
    for label, blocks in zip(names, zip(*all_rows, strict=True), strict=True):
        values = np.asarray(blocks)
        errors = int((values < 0).sum())
        ties = int((values == 0).sum())
        result[label] = {"n": values.size, "errors": errors, "rate": errors / values.size, "ties": ties}
    # Average within each contrast before resampling pairs with both verse directions.
    groups, rows = [], []
    for key, items in by_pair.items():
        groups.extend([key] * len(items))
        rows.extend([[sum(v < 0 for v in block) / len(block) for block in item] for item in items])
    means = np.array(rows)
    for a, b in ((0, 1), (2, 1), (3, 0)):
        label = f"{names[a]}_minus_{names[b]}"
        result[label] = (
            paired_mean(means[:, a] - means[:, b], groups, 5000)
            if detail
            else float(np.mean(means[:, a] - means[:, b]))
        )
    result["pairs"] = len(by_pair)
    return result


def perturbation(rows, metric):
    """Drop a single 'not' from one human version; score against other versions only."""
    data = defaultdict(list)
    for row in rows.values():
        versions = row["versions"]
        for u, text in versions.items():
            if len(NOT.findall(text)) != 1:
                continue
            altered = NOT.sub("", text)
            for v, ref in versions.items():
                if u == v:
                    continue
                a = metric.sentence_score(text, [ref]).score
                b = metric.sentence_score(altered, [ref]).score
                data["same_negator" if NOT.search(ref) else "different"].append(status(a, b))
    return {
        name: {
            "n": len(scores),
            "missed": scores.count(1),
            "ties": scores.count(0.5),
            "accuracy_half_ties": 1 - mean(scores),
        }
        for name, scores in data.items()
    }


def model_comparison(study, rows):
    e1, e2 = (study.predictions(name) for name in ("e1", "e2"))
    one, two = [[p[i] for i in rows] for p in (e1, e2)]
    metric = CHRF()
    scores, signs = {}, []
    for version in VERSIONS:
        refs = [row["versions"][version] for row in rows.values()]
        scores[version] = paired_chrf(one, two, refs)
        signs.append(
            [
                np.sign(metric.sentence_score(b, [r]).score - metric.sentence_score(a, [r]).score)
                for a, b, r in zip(one, two, refs, strict=True)
            ]
        )
    matrix = np.array(signs)
    scores["both_winners"] = int(((matrix.min(0) < 0) & (matrix.max(0) > 0)).sum())
    scores["identical_outputs"] = sum(a == b for a, b in zip(one, two, strict=True))
    return scores


def run(study):
    study.params.update(
        {
            "versions": VERSIONS,
            "trigrams": "IAST, Jaccard within chapter",
            "similarity_max_exclusive": 0.8,
            "resampling": "pair",
            "draws": 5000,
            "length_ratio": [0.8, 1.25],
            "strict_errors": True,
        }
    )
    aligned = gita(study)
    rows = {r["i"]: r for r in aligned}
    matched = list(pairs(aligned))
    study.rows(
        "verse-pairs",
        ({"left": rows[i]["id"], "right": rows[j]["id"], "jaccard": sim} for i, j, sim in matched),
    )
    summary = {
        "eligible": len(rows),
        "pairs": len(matched),
        "paired_verses": 2 * len(matched),
        "model_comparison": model_comparison(study, rows),
    }
    for name, metric in (
        ("chrf", CHRF()),
        ("chrfpp", CHRF(word_order=2)),
        ("bleu", BLEU(effective_order=True)),
    ):
        data = list(contrasts(metric, rows, matched))
        study.rows(name, data)
        main = summarize(data, detail=True)
        summary[name] = {
            "all": main,
            "signature": str(metric.get_signature()),
            "length": summarize([x for x in data if x["length"]]),
            "no_address": summarize([x for x in data if x["no_address"]]),
            "without": {v: summarize(data, v) for v in VERSIONS},
            "delete_not": perturbation(rows, metric),
        }
        for key in ("same", "one", "two", "mixed"):
            study.metrics[f"{name}_{key}_error"] = main[key]["rate"]
    c = summary["chrf"]["all"]
    study.notes.append(
        f"Сопоставили {len(rows)} стихов. В {len(matched)} парах chrF2 чаще предпочитала "
        f"другой стих, если его перевод и эталон взяли из одной версии ({c['same']['rate']:.2%}). "
        f"С одной внешней версией доля ошибок {c['one']['rate']:.2%}, "
        f"с двумя — {c['two']['rate']:.2%}."
    )
    return summary
