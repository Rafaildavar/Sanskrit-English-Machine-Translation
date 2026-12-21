"""C4b. Sensitivity to duplicate readings, chapters and a replacement panel."""

from collections import Counter
from itertools import combinations, permutations
import re

from sacrebleu.metrics import CHRF

from ..config import read_json
from ..corpus import normalize
from .common import gita
from .references import VERSIONS, contrasts, pairs, summarize


def letters(text):
    return re.sub("[^a-z]", "", text.casefold())


def max_similarity(texts):
    grams = []
    for text in texts:
        text = letters(text)
        grams.append({text[i : i + 5] for i in range(len(text) - 4)})
    return max(len(a & b) / max(1, len(a | b)) for a, b in combinations(grams, 2))


def switches(data):
    """Treat each of two neutral references as the first one in turn."""
    counts = Counter()
    for x in data:
        external = [m for k, m in x["margins"].items() if k != x["foil"]]
        for a, b in permutations(external, 2):
            c = (a + b) / 2
            counts["n"] += 1
            if a < 0 and c >= 0:
                counts["resolved"] += 1
            elif a >= 0 and c < 0:
                counts["introduced"] += 1
    return dict(counts)


def run(study):
    panel = ("M", "16", "19", "20", "21")
    study.params.update(
        {
            "original": VERSIONS,
            "alternative": panel,
            "metric": "chrF2",
            "similarity_max_exclusive": 0.8,
            "resampling": "pair",
            "draws": 5000,
        }
    )
    aligned = gita(study)
    rows = {r["i"]: r for r in aligned}
    selected = list(pairs(aligned))
    alt = {
        x["verse_id"]: normalize(x["description"])
        for x in read_json(study.data("gita-translation.json"))
        if x["lang"] == "english" and x["author_id"] == 20
    }
    exact, normalized = [], []
    max_sim = {}
    missing = set()
    for i, r in rows.items():
        a = r["versions"]
        if len(set(a.values())) < len(a):
            exact.append(i)
        if len({letters(x) for x in a.values()}) < len(a):
            normalized.append(i)
        max_sim[i] = max_similarity(a.values())
        text = alt.get(r["number"], "")
        if not text or "no translation is available" in text.casefold():
            missing.add(i)
        else:
            a["20"] = text
    original = list(contrasts(CHRF(), rows, selected))
    kept = [(i, j, sim) for i, j, sim in selected if not {i, j} & missing]
    replaced = list(contrasts(CHRF(), rows, kept, panel))

    def subset(pred):
        return [r for r in original if pred(r["target"]) and pred(r["other"])]

    def clean_panel(i):
        return max_similarity([rows[i]["versions"][k] for k in panel]) < 0.8

    filtered = [t for t in replaced if clean_panel(t["target"]) and clean_panel(t["other"])]
    outside = subset(lambda i: rows[i]["chapter"] != 8)
    clean = subset(lambda i: max_sim[i] < 0.8)
    baseline = summarize(original, detail=True)
    result = {
        "n": len(rows),
        "exact_duplicates": len(exact),
        "exact_by_chapter": dict(Counter(rows[i]["chapter"] for i in exact)),
        "ascii_letters_duplicates": len(normalized),
        "high_similarity": sum(v >= 0.8 for v in max_sim.values()),
        "available_in_alternative": len(rows) - len(missing),
        "original": baseline,
        "outside_chapter_8": summarize(outside, detail=True),
        "below_jaccard_80": summarize(clean, detail=True),
        "original_on_available_pairs": summarize(subset(lambda i: i not in missing), detail=True),
        "alternative": summarize(replaced, detail=True),
        "alternative_below_jaccard_80": summarize(filtered, detail=True),
        "excluding_chapter": {
            str(k): summarize(subset(lambda i: rows[i]["chapter"] != k))
            for k in sorted({r["chapter"] for r in aligned})
        },
        "second_reference_switches": switches(original),
        "pairs": [
            {
                "chapter": rows[i]["chapter"],
                "a": rows[i]["verse"],
                "b": rows[j]["verse"],
                "jaccard_sa": sim,
                "max_english": max(max_sim[i], max_sim[j]),
            }
            for i, j, sim in selected
        ],
    }
    # Revisit the illustrative 6.6 / 6.7 pair separately from greedy matching.
    by_key = {(r["chapter"], r["verse"]): r["versions"] for r in aligned}
    a, b = by_key[6, 6], by_key[6, 7]
    metric = CHRF()
    result["example_6_6_vs_6_7"] = {
        ref: {
            "correct": metric.sentence_score(a["16"], [a[ref]]).score,
            "distractor": metric.sentence_score(b["M"], [a[ref]]).score,
        }
        for ref in VERSIONS
        if ref != "16"
    }
    for name in ("outside_chapter_8", "below_jaccard_80", "alternative", "alternative_below_jaccard_80"):
        for comp in ("same_minus_one", "two_minus_one"):
            study.metrics[f"{name}_{comp}"] = result[name][comp]["delta"]
    reduced = result["outside_chapter_8"]
    study.notes.append(
        f"В {len(exact)} стихах две исходные версии дословно совпали. "
        f"Без главы 8 осталось {reduced['pairs']} пар. "
        f"Один внешний эталон дал {reduced['one']['rate']:.2%} ошибок, "
        f"среднее по двум — {reduced['two']['rate']:.2%}. "
        "Состав стихов задан по санскриту до фильтрации совпадений."
    )
    return result
