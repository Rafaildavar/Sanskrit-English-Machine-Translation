"""Card 01, C4e. Verify Sanskrit verse boundaries before combining reference controls."""

from collections import defaultdict
from itertools import product
import re

from sacrebleu.metrics import CHRF

from ..config import read_json
from .common import gita, paired_mean
from .duplicate_refs import max_similarity, switches
from .references import ADDRESS, VERSIONS, contrasts, pairs, summarize


def script(text):
    return re.sub(r"[^\u0900-\u0963]", "", text)


def grams(text):
    return {text[i : i + 3] for i in range(len(text) - 2)}


def dice(x, y):
    if not x or not y:
        raise ValueError("Sanskrit span too short")
    return 2 * len(x & y) / (len(x) + len(y))


def candidates(verses):
    """No assumed chapter, monotonicity, prior alignment or English versions."""
    plain = {i: script(v["text"]) for i, v in verses.items()}
    for n in (1, 2, 3):
        for i in sorted(plain):
            if all(j in plain for j in range(i, i + n)):
                yield (i, n), grams("".join(plain[j] for j in range(i, i + n)))


def closest(source, pool):
    query = grams(script(source))
    ranking = sorted(((dice(query, g), key) for key, g in pool.items()), reverse=True)
    (score, (i, n)), (runner_up, (j, m)) = ranking[:2]
    return dict(first_id=i, span=n, dice=score, runner_up_id=j, runner_up_span=m, margin=score - runner_up)


def verify_spans(study, by_id):
    verses = {v["id"]: v for v in read_json(study.data("gita-verse.json"))}
    pool = dict(candidates(verses))
    boundaries = []
    actual = {}
    seen = []
    for row in study.validation:
        if row["work"] != "GE07bhg":
            continue
        r = row["i"]
        hit = closest(row["deva"], pool)
        i, n = hit["first_id"], hit["span"]
        v, end = verses[i], verses[i + n - 1]
        if hit["margin"] <= 0 or v["chapter_number"] != end["chapter_number"]:
            raise ValueError("Unresolved span or chapter boundary")
        if n == 1:
            actual[r] = i
        seen.extend(range(i, i + n))
        boundaries.append(
            dict(
                row=r,
                chapter=v["chapter_number"],
                first=v["verse_number"],
                last=end["verse_number"],
                decision="retain" if n == 1 else "exclude",
                **hit,
            )
        )
    if actual != {r: v["number"] for r, v in by_id.items()} or seen != list(range(229, 459)):
        raise ValueError("Revisit verse matching before estimating reference errors")
    # Inspection showed that the sentence boundary falls INSIDE 6.23.
    # Record both the nearest integral spans and this finer-grained check.
    parts = verses[256]["text"].split("।", 1)
    if len(parts) != 2 or (verses[256]["chapter_number"], verses[256]["verse_number"]) != (6, 23):
        raise ValueError("Missing half-verse")
    joined = {
        21: "".join(verses[j]["text"] for j in range(253, 256)) + parts[0],
        22: parts[1] + verses[257]["text"],
    }
    for b in boundaries:
        r = b["row"]
        if r in joined:
            if b["span"] < 2:
                raise ValueError("Both partial spans must be excluded")
            b["adjusted_dice"] = dice(grams(script(study.validation[r]["deva"])), grams(script(joined[r])))
            b["adjusted"] = {21: "6.20-6.22 + 6.23a", 22: "6.23b + 6.24"}[r]
    return dict(
        candidates=len(pool),
        book=len(verses),
        rows=len(boundaries),
        total_verses=len(seen),
        retained=len(actual),
        boundaries=boundaries,
    )


def filter_rows(data, similarity, cutoff, clean_all=False):
    return [
        x
        for x in data
        if x["length"]
        and x["no_address"]
        and similarity[x["pair"]]["max_english"] < cutoff
        and similarity[x["pair"]]["across_verses"] < cutoff
        and (not clean_all or not similarity[x["pair"]]["any_formula"])
    ]


def metrics(data):
    summary = summarize(data)
    if summary is None:
        return None
    return {key: summary[key] for key in ("same", "one", "two")}


def by_pair(rows, matched, data, clean, similarity):
    records, kept = defaultdict(list), defaultdict(list)
    for r in data:
        records[r["pair"]].append(r)
    for r in clean:
        kept[r["pair"]].append(r)
    return [
        dict(
            chapter=rows[i]["chapter"],
            left=rows[i]["verse"],
            right=rows[j]["verse"],
            row_a=i,
            row_b=j,
            jaccard_sa=sim,
            **similarity[i],
            all=metrics(records[i]),
            joint=metrics(kept[i]),
        )
        for i, j, sim in matched
    ]


def pair_average(pair_rows):
    kept = [p["joint"] for p in pair_rows if p["joint"]]
    return {
        label + "_minus_one": paired_mean([x[label]["rate"] - x["one"]["rate"] for x in kept], draws=5000)
        for label in ("same", "two")
    }


def illustrate(data, rows):
    """Two post-hoc examples, one change in each direction, identified without publishing texts."""
    results = []
    for chapter, verse, other, good, foil, first, second in (
        (7, 15, 20, "16", "19", "21", "18"),
        (11, 6, 22, "21", "18", "M", "16"),
    ):
        [r] = [
            r
            for r in data
            if (
                rows[r["target"]]["chapter"],
                rows[r["target"]]["verse"],
                rows[r["other"]]["verse"],
                r["good"],
                r["foil"],
            )
            == (chapter, verse, other, good, foil)
        ]
        a, b = r["margins"][first], r["margins"][second]
        results.append(
            dict(
                chapter=chapter,
                verse=verse,
                other=other,
                good=good,
                foil=foil,
                first=first,
                second=second,
                margin_first=a,
                margin_second=b,
                margin_mean=(a + b) / 2,
            )
        )
    return results


def run(study):
    study.params.update(
        versions=VERSIONS,
        metric="chrF2",
        ngrams=3,
        boundary="unconstrained max Dice across 1-3 verses",
        length_ratio=[0.8, 1.25],
        no_formula=ADDRESS.pattern,
        max_english_exclusive=0.8,
        sensitivities=[0.7, 0.9],
        resampling="verse pair",
        draws=5000,
    )
    aligned = gita(study)
    rows = {r["i"]: r for r in aligned}
    audit = verify_spans(study, rows)
    matched = list(pairs(aligned))
    similarity = {}
    for i, j, _ in matched:
        a, b = rows[i]["versions"].values(), rows[j]["versions"].values()
        similarity[i] = dict(
            max_english=max(max_similarity(a), max_similarity(b)),
            across_verses=max(max_similarity([x, y]) for x, y in product(a, b)),
            any_formula=any(ADDRESS.search(t) for t in (*a, *b)),
        )
    score = CHRF()
    data = list(contrasts(score, rows, matched))
    clean = filter_rows(data, similarity, 0.8)

    def adjacent(record):
        return any(
            abs(idx - b["row"]) == 1
            for idx in (record["target"], record["other"])
            for b in audit["boundaries"]
            if b["span"] > 1
        )

    joint = summarize(clean, detail=True)
    pair_rows = by_pair(rows, matched, data, clean, similarity)
    study.rows("joint-decisions", clean)
    study.rows("verse-boundaries", audit["boundaries"])
    study.rows("pair-scores", pair_rows)
    weak = {r["row"] for r in audit["boundaries"] if r["dice"] < 0.5}
    result = {
        "audit": audit,
        "signature": str(score.get_signature()),
        "pairs": pair_rows,
        "baseline": summarize(data, detail=True),
        "joint": joint,
        "pair_average": pair_average(pair_rows),
        "example_switches": illustrate(clean, rows),
        "switches": switches(clean),
        "without_version": {v: summarize(clean, v, detail=True) for v in VERSIONS},
        "english_cutoff": {
            str(x): summarize(filter_rows(data, similarity, x), detail=True)
            for x in study.params["sensitivities"]
        },
        "no_formula_in_all_ten": summarize(filter_rows(data, similarity, 0.8, True), detail=True),
        "without_neighbors_of_merges": summarize([x for x in clean if not adjacent(x)], detail=True),
        "without_weak_alignments": summarize(
            [x for x in clean if not {x["target"], x["other"]} & weak], detail=True
        ),
    }
    study.log(
        {
            "rows": audit["rows"],
            "one_to_one": audit["retained"],
            "joint_pairs": joint["pairs"],
            "joint_contrasts": joint["same"]["n"],
            **{k + "_error": joint[k]["rate"] for k in ("same", "one", "two")},
            **{k: joint[k]["delta"] for k in ("same_minus_one", "two_minus_one")},
        },
        f"Проверили {audit['rows']} строк по санскриту, однозначных номеров {audit['retained']}. "
        f"После совместного контроля на {joint['pairs']} парах ошибка chrF2 с общей версией "
        f"{joint['same']['rate']:.2%}, с одним внешним эталоном {joint['one']['rate']:.2%}, "
        f"с двумя {joint['two']['rate']:.2%}.",
    )
    return result
