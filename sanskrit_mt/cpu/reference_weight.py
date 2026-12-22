"""Card 01, C4i. Can lexical IDF approximate a second reference?"""

from collections import Counter
from functools import lru_cache
from itertools import combinations
import math
import re

import numpy as np
from sacrebleu.metrics import CHRF

from .common import ascii_text
from .reference_budget import CALIBRATION, PANEL, paired_change, percent, selection, source
from .references import NOT, contrasts

METHODS = ("chrf", "chrfpp", "idf", "blend")


def words(text):
    return re.findall("[a-z]+", ascii_text(text).casefold())


def lexical(rows):
    df = Counter()
    for r in rows:
        df.update({w for s in r["versions"].values() for w in words(s)})
    n = len(rows)
    if not n:
        raise ValueError("Missing IDF calibration verses")

    @lru_cache(maxsize=5000)
    def vector(s):
        xs = {w: count * (1 + math.log((1 + n) / (1 + df[w]))) for w, count in Counter(words(s)).items()}
        norm = math.sqrt(sum(v * v for v in xs.values()))
        return {w: v / norm for w, v in xs.items()}

    def score(a, b):
        x, y = vector(a), vector(b)
        return 100 * math.fsum(v * y.get(w, 0) for w, v in x.items())

    return score


def combine(chrf, chrfpp, cos):
    return dict(chrf=chrf, chrfpp=chrfpp, idf=cos, blend=(chrf + cos) / 2)


def comparisons(rows, selected, score):
    original = contrasts(CHRF(), rows, selected, PANEL)
    other = contrasts(CHRF(word_order=2), rows, selected, PANEL)
    for r, t in zip(original, other, strict=True):
        if any(t[k] != r[k] for k in r if k != "margins"):
            raise ValueError("Mismatched contrasts")
        yes = rows[r["target"]]
        good = yes["versions"][r["good"]]
        bad = rows[r["other"]]["versions"][r["foil"]]
        metrics = {}
        for k, m in r["margins"].items():
            ref = yes["versions"][k]
            metrics[k] = combine(m, t["margins"][k], score(good, ref) - score(bad, ref))
        yield dict(r, chapter=yes["chapter"], margins=metrics)


def error(margin):
    return (margin < 0).astype(float) + 0.5 * (margin == 0)


def negative(rows, score):
    a = CHRF()
    b = CHRF(word_order=2)
    result = []
    for r in rows:
        for label, s in r["versions"].items():
            if len(NOT.findall(s)) != 1:
                continue
            changed = NOT.sub("", s)
            for k, ref in r["versions"].items():
                if k == label:
                    continue

                def delta(metric):
                    return metric.sentence_score(s, [ref]).score - metric.sentence_score(changed, [ref]).score

                result.append(
                    dict(
                        verse=r["i"],
                        same=bool(NOT.search(ref)),
                        **combine(delta(a), delta(b), score(s, ref) - score(changed, ref)),
                    )
                )
    parts = {}
    for key in ("all", "same", "different"):
        items = [r for r in result if key == "all" or r["same"] == (key == "same")]
        labels = [r["verse"] for r in items]
        parts[key] = dict(verses=len(set(labels)), n=len(items), methods={})
        for method in METHODS:
            margins = np.array([r[method] for r in items])
            parts[key]["methods"][method] = dict(
                prefer_deletion=int((margins < 0).sum()),
                ties=int((margins == 0).sum()),
                rate=float(error(margins).mean()),
            )
        parts[key]["blend_minus_chrf"] = paired_change(
            error(np.array([r["chrf"] for r in items])), error(np.array([r["blend"] for r in items])), labels
        )
    return parts


def evaluate(items):
    labels = [r["pair"] for r in items]
    chapters = [r["chapter"] for r in items]
    result = dict(pairs=len(set(labels)), n=len(items), methods={})
    values = {}
    for key in METHODS:
        v = np.array([[m[key] for m in r["margins"].values()] for r in items])
        if not all(next(iter(r["margins"])) == r["foil"] for r in items) or v.shape[1] != 4:
            raise ValueError("Expected foil version followed by three external versions")
        margins = {
            "same": v[:, :1],
            "one": v[:, 1:],
            "two": np.stack([(v[:, a] + v[:, b]) / 2 for a, b in combinations((1, 2, 3), 2)], 1),
        }
        current = {}
        for name, z in margins.items():
            values[key, name] = error(z).mean(1)
            current[name] = dict(
                n=z.size, losses=int((z < 0).sum()), ties=int((z == 0).sum()), rate=float(error(z).mean())
            )
        current["same_minus_one"] = paired_change(values[key, "one"], values[key, "same"], labels)
        current["vs_chrf"] = {
            name: paired_change(values["chrf", name], values[key, name], labels) for name in margins
        }
        result["methods"][key] = current
    result["by_chapter"] = paired_change(values["chrf", "one"], values["blend", "one"], chapters)
    result["blend_one_minus_chrf_two"] = paired_change(values["chrf", "two"], values["blend", "one"], labels)
    result["blend_style_change"] = paired_change(
        values["chrf", "same"] - values["chrf", "one"],
        values["blend", "same"] - values["blend", "one"],
        labels,
    )
    return result


def run(study):
    study.params.update(
        calibration=CALIBRATION,
        methods=METHODS,
        versions=PANEL,
        idf="1+log((N+1)/(df+1))",
        tie="half",
        draws=5000,
    )
    rows = source(study)
    matched, bad = selection(rows)
    clean = [r for r in rows.values() if not (r["repeated"] or r["near"] or r["placeholder"])]
    calibration = [r for r in clean if r["chapter"] in CALIBRATION]
    selected = [(i, j, s) for i, j, s in matched if not bad[i] and rows[i]["chapter"] not in CALIBRATION]
    evaluation = [rows[i] for a, b, _ in selected for i in (a, b)]
    if {r["chapter"] for r in evaluation} & {r["chapter"] for r in calibration} or len(selected) != 204:
        raise ValueError("Changed C4f split")
    score = lexical(calibration)
    items = list(comparisons(rows, selected, score))
    study.rows("contrasts", items)
    report = dict(
        calibration=len(calibration),
        evaluation=len(evaluation),
        main=evaluate(items),
        matched=evaluate([r for r in items if r["length"] and r["no_address"]]),
        negatives=negative(evaluation, score),
    )
    totals = report["main"]["methods"]
    a, b = totals["chrf"], totals["blend"]
    study.log(
        {k + "_" + mode: v[mode]["rate"] for k, v in totals.items() for mode in ("same", "one", "two")},
        f"204 пары, один внешний эталон. Доля ошибок chrF2 {percent(a['one']['rate'])}, "
        f"после добавления косинуса по словам {percent(b['one']['rate'])}. "
        f"При двух эталонах chrF2 даёт {percent(a['two']['rate'])}. "
        "Цена ничьей равна половине ошибки.",
    )
    return report
