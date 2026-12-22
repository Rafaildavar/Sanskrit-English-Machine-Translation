"""Card 01, C4f. Buy a second outside reference for uncertain verse decisions."""

from collections import Counter, defaultdict
from itertools import permutations
import re

import numpy as np
from sacrebleu.metrics import CHRF

from ..config import read_json
from ..corpus import normalize
from .common import SEED, interval
from .duplicate_refs import max_similarity
from .references import contrasts, pairs
from .verse_audit import script

PANEL = ("16", "18", "19", "20", "21")
CALIBRATION = tuple(range(5, 12))
QUANTILES = (10, 25, 50)
PLACEHOLDER = re.compile(
    r"(?:there is )?no (?:changes needed|(?:such )?translation\b.*)|this is not a sentence, so there is nothing to fix",
    re.I,
)


def percent(rate):
    return f"{rate:.2%}".replace(".", ",")


def incomplete(text):
    return not text or PLACEHOLDER.fullmatch(text.rstrip(".")) is not None


def source(study):
    result = {}
    for v in read_json(study.data("gita-verse.json")):
        i = v["id"]
        result[i] = dict(
            i=i, chapter=v["chapter_number"], verse=v["verse_number"], sa=script(v["text"]), versions={}
        )
    counts = Counter()
    for r in read_json(study.data("gita-translation.json")):
        label = str(r["author_id"])
        if r["lang"] != "english" or label not in PANEL:
            continue
        row = result[r["verse_id"]]["versions"]
        if label in row:
            raise ValueError("Repeated version ID")
        text = normalize(r["description"])
        row[label] = text
        counts[label, text] += 1
    if len(result) != 701 or {v["chapter"] for v in result.values()} != set(range(1, 19)):
        raise ValueError("Unexpected Gita edition")
    for row in result.values():
        versions = row["versions"]
        if versions.keys() != set(PANEL) or len(row["sa"]) < 3:
            raise ValueError("Missing version or short Sanskrit reading")
        row["placeholder"] = [k for k, s in versions.items() if incomplete(s)]
        row["repeated"] = [k for k, s in versions.items() if not incomplete(s) and counts[k, s] > 1]
        row["near"] = max_similarity(versions.values()) >= 0.8
    return result


def selection(rows):
    # Match first. No verse is re-paired after English exclusions.
    selected = list(pairs(list(rows.values())))
    exclusions = {}
    for i, j, _ in selected:
        exclusions[i] = [k for k in ("placeholder", "repeated", "near") if rows[i][k] or rows[j][k]]
    return selected, exclusions


def unpack(items, rows):
    """Enumerate all six orders of the three references outside both candidates."""
    output = defaultdict(list)
    for r in items:
        external = [m for k, m in r["margins"].items() if k != r["foil"]]
        if len(external) != 3:
            raise ValueError("Expected three external versions")
        for a, b, c in permutations(external):
            for key, x in (
                ("unit", r["pair"]),
                ("chapter", rows[r["target"]]["chapter"]),
                ("matched", r["length"] and r["no_address"]),
                ("same", r["margins"][r["foil"]]),
                ("first", a),
                ("second", b),
                ("third", c),
            ):
                output[key].append(x)
    return {k: np.asarray(v) for k, v in output.items()}


def subset(data, use):
    return {k: x[use] for k, x in data.items()}


def policy(one, two, ask):
    """Integrate random ties or a fractional boundary; ask uses only the first signal."""
    return one + ask * (two - one)


def costs(one, two, ask):
    rate = float(np.mean(ask))
    err = policy(one, two, ask)
    return dict(
        n=len(one),
        extra=rate,
        errors=float(err.sum()),
        rate=float(err.mean()),
        random_rate=float(policy(one, two, rate).mean()),
        fixed=float((ask * np.maximum(one - two, 0)).sum()),
        introduced=float((ask * np.maximum(two - one, 0)).sum()),
    )


def resample(labels, quantities, statistics, draws=5000):
    """Resample clusters. Match the baseline's spend again inside each draw."""
    unique, index = np.unique(labels, return_inverse=True)
    by_group = np.stack([np.bincount(index, weights=v) for v in quantities], axis=1)
    rng = np.random.default_rng(SEED)
    parts = []
    for start in range(0, draws, 100):
        sample = rng.integers(len(unique), size=(min(100, draws - start), len(unique)))
        parts.append(statistics(*by_group[sample].sum(1).T))
    return dict(
        n=len(labels),
        clusters=len(unique),
        draws=draws,
        delta=float(statistics(*by_group.sum(0))),
        ci95=interval(np.concatenate(parts)),
    )


def paired_cost(one, two, ask, labels):
    return resample(
        labels,
        [np.ones(len(one)), two - one, ask, ask * (two - one)],
        lambda n, delta, k, change: change / n - delta * k / (n * n),
    )


def paired_change(before, after, labels):
    return resample(labels, [np.ones(len(before)), after - before], lambda n, d: d / n)


def evaluate(d, limits, *, detail=False):
    a, b, c = d["first"], d["second"], d["third"]
    margins = {"same": d["same"], "one": a, "two": (a + b) / 2, "three": (a + b + c) / 3}
    err = {k: (x < 0).astype(float) for k, x in margins.items()}
    keys = np.unique(d["unit"])
    chapters = np.unique(d["chapter"])
    out = dict(
        pairs=len(keys),
        chapters=len(chapters),
        comparisons=len(a) // 6,
        orders=len(a),
        fixed={
            k: dict(errors=int(x.sum()), rate=float(x.mean()), ties=int((margins[k] == 0).sum()))
            for k, x in err.items()
        },
    )
    one, two, three = err["one"], err["two"], err["three"]
    out["selective"] = {k: costs(one, two, np.abs(a) <= v) for k, v in limits.items()}
    ask = np.abs(a) <= limits["25"]
    selected = policy(one, two, ask)
    conflict = np.sign(a) != np.sign(b)
    out["third"] = costs(two, three, conflict)
    out["discarded_third_fixes"] = int(((three < two) & ~conflict).sum())
    if detail:
        out["paired"] = {}
        for group in ("unit", "chapter"):
            labels = d[group]
            out["paired"][group] = {
                "selective_minus_random": paired_cost(one, two, ask, labels),
                "selective_minus_one": paired_change(one, selected, labels),
                "selective_minus_two": paired_change(two, selected, labels),
                "two_minus_one": paired_change(one, two, labels),
                "third_minus_random": paired_cost(two, three, conflict, labels),
            }
        out["by_chapter"] = {}
        out["omit"] = {}
        for ch in chapters:
            keep = d["chapter"] == ch
            out["by_chapter"][str(ch)] = dict(
                pairs=len(np.unique(d["unit"][keep])),
                n=int(keep.sum()),
                one=int(one[keep].sum()),
                two=int(two[keep].sum()),
                three=int(three[keep].sum()),
                adaptive=int(selected[keep].sum()),
                queries=int(ask[keep].sum()),
            )
            out["omit"][str(ch)] = costs(one[~keep], two[~keep], ask[~keep])
    return out


def run(study):
    study.params.update(
        metric="chrF2",
        panel=PANEL,
        calibration=CALIBRATION,
        quantiles=QUANTILES,
        draws=5000,
        similarity_max_exclusive=0.8,
        ties="C4: first loses strictly",
    )
    rows = source(study)
    matched, exclude = selection(rows)
    items = list(contrasts(CHRF(), rows, matched, PANEL))
    study.rows("comparisons", items)
    observations = unpack(items, rows)
    calibration = np.isin(observations["chapter"], CALIBRATION)
    clean = ~np.isin(observations["unit"], [i for i, v in exclude.items() if v])
    possible = ~np.isin(observations["unit"], [i for i, v in exclude.items() if "placeholder" in v])
    dev = subset(observations, clean & calibration)
    limits = {str(q): float(np.percentile(np.abs(dev["first"]), q)) for q in QUANTILES}
    splits = {
        "calibration": calibration & clean,
        "evaluation": ~calibration & clean,
        "with_duplicates": ~calibration & possible,
        "raw_audit": ~calibration,
        "matched": ~calibration & clean & observations["matched"],
    }
    report = {
        k: evaluate(subset(observations, m), limits, detail=k in ("evaluation", "matched"))
        for k, m in splits.items()
    }
    report["thresholds"] = limits
    report["audit"] = {
        "verses": len(rows),
        "pairs": len(matched),
        "excluded_verses": {
            str(i): {k: r[k] for k in ("chapter", "verse", "placeholder", "repeated", "near")}
            for i, r in rows.items()
            if r["placeholder"] or r["repeated"] or r["near"]
        },
        "matched": [
            dict(
                chapter=rows[i]["chapter"],
                left=rows[i]["verse"],
                right=rows[j]["verse"],
                similarity=sim,
                excluded=exclude[i],
            )
            for i, j, sim in matched
        ],
    }
    test = report["evaluation"]
    fixed = test["fixed"]
    adaptive = test["selective"]["25"]
    study.log(
        {
            "pairs": test["pairs"],
            "cutoff": limits["25"],
            "ask": adaptive["extra"],
            "selective_error": adaptive["rate"],
            "random_error": adaptive["random_rate"],
            **{k + "_error": v["rate"] for k, v in fixed.items()},
        },
        f"На {test['pairs']} парах в {test['chapters']} главах доля ошибок с одним внешним эталоном "
        f"{percent(fixed['one']['rate'])}, с двумя {percent(fixed['two']['rate'])}. "
        f"Второй запрашивался в {percent(adaptive['extra'])} решений. Доля ошибок {percent(adaptive['rate'])}, "
        f"при случайном выборе с той же частотой {percent(adaptive['random_rate'])}.",
    )
    return report
