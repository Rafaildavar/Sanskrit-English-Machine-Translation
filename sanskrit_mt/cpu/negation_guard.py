"""Card 01, C4j. Symmetric insertion/deletion controls for reference-based negation."""

from itertools import combinations
import re

import numpy as np
from sacrebleu.metrics import CHRF

from .common import SEED, interval
from .reference_budget import CALIBRATION, PANEL, percent, selection, source

AUX = re.compile(
    r"\b(?:am|are|is|was|were|has|have|had|do|does|did|can|could|will|would|should|might|must|shall)\b(?=\s+\w)",
    re.I,
)
LITERAL = re.compile(r"\bnot\b", re.I)
OTHER = re.compile(r"\b(?:no|never|neither|nor|nothing|nobody|without)\b|n['’]t\b", re.I)
METHODS = ("one", "two", "any_negative", "any_not", "both_negative", "always_negative")


def marked(text):
    return bool(LITERAL.search(text) or OTHER.search(text))


def edit(text):
    """Return a positive/negative pair at the same auxiliary slot in both directions."""
    if "?" in text or OTHER.search(text):
        return None
    positions = list(AUX.finditer(text))
    if len(positions) != 1:
        return None
    k = positions[0].end()
    negative = list(LITERAL.finditer(text))
    if not negative:
        return dict(positive=text, negative=text[:k] + " not" + text[k:], direction="insert")
    if len(negative) != 1 or not re.match(r"\s+not\s+(?!only\b|merely\b)\w", text[k:], re.I):
        return None
    return dict(positive=text[:k] + text[negative[0].end() :], negative=text, direction="delete")


def decide(gaps, broad, literal):
    """Probability of selecting the negative text. No knowledge of edit direction."""

    def prefer(value):
        return float(value > 0) + 0.5 * (value == 0)

    joint = prefer(sum(gaps))
    return dict(
        one=sum(map(prefer, gaps)) / len(gaps),
        two=joint,
        any_negative=1.0 if any(broad) else joint,
        any_not=1.0 if any(literal) else joint,
        both_negative=1.0 if all(broad) else joint,
        always_negative=1.0,
    )


def cases(rows):
    metric = CHRF()
    for row in rows:
        for i in PANEL:
            pair = edit(row["versions"][i])
            if not pair:
                continue
            refs = {k: t for k, t in row["versions"].items() if k != i}
            deltas = {
                k: metric.sentence_score(pair["negative"], [r]).score
                - metric.sentence_score(pair["positive"], [r]).score
                for k, r in refs.items()
            }
            for a, b in combinations(refs, 2):
                signs = [marked(refs[k]) for k in (a, b)]
                p = decide([deltas[a], deltas[b]], signs, [bool(LITERAL.search(refs[k])) for k in (a, b)])
                errors = {k: v if pair["direction"] == "insert" else 1 - v for k, v in p.items()}
                yield dict(
                    verse=row["i"],
                    chapter=row["chapter"],
                    version=i,
                    refs=[a, b],
                    direction=pair["direction"],
                    signals=sum(signs),
                    errors=errors,
                )


def paired(data, group, draws=5000):
    """Pair both directions within clusters, macro-average error rates after resampling."""
    keys, index = np.unique([r[group] for r in data], return_inverse=True)
    by = np.zeros((len(keys), 2, len(METHODS) + 1))
    for j, r in zip(index, data, strict=True):
        by[j, int(r["direction"] == "insert")] += [1] + [r["errors"][k] for k in METHODS]
    rng = np.random.default_rng(SEED)
    parts = []
    for start in range(0, draws, 100):
        weight = rng.multinomial(len(keys), [1 / len(keys)] * len(keys), size=min(draws - start, 100))
        raw = (weight @ by.reshape(len(keys), -1)).reshape(len(weight), 2, -1)
        raw = raw[(raw[:, :, 0] > 0).all(1)]
        parts.append((raw[:, :, 1:] / raw[:, :, :1]).mean(1))
    estimates = np.concatenate(parts)
    base = estimates[:, METHODS.index("two")]
    return dict(
        groups=len(keys),
        valid=len(estimates),
        vs_two={k: interval(estimates[:, i] - base) for i, k in enumerate(METHODS)},
    )


def run(study):
    study.params.update(
        versions=PANEL,
        split="other 11 chapters as in C4f",
        draws=5000,
        cost="two disjoint reference versions",
        metric="mean of insertion and deletion error",
    )
    original = source(study)
    matches, exclude = selection(original)
    verses = [
        original[k]
        for a, b, _ in matches
        if not exclude[a] and original[a]["chapter"] not in CALIBRATION
        for k in (a, b)
    ]
    if len(verses) != 408:
        raise ValueError("Unexpected C4f verses")
    data = list(cases(verses))
    study.rows("choices", data)
    report = dict(verses=len(verses), methods={}, directions={})
    for key in ("delete", "insert"):
        batch = [r for r in data if r["direction"] == key]
        report["directions"][key] = dict(
            n=len(batch),
            verses=len({r["verse"] for r in batch}),
            candidates=len({(r["verse"], r["version"]) for r in batch}),
            signals=[sum(r["signals"] == n for r in batch) for n in range(3)],
        )
    for k in METHODS:
        rates = {
            direction: float(np.mean([r["errors"][k] for r in data if r["direction"] == direction]))
            for direction in ("delete", "insert")
        }
        report["methods"][k] = dict(**rates, balanced=sum(rates.values()) / 2)
    report["paired"] = {k: paired(data, k) for k in ("verse", "chapter")}
    guard = report["methods"]["any_negative"]
    plain = report["methods"]["two"]
    study.log(
        {k: v["balanced"] for k, v in report["methods"].items()},
        f"При двух эталонах и равном весе удаления и вставки доля ошибок chrF2 {percent(plain['balanced'])}, "
        f"при приоритете отрицания в любой версии {percent(guard['balanced'])}. "
        f"Для такого правила удаление даёт {percent(guard['delete'])}, вставка {percent(guard['insert'])}.",
    )
    return report
