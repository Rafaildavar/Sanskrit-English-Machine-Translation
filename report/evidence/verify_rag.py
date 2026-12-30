"""Verify the Qwen test comparisons without model weights, references or API access."""

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "rag"
SYSTEMS = ("E0", "E1_5", "E1_10", "E2_5", "E2_10", "E1S_5", "E1S_10", "Q4")
BASE = "E1S_10"


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def corpus_checks():
    """Rebuild corpus BLEU and chrF2 from the pooled SacreBLEU counts."""
    rows = read("p0-corpus.csv")
    lookup = {(r["condition"], int(r["k"])): r for r in rows}
    assert len(lookup) == len(rows) == 23
    for r in rows:
        counts = np.array([int(r[f"bleu_{j}"]) for j in range(10)])
        hyp_len, ref_len = counts[:2]
        precision = counts[2:6] / counts[6:]
        assert np.all(precision > 0)
        bleu = 100 * np.exp(min(0, 1 - ref_len / hyp_len) + np.log(precision).mean())
        hyp, ref, common = (
            np.array([int(r[f"char_{j}"]) for j in range(18)]).reshape(6, 3).T
        )
        p, recall = np.mean(common / hyp), np.mean(common / ref)
        chrf = 500 * p * recall / (4 * p + recall)
        assert abs(bleu - float(r["bleu"])) < 1e-8
        assert abs(chrf - float(r["chrf"])) < 1e-8
        if r["bleurt"]:
            assert (
                abs(float(r["bleurt_sum"]) / int(r["scored"]) - float(r["bleurt"]))
                < 1e-10
            )
    assert int(lookup["T10", 30]["scored"]) == 98
    assert int(lookup["T11", 5]["scored"]) == 63
    assert int(lookup["S4b", 5]["scored"]) == 18
    assert round(float(lookup["S1", 5]["chrf"]), 2) == 31.41
    assert round(float(lookup["T01", 0]["chrf"]), 2) == 25.34
    return len(rows)


def contrast(rows, label, left, right, score):
    """Report unrounded paired differences and both choices of sampling unit."""
    a, b = np.array(
        [[float(r[left + "_" + score]), float(r[right + "_" + score])] for r in rows]
    ).T
    delta = b - a
    assert np.isfinite(delta).all()
    draws = np.random.default_rng(42).choice(delta, (1000, len(delta)), replace=True)
    lo, hi = np.quantile(draws.mean(1), [0.025, 0.975])
    item = dict(
        sample=label,
        baseline=left,
        comparison=right,
        metric=score,
        n=len(rows),
        baseline_mean=a.mean(),
        comparison_mean=b.mean(),
        delta=delta.mean(),
        paired_low=lo,
        paired_high=hi,
        wins=int(sum(delta > 0)),
        ties=int(sum(delta == 0)),
        losses=int(sum(delta < 0)),
    )
    works = sorted({r["work"] for r in rows})
    groups = [delta[[r["work"] == w for r in rows]] for w in works]
    counts = np.array([len(g) for g in groups])
    totals = np.array([g.sum() for g in groups])
    item.update(works=len(works), positive_works=int(sum(totals > 0)))
    if len(works) >= 2:
        ids = np.random.default_rng(42).integers(len(works), size=(10000, len(works)))
        sampled = totals[ids].sum(1) / counts[ids].sum(1)
        low, high = np.quantile(sampled, [0.025, 0.975])
        omitted = (totals.sum() - totals) / (counts.sum() - counts)
        item.update(
            work_low=low, work_high=high, omit_min=omitted.min(), omit_max=omitted.max()
        )
    return item


def summarize(rows):
    for engine in SYSTEMS:
        yield dict(
            system=engine,
            n=len(rows),
            **{
                m: float(np.mean([float(r[engine + "_" + m]) for r in rows]))
                for m in ("chrf", "bleurt")
            },
            **{
                m: sum(int(r[engine + "_" + m]) for r in rows)
                for m in ("retries", "flags", "at_limit")
            },
        )


def comparisons(rows):
    for left, right in [
        ("E0", "E1_5"),
        ("E0", "E1_10"),
        ("E0", "E2_10"),
        ("E0", BASE),
        ("E1_5", "E2_5"),
        ("E1_10", "E2_10"),
        ("E1_10", BASE),
        ("E1_5", "E1_10"),
        ("E2_5", "E2_10"),
        ("E1S_5", BASE),
    ]:
        for score in ("bleurt", "chrf"):
            yield contrast(rows, "all", left, right, score)
    groups = {
        "all": rows,
        "no_literal": [r for r in rows if not int(r["literal"])],
        "no_normalized": [r for r in rows if not int(r["normalized"])],
        "literal": [r for r in rows if int(r["literal"])],
        "same_work": [r for r in rows if int(r["same_work"])],
        "other_works": [r for r in rows if not int(r["same_work"])],
        "other_works_no_literal": [
            r for r in rows if not int(r["same_work"]) and not int(r["literal"])
        ],
        "treatise_no_literal": [
            r for r in rows if r["genre"] == "treatise" and not int(r["literal"])
        ],
    }
    for genre in sorted({r["genre"] for r in rows}):
        groups[genre] = [r for r in rows if r["genre"] == genre]
    for label in ("no_literal", "no_normalized"):
        for score in ("bleurt", "chrf"):
            yield contrast(groups[label], label, "E0", BASE, score)
    for label, subset in groups.items():
        for score in ("bleurt", "chrf"):
            yield contrast(subset, label, BASE, "Q4", score)


def compare(records, name):
    for calculated, saved in zip(records, read(name), strict=True):
        assert set(calculated) == {k for k, v in saved.items() if v}
        for k, v in calculated.items():
            if isinstance(v, str):
                assert v == saved[k], (name, k)
            else:
                assert abs(float(saved[k]) - v) < 1e-9, (name, k)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active.")
    count = corpus_checks()
    rows = read("p3-paired.csv")
    info = json.loads((DATA / "provenance.json").read_bytes())
    assert len(rows) == len({r["sentence_id"] for r in rows}) == 300
    assert len({r["work"] for r in rows}) == 12
    assert sorted(Counter(r["genre"] for r in rows).values()) == [50] * 6
    assert Counter(int(r["examples"]) for r in rows) == {7: 2, 8: 3, 9: 3, 10: 292}
    assert sum(int(r["same_work"]) for r in rows) == 132
    assert sum(int(r["literal"]) for r in rows) == 9
    assert sum(int(r["normalized"]) for r in rows) == 14
    assert all(int(r["literal"]) <= int(r["normalized"]) for r in rows)
    assert sum(int(r["in_p0"]) for r in rows) == 5
    assert sum(int(r["commentary"]) for r in rows) == 1
    assert info["p0"]["raw_baseline_rows"] == 200 and info["p0"]["unique_ids"] == 100
    assert (
        info["p0"]["genres"]["Unknown"] == 37 and info["p0"]["accepted_unknown"] == 16
    )
    assert (
        info["p0"]["genres"]["Religious"] == 18
        and info["p0"]["accepted_religious"] == 5
    )
    assert info["p0"]["works"] == 12
    similarity = info["p0"]["religious_similarity"]
    assert (
        similarity["religious_documents"] == 8
        and similarity["sampled_sentences"] == 2000
    )
    assert round(similarity["within_document"], 3) == 0.541
    assert round(similarity["between_documents"], 3) == 0.408
    (mlp,) = [
        r
        for r in read("classifier.csv")
        if r["model"] == "MLP" and r["split"] == "test"
    ]
    assert int(mlp["n"]) == 3500 and float(mlp["accuracy_argmax"]) == 0.758
    assert round(float(mlp["macro_f1_argmax"]), 3) == 0.633
    assert int(mlp["accepted_n"]) == 2156 and float(mlp["coverage_at_0.80"]) == 0.616
    assert info["p3"]["available_baseline_ids"] == 600
    assert round(info["p3"]["all_e0_bleurt"], 5) == 0.45198
    assert (
        abs(
            sum(float(r["Q4_bleurt"]) for r in rows if not int(r["commentary"])) / 300
            - 0.5188646030426025
        )
        < 1e-9
    )
    means = list(summarize(rows))
    compare(means, "p3-means.csv")
    contrasts = list(comparisons(rows))
    compare(contrasts, "p3-contrasts.csv")
    assert [round(r["bleurt"], 5) for r in (means[0], means[-2], means[-1])] == [
        0.45124,
        0.50426,
        0.52014,
    ]
    print(
        f"RAG: {count} corpus rows, {len(means)} systems on 300 matched IDs, {len(contrasts)} paired comparisons verified."
    )


if __name__ == "__main__":
    main()
