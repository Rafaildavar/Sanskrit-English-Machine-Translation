"""Verify the paired tables offline or rebuild them from the per-sentence scores."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "history" / "sonar-qwen4"
SEED = 42
REPS = 1000


def table(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def percentiles(values):
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def paired(group, rows, metric):
    x, y = np.array(
        [[float(r["qwen3_" + metric]), float(r["qwen4_" + metric])] for r in rows]
    ).T
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite score")
    delta = y - x
    draws = np.random.default_rng(SEED).choice(delta, (REPS, len(delta)), replace=True)
    lo, hi = percentiles(draws.mean(1))
    return dict(
        group=group,
        metric=metric,
        n=len(x),
        qwen3=float(x.mean()),
        qwen4=float(y.mean()),
        delta=float(delta.mean()),
        ci95_low=lo,
        ci95_high=hi,
        wins=int(sum(delta > 0)),
        ties=int(sum(delta == 0)),
        losses=int(sum(delta < 0)),
    )


def sensitivity(rows, metric):
    """Resample whole works with replacement and weight by the sampled row count."""
    work_ids = sorted({r["work_id"] for r in rows})
    groups = [
        np.array(
            [
                float(r["qwen4_" + metric]) - float(r["qwen3_" + metric])
                for r in rows
                if r["work_id"] == work
            ]
        )
        for work in work_ids
    ]
    totals = np.array([v.sum() for v in groups])
    counts = np.array([len(v) for v in groups])
    leave_one_out = (totals.sum() - totals) / (counts.sum() - counts)
    idx = np.random.default_rng(SEED).integers(len(groups), size=(10000, len(groups)))
    draws = totals[idx].sum(1) / counts[idx].sum(1)
    lo, hi = percentiles(draws)
    return dict(
        metric=metric,
        works=len(groups),
        positive_works=int(sum(totals > 0)),
        delta=float(totals.sum() / counts.sum()),
        work_ci95_low=lo,
        work_ci95_high=hi,
        leave_one_work_out_min=float(leave_one_out.min()),
        leave_one_work_out_max=float(leave_one_out.max()),
    )


def summaries(rows):
    genres = sorted({r["genre"] for r in rows})
    works = sorted({r["work_id"] for r in rows})
    if (
        len(rows) != 300
        or len({r["sentence_id"] for r in rows}) != 300
        or len(works) != 12
        or len(genres) != 6
        or any(sum(r["genre"] == g for r in rows) != 50 for g in genres)
    ):
        raise ValueError("Sample differs from the 300 E1S rows")
    subsets = {"all": rows}
    for category, field in [
        ("reference_substring", "reference_in_demo"),
        ("same_work", "same_work_demo"),
    ]:
        subsets["without_" + category] = [r for r in rows if int(r[field]) == 0]
        subsets["with_" + category] = [r for r in rows if int(r[field]) == 1]
    subsets["different_work_no_substring"] = [
        r
        for r in rows
        if not int(r["same_work_demo"]) and not int(r["reference_in_demo"])
    ]
    subsets["treatise_no_substring"] = [
        r for r in rows if r["genre"] == "treatise" and not int(r["reference_in_demo"])
    ]
    subsets["both_under_limit"] = [
        r for r in rows if not int(r["qwen3_at_limit"]) and not int(r["qwen4_at_limit"])
    ]
    subsets["all_ten_examples"] = [r for r in rows if int(r["n_examples"]) == 10]
    subsets["no_flagged_or_commentary"] = [
        r
        for r in rows
        if not int(r["qwen4_flagged"]) and not int(r["qwen4_commentary"])
    ]

    def results(groups):
        return table(
            [
                paired(name, group, metric)
                for name, group in groups.items()
                if group
                for metric in ("bleurt", "chrf")
            ]
        )

    return {
        "summary.csv": results(subsets),
        "by_genre.csv": results(
            {g: [r for r in rows if r["genre"] == g] for g in genres}
        ),
        "by_work.csv": results(
            {g: [r for r in rows if r["work_id"] == g] for g in works}
        ),
        "work_sensitivity.csv": table(
            [sensitivity(rows, metric) for metric in ("bleurt", "chrf")]
        ),
    }


def verify(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name, digest in manifest["files"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed file " + name)
    rows = list(
        csv.DictReader(
            io.StringIO((folder / "paired_scores.csv").read_text(encoding="utf-8"))
        )
    )
    preds = [
        json.loads(line)
        for line in (folder / "predictions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    for row, pred in zip(rows, preds, strict=True):
        if any(
            row[k] != pred[k] for k in ("sentence_id", "output_sha256", "prompt_sha256")
        ):
            raise ValueError("Prediction and score mismatch")
        if pred["translation"] is None:
            if row["qwen4_commentary"] != "1":
                raise ValueError("Missing translation")
        elif (
            hashlib.sha256(pred["translation"].encode()).hexdigest()
            != row["output_sha256"]
        ):
            raise ValueError("Changed translation")
    if "recovery.jsonl" in manifest["files"]:
        fixes = [
            json.loads(line)
            for line in (folder / "recovery.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        expected = [r["sentence_id"] for r in rows if int(r["qwen4_commentary"])]
        if sorted(r["sentence_id"] for r in fixes) != sorted(expected):
            raise ValueError("Recovery IDs do not match truncated analysis")
        for r in fixes:
            if (
                r["included_in_scores"] is not False
                or hashlib.sha256(r["translation"].encode()).hexdigest()
                != r["output_sha256"]
            ):
                raise ValueError("Invalid supplemental translation")
    for record in rows:
        for metric in ("bleurt", "chrf"):
            change = float(record["qwen4_" + metric]) - float(record["qwen3_" + metric])
            if not np.isclose(
                change, float(record["delta_" + metric]), rtol=0, atol=1e-10
            ):
                raise ValueError("Invalid per-sentence difference")
    for model in ["qwen3", "qwen4"]:
        mean = np.mean([float(r[model + "_bleurt"]) for r in rows])
        key = "qwen3_bleurt_original" if model == "qwen3" else "qwen4_bleurt"
        if not np.isclose(mean, manifest[key], rtol=0, atol=1e-10):
            raise ValueError("Manifest mean differs from paired scores")
    for name, expected in summaries(rows).items():
        saved = list(
            csv.DictReader(io.StringIO((folder / name).read_text(encoding="utf-8")))
        )
        for a, b in zip(saved, csv.DictReader(io.StringIO(expected)), strict=True):
            for key, v in b.items():
                if a[key] != v and (
                    key in ("group", "metric")
                    or not np.isclose(float(a[key]), float(v), rtol=0, atol=1e-10)
                ):
                    raise ValueError(f"{name} disagrees on {key}")
    for m in ("bleurt", "chrf"):
        x = paired("all", rows, m)
        print(
            f"{m} n={x['n']}  {x['qwen3']:.6f} -> {x['qwen4']:.6f}  {x['delta']:+.6f} [{x['ci95_low']:+.6f}, {x['ci95_high']:+.6f}]"
        )
    print("All paired SONAR checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT)
    verify(parser.parse_args().folder)
