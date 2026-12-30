"""Score frozen translations with Google's BLEURT-20 on CPU, without API access."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

BLEURT_REV = "cebe7e6f996b40910cfaa520a63db47807e3bf5c"


def pair_hash(row):
    fields = [row[k] for k in ("sentence_id", "reference", "translation")]
    return hashlib.sha256(
        json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def run(rows, dest, cache):
    import pandas as pd
    import tensorflow as tf
    from sanskrit_mt.contrastive.evaluate import get_scorer

    if not rows or len(set(r["sentence_id"] for r in rows)) != len(rows):
        raise ValueError("Expected distinct sentence IDs")
    frame = pd.DataFrame(rows)
    print("Pairs", len(frame), flush=True)
    scorer = get_scorer(cache, frame)
    result = {
        "metric": "Google BLEURT-20",
        "revision": BLEURT_REV,
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "scorer": type(scorer).__name__,
        "batch_check": getattr(scorer, "pilot_batching_check", None),
        "rows": [],
    }
    started = time.monotonic()
    for i in range(0, len(rows), 64):
        group = rows[i : i + 64]
        scores = scorer.score(
            references=[r["reference"] for r in group],
            candidates=[r["translation"] for r in group],
            batch_size=8,
        )
        for row, score in zip(group, scores, strict=True):
            if not np.isfinite(score):
                raise ValueError("Non-finite score")
            result["rows"].append(
                {
                    "sentence_id": row["sentence_id"],
                    "pair_sha256": pair_hash(row),
                    "bleurt": float(score),
                }
            )
        print(
            "Scored",
            len(result["rows"]),
            "in",
            round(time.monotonic() - started, 1),
            "seconds",
            flush=True,
        )
    dest.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "BLEURT-20",
        len(rows),
        np.mean([r["bleurt"] for r in result["rows"]]),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pairs", type=Path, help="Local JSONL with sentence_id, reference, translation"
    )
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/bleurt"))
    args = parser.parse_args()
    run(
        [json.loads(r) for r in args.pairs.read_text(encoding="utf-8").splitlines()],
        args.dest,
        args.cache,
    )


if __name__ == "__main__":
    main()
