"""Join frozen API outputs, audited Qwen3 results and independent BLEURT scores."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
from sacrebleu.metrics import CHRF

from .analyze import REPS, SEED, summaries, table, verify
from .prepare import (
    BASE,
    MODEL,
    SCORES_SHA,
    SOURCE_SHA,
    build_prompt,
    load_source,
    reconstruct,
    sha,
)
from .score_bleurt import BLEURT_REV, pair_hash

ARMS = ("qwen3", "qwen4")
CHRF_SENT = CHRF(char_order=6, word_order=0, beta=2)


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def load_run(source, checkpoint_dir):
    records = load_source(source)
    pairs = {arm: [] for arm in ARMS}
    predictions = []
    for i, r in enumerate(records):
        prompt = reconstruct(r)
        item = json.loads((checkpoint_dir / f"{i:03d}.json").read_bytes())
        steps = item["steps"]
        sid = r["sentence_id"]
        if not (
            item["done"]
            and item["sentence_id"] == sid
            and item["requested"] == MODEL
            and item["n_examples"] == prompt["n_examples"]
            and 1 <= len(steps) <= 2
            and len(steps) == 1 + bool(steps[0]["flags"])
        ):
            raise ValueError(f"{sid} checkpoint mismatch")
        demos = r["retrieved_examples"][: prompt["n_examples"]]
        for j, s in enumerate(steps):
            text = build_prompt(r["source_text"], demos, strict=bool(j))
            if (
                s["model"] != MODEL
                or sha(text) != s["prompt_sha256"]
                or s["reasoning_tokens"] not in (0, None)
            ):
                raise ValueError(f"{sid} model or prompt mismatch")
        last = steps[-1]
        answer = last["output"]
        commentary = answer.lower().startswith(("thinking process:", "<think>"))
        predictions.append(
            dict(
                sentence_id=sid,
                prompt_sha256=prompt["prompt_sha256"],
                n_examples=prompt["n_examples"],
                utc=last["utc"],
                output_sha256=sha(answer),
                translation=None if commentary else answer,
                finish_reason=last["finish_reason"],
                flags=last["flags"],
                attempts=len(steps),
                prompt_tokens=sum(s["prompt_tokens"] for s in steps),
                completion_tokens=sum(s["completion_tokens"] for s in steps),
            )
        )
        for arm, hyp in zip(ARMS, (r["final_output"], answer), strict=True):
            pairs[arm].append(
                dict(
                    sentence_id=sid,
                    reference=r["reference_translation"],
                    translation=hyp,
                )
            )
    return records, pairs, predictions


def read_scores(path, pairs):
    raw = json.loads(path.read_bytes())
    if raw["metric"] != "Google BLEURT-20" or raw["revision"] != BLEURT_REV:
        raise ValueError("Unexpected BLEURT revision")
    if raw["batch_check"] and raw["batch_check"]["max_abs_error"] > 1e-5:
        raise ValueError("Length batching check failed")
    scores = []
    for pair, row in zip(pairs, raw.pop("rows"), strict=True):
        if (
            row["sentence_id"] != pair["sentence_id"]
            or row["pair_sha256"] != pair_hash(pair)
            or not math.isfinite(row["bleurt"])
        ):
            raise ValueError("BLEURT pair mismatch")
        scores.append(row["bleurt"])
    return scores, raw


def assemble(records, pairs, predictions, old_csv, bleurt):
    if hashlib.sha256(old_csv.read_bytes()).hexdigest() != SCORES_SHA:
        raise ValueError("Unexpected original E1S score file")
    with old_csv.open(encoding="utf-8", newline="") as src:
        previous = {r["sentence_id"]: r for r in csv.DictReader(src) if r["k"] == "10"}
    rows = []
    for i, (r, p) in enumerate(zip(records, predictions, strict=True)):
        sid = r["sentence_id"]
        old = previous[sid]
        if (
            old["reference_translation"] != r["reference_translation"]
            or old["final_output"] != r["final_output"]
            or r["flags_after_retry"]
            or r["flags_before_retry"]
        ):
            raise ValueError(f"{sid} baseline mismatch")
        scores = [
            CHRF_SENT.sentence_score(
                pairs[arm][i]["translation"], [r["reference_translation"]]
            ).score
            for arm in ARMS
        ]
        original = float(old["BLEURT"])
        if (
            abs(scores[0] - float(old["chrF"])) > 1e-9
            or abs(original - bleurt["qwen3"][i]) > 1e-4
        ):
            raise ValueError(f"{sid} baseline score mismatch")
        k = p["n_examples"]
        demos = r["retrieved_examples"][:k]
        overlap = any(
            r["reference_translation"].lower().strip() in v["target"].lower()
            for v in demos
        )
        # On these frozen rows the document IDs already equal their P3 work IDs.
        same = r["work_id"] in r["retrieved_document_ids"][:k]
        rows.append(
            dict(
                sentence_id=sid,
                genre=r["genre"],
                work_id=r["work_id"],
                n_examples=k,
                same_work_demo=int(same),
                reference_in_demo=int(overlap),
                qwen3_bleurt=original,
                qwen3_bleurt_recheck=bleurt["qwen3"][i],
                qwen4_bleurt=bleurt["qwen4"][i],
                delta_bleurt=bleurt["qwen4"][i] - original,
                qwen3_chrf=scores[0],
                qwen4_chrf=scores[1],
                delta_chrf=scores[1] - scores[0],
                qwen3_at_limit=int(r["truncated"]),
                qwen4_at_limit=int(p["finish_reason"] == "length"),
                qwen4_retried=int(p["attempts"] > 1),
                qwen4_flagged=int(bool(p["flags"])),
                qwen4_commentary=int(p["translation"] is None),
                prompt_sha256=p["prompt_sha256"],
                output_sha256=p["output_sha256"],
            )
        )
    return rows


def publish(dest, rows, predictions, checks, recovery=None):
    dest.mkdir(parents=True, exist_ok=True)
    files = {
        "predictions.jsonl": jsonl(predictions),
        "paired_scores.csv": table(rows),
        **summaries(rows),
    }
    if recovery is not None:
        files["recovery.jsonl"] = recovery.read_text(encoding="utf-8")
    for name, value in files.items():
        (dest / name).write_bytes(value.encode())
    baseline = np.array([r["qwen3_bleurt"] for r in rows])
    recheck = np.array([r["qwen3_bleurt_recheck"] for r in rows])
    api = np.array([r["qwen4_bleurt"] for r in rows])
    manifest = dict(
        source_commit=BASE,
        source_sha256=SOURCE_SHA,
        source_scores_sha256=SCORES_SHA,
        experiment="E1S",
        k=10,
        prompt="P3_fixed_v2",
        retriever="SONAR",
        n=len(rows),
        baseline="Qwen/Qwen3-4B",
        api_model=MODEL,
        provider="NeuralDeep",
        first_completion_utc=min(p["utc"] for p in predictions),
        last_completion_utc=max(p["utc"] for p in predictions),
        n_recovery_excluded=0
        if recovery is None
        else len(files["recovery.jsonl"].splitlines()),
        temperature=0,
        max_tokens=384,
        requests=sum(p["attempts"] for p in predictions),
        tokens={
            key: sum(p[key] for p in predictions)
            for key in ("prompt_tokens", "completion_tokens")
        },
        examples=dict(sorted(Counter(r["n_examples"] for r in rows).items())),
        counts={
            k: sum(r[k] for r in rows)
            for k in (
                "same_work_demo",
                "reference_in_demo",
                "qwen3_at_limit",
                "qwen4_at_limit",
                "qwen4_retried",
                "qwen4_flagged",
                "qwen4_commentary",
            )
        },
        qwen3_bleurt_original=float(baseline.mean()),
        qwen3_bleurt_recheck=float(recheck.mean()),
        qwen3_max_absolute_error=float(np.max(abs(baseline - recheck))),
        qwen4_bleurt=float(api.mean()),
        rechecked_delta=float(np.mean(api - recheck)),
        qwen4_zero_if_flagged=float(
            np.mean([0.0 if r["qwen4_flagged"] else r["qwen4_bleurt"] for r in rows])
        ),
        qwen4_zero_if_flagged_or_commentary=float(
            np.mean(
                [
                    0.0
                    if r["qwen4_flagged"] or r["qwen4_commentary"]
                    else r["qwen4_bleurt"]
                    for r in rows
                ]
            )
        ),
        bleurt=checks,
        versions={key: version(key) for key in ("sacrebleu", "numpy")},
        bootstrap=dict(seed=SEED, paired_draws=REPS, work_draws=10000),
        files={k: sha(v) for k, v in files.items()},
    )
    (dest / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    verify(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--recovery",
        type=Path,
        help="Optional separate recovery.jsonl, excluded from metrics",
    )
    parser.add_argument("--baseline", type=Path, help="E1S_scores_per_sentence.csv")
    parser.add_argument(
        "--scores", type=Path, help="Directory with qwen3.json and qwen4.json"
    )
    parser.add_argument(
        "--export-pairs", action="store_true", help="Only write local inputs for BLEURT"
    )
    args = parser.parse_args()
    records, pairs, preds = load_run(args.source, args.checkpoints)
    if args.export_pairs:
        args.dest.mkdir(exist_ok=True, parents=True, mode=0o700)
        for k, v in pairs.items():
            (args.dest / (k + "-private.jsonl")).write_text(jsonl(v), encoding="utf-8")
        return
    if not (args.scores and args.baseline):
        parser.error("Provide --scores and --baseline or use --export-pairs")
    bleurt, checks = {}, {}
    for arm in ARMS:
        bleurt[arm], checks[arm] = read_scores(
            args.scores / (arm + ".json"), pairs[arm]
        )
    rows = assemble(records, pairs, preds, args.baseline, bleurt)
    publish(args.dest, rows, preds, checks, args.recovery)


if __name__ == "__main__":
    main()
