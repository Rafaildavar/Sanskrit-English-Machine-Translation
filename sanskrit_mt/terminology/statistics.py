from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tracking import tracked_run
import mlflow

from ..config import file_sha256, fingerprint, read_jsonl, write_json

SYSTEMS = ("b1", "frequency", "context")
DECISIONS = {"correct": True, "incorrect": False, "undetermined": None}


def load_work_links(path: Path | None) -> dict:
    return {row["id"]: row["work_id"] for row in read_jsonl(path) if row["work_id"]} if path else {}


def _rate(labels) -> dict:
    labels = list(labels)
    scored = [label for label in labels if label is not None]
    correct = sum(scored)
    return {
        "correct": correct, "denominator": len(scored), "undetermined": len(labels) - len(scored),
        "accuracy": correct / len(scored) if scored else None,
    }


def _paired(rows: list[dict], system: str, groups: dict, baseline: str) -> dict:
    differences = [
        (row["id"], int(row[system]) - int(row[baseline]))
        for row in rows if row[system] is not None and row[baseline] is not None
    ]
    if not differences:
        return {"denominator": 0, "difference": None, "ci95": None}
    by_work = all(identifier in groups for identifier, _ in differences)
    by_work = by_work and len({groups[identifier] for identifier, _ in differences}) >= 10
    totals = Counter()
    sizes = Counter()
    for identifier, delta in differences:
        group = groups[identifier] if by_work else identifier
        totals[group] += delta
        sizes[group] += 1
    keys = sorted(sizes)
    values = np.asarray([totals[key] for key in keys])
    counts = np.asarray([sizes[key] for key in keys])
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(keys), size=(2000, len(keys)))
    scores = values[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "denominator": len(differences), "difference": float(values.sum() / counts.sum()),
        "ci95": np.quantile(scores, [0.025, 0.975]).tolist(),
        "cluster": "work" if by_work else "segment", "clusters": len(keys), "replicates": len(scores), "seed": 42,
    }


def compare_labels(rows: list[dict], groups: dict, systems=SYSTEMS) -> dict:
    """Compare adjudicated or proxy labels on common occurrences."""
    baseline, *variants = systems
    shared = [row for row in rows if all(row[system] is not None for system in systems)]
    return {
        "sample_size": len(rows), "common_denominator": len(shared),
        "conditions": {system: _rate(row[system] for row in rows) for system in systems},
        "conditions_on_common_sample": {system: _rate(row[system] for row in shared) for system in systems},
        f"paired_vs_{baseline}": {system: _paired(shared, system, groups, baseline) for system in variants},
        "oracle_any_candidate": _rate(row["oracle"] for row in rows),
    }


def score_experts(work: Path, key_path: Path, annotations: Path, work_links: Path | None) -> None:
    key = {row["occurrence_id"]: row for row in read_jsonl(key_path)}
    if not key:
        raise ValueError("Expected the private key of a nonempty expert task")
    default_key = next(iter(key.values()))["selected"]
    systems = SYSTEMS if set(default_key) == set(SYSTEMS) else tuple(default_key)
    if any(set(source["selected"]) != set(systems) for source in key.values()):
        raise ValueError("Expected the same translation conditions for every occurrence")
    votes = defaultdict(Counter)
    seen = set()
    for row in read_jsonl(annotations):
        occurrence, option, annotator, label = (
            row[name] for name in ("occurrence_id", "option_id", "annotator", "label")
        )
        if occurrence not in key or option not in key[occurrence]["options"] or label not in DECISIONS:
            raise ValueError(f"Unknown reviewed occurrence, option, or label: {row}")
        if (occurrence, option, annotator) in seen:
            raise ValueError(f"Duplicate annotation for {occurrence}, {option}, {annotator}")
        seen.add((occurrence, option, annotator))
        votes[occurrence, option][label] += 1

    rows = []
    disagreements = options_scored = options_total = 0
    for occurrence, source in key.items():
        choices = {}
        for option in source["options"]:
            options_total += 1
            tally = votes[occurrence, option]
            correct, incorrect = tally["correct"], tally["incorrect"]
            disagreements += correct > 0 and incorrect > 0
            label = None if correct == incorrect else correct > incorrect
            options_scored += label is not None
            choices[option] = label
        oracle = True if any(choices.values()) else None if None in choices.values() else False
        rows.append({
            "id": source["id"], "oracle": oracle,
            **{system: choices[option] for system, option in source["selected"].items()},
        })

    identity = {
        "expert_key_sha256": file_sha256(key_path), "annotations_sha256": file_sha256(annotations),
        "work_links_sha256": file_sha256(work_links) if work_links else None,
        "resolution": "majority of decisive labels; ties, absent votes and only undetermined votes are missing",
    }
    directory = work / "terminology" / f"expert-results-{fingerprint(identity)[:16]}"
    if (directory / "metrics.json").exists():
        print(directory)
        return
    with tracked_run(
        "Экспертная проверка значения целевого термина", stage="terms-expert-eval",
        config=identity, rationale=(
            "Считаем сохранение смысла выделенного употребления. Эксперты видят "
            "случайный порядок и могут признать эквивалентный парафраз. "
            "Для парных сравнений берём общий знаменатель определённых ответов."
        ),
    ) as note:
        report = {
            **identity, "run_id": note.stem, "annotation_responses": len(seen), "options": options_total,
            "options_scored": options_scored, "options_with_disagreement": disagreements,
            **compare_labels(rows, load_work_links(work_links), systems),
        }
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "metrics.json", report)
        mlflow.log_artifact(str(directory / "metrics.json"))
        mlflow.log_metrics({
            "sample_size": len(rows), "common_denominator": report["common_denominator"],
            "options_scored": options_scored, "options_with_disagreement": disagreements,
            **{f"{system}_sense_accuracy": result["accuracy"]
               for system, result in report["conditions"].items() if result["accuracy"] is not None},
        })
        with note.open("a", encoding="utf-8") as file:
            file.write(
                f"\n## Результат\n\nПолучено {len(seen)} ответов. Общий знаменатель "
                f"для {len(systems)} условий {report['common_denominator']}. Вариантов с разногласиями {disagreements}.\n"
            )
    print(directory)
