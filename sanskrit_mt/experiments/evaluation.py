"""Validation-only selection, frozen test inference, and benchmark reports."""

import itertools
import math
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import mlflow
from tracking import tracked_run

from ..catalog import link_works
from ..config import file_sha256, fingerprint, read_json, read_jsonl, write_json, write_jsonl
from ..corpus import normalize, prepare_corpus
from ..nllb import choose_device, pinned_model, tokenizer_for
from ..terminology.lexicon import Lexicon, usage_dict
from ..terminology.statistics import compare_labels
from . import CONDITIONS
from .data import TARGET_LEMMAS, TermInputs, segment_rows, transform_rows
from .scores import paired_chrf, split_links, translation_scores
from .training import experiment_root, load_adapter, predict, read_run


def extension_selection(config, work, corpus):
    """Select the overall finalist and extension budget using validation alone."""
    root = experiment_root(config, work, corpus)
    directories = {condition: root / "runs" / condition for condition in CONDITIONS}
    missing = [condition for condition, path in directories.items() if not (path / "main.json").is_file()]
    if missing:
        raise ValueError(f"Finish the six main conditions before selection: {', '.join(missing)}")
    mains = {condition: read_run(path, "main")[0] for condition, path in directories.items()}
    for condition, main in mains.items():
        if (
            main["condition"] != condition or main["steps"] != config["experiments"]["steps"]
            or not corpus.matches_prepared(main) or main["smoke"]
        ):
            raise ValueError(f"Invalid main run for {condition}")
    if len({main["validation"]["ids_sha256"] for main in mains.values()}) != 1:
        raise ValueError("Main runs used different validation IDs")
    if len({mains[key]["train_ids_sha256"] for key in ("control", "e3", "e4", "e5")}) != 1:
        raise ValueError("Control, E3, E4 and E5 must have identical train schedules")
    if mains["e4"]["lexicon_sha256"] != mains["e5"]["lexicon_sha256"]:
        raise ValueError("E4 and E5 must share one verified lexicon")
    finalist = max(CONDITIONS[1:], key=lambda key: mains[key]["validation"]["corpus"]["chrf"])
    document = mains[finalist]["validation"]["document_chrf"]["chrf"]
    threshold = config["benchmark"]["chrf"]
    return {
        "finalist": finalist, "validation_document_chrf": document, "threshold": threshold,
        "extension_conditions": ["control", finalist] if document is None or document <= threshold else [],
        "mains": {key: value["run_fingerprint"] for key, value in mains.items()},
    }


def freeze_experiments(config, work: Path, lexicon: Path):
    """Freeze the final checkpoints, controls, primary claims and source-only term sample."""
    corpus, _ = prepare_corpus(config, work)
    root = experiment_root(config, work, corpus)
    freeze_path = root / "freeze.json"
    if freeze_path.is_file():
        _read_freeze(freeze_path, corpus)
        print(freeze_path)
        return
    selection = extension_selection(config, work, corpus)
    runs = {f"{condition}@main": digest for condition, digest in selection["mains"].items()}
    digest = file_sha256(lexicon)
    main, _ = read_run(root / "runs" / "e5", "main")
    if main["lexicon_sha256"] != digest:
        raise ValueError("Use the same verified lexicon as E4 and E5")
    phase = "main"
    for condition in selection["extension_conditions"]:
        directory = root / "runs" / condition
        if not (directory / "extended.json").is_file():
            raise ValueError(f"Validation rule requires --extend for {selection['extension_conditions']}")
        extended, _ = read_run(directory, "extended")
        if (
            extended["steps"] != config["experiments"]["extended_steps"]
            or extended["condition"] != condition or not corpus.matches_prepared(extended)
        ):
            raise ValueError(f"Invalid extended run for {condition}")
        runs[f"{condition}@extended"] = extended["run_fingerprint"]
        phase = "extended"
    test_ids, occurrences = [], []
    lex = Lexicon(lexicon, corpus)
    for row in corpus.rows("test"):
        identifier = corpus.id(row)
        test_ids.append(identifier)
        uses = [use for use in lex.forms.find(normalize(row["sanskrit"])) if use.lemma in TARGET_LEMMAS]
        for _, group in itertools.groupby(uses, key=lambda use: (use.start, use.end)):
            matches = list(group)
            if len(matches) == 1:
                occurrences.append(usage_dict(identifier, matches[0]))
    sample = sorted(occurrences, key=lambda row: fingerprint([42, row]))[:100]
    required = list(dict.fromkeys([
        "control@main", "e4@main", "e5@main",
        *(f"{value['condition']}@main" for value in config["benchmark"]["slices"].values()),
        f"control@{phase}", f"{selection['finalist']}@{phase}",
    ]))
    identity = {
        **corpus.prepared_identity(), "test_ids_sha256": fingerprint(test_ids), "test_segments": len(test_ids),
        "runs": runs, "required_test_runs": required, "lexicon_sha256": digest, "term_sample": sample,
        "benchmark": config["benchmark"], "validation_selection": selection, "finalist_phase": phase,
    }
    freeze = {**identity, "freeze_id": fingerprint(identity)}
    with tracked_run(
        "Фиксация пяти экспериментов перед test", stage="lora-freeze",
        config={"freeze_id": freeze["freeze_id"], "selection": selection},
        rationale="Фиксируем гипотезы, чекпойнты и выбранные по санскриту употребления до генерации на test.",
    ):
        mlflow.log_dict(freeze, "freeze.json")
        with TemporaryDirectory(dir=root) as scratch:
            file = Path(scratch) / "freeze.json"
            write_json(file, freeze)
            file.replace(freeze_path)
    print(freeze_path)
    print("Required test runs:", ", ".join(required))


def _read_freeze(path, corpus):
    freeze = read_json(path)
    body = {key: value for key, value in freeze.items() if key != "freeze_id"}
    if not corpus.matches_prepared(freeze) or freeze["freeze_id"] != fingerprint(body):
        raise ValueError("Frozen experiment manifest is invalid")
    return freeze


def test_experiment(config, work: Path, condition: str, *, extended, lexicon, device_name):
    """Translate the complete official test split with one approved frozen adapter."""
    corpus, _ = prepare_corpus(config, work)
    root = experiment_root(config, work, corpus)
    freeze = _read_freeze(root / "freeze.json", corpus)
    phase = "extended" if extended else "main"
    label = f"{condition}@{phase}"
    if label not in freeze["runs"]:
        raise ValueError(f"{label} is not in the frozen experiment manifest")
    manifest, checkpoint = read_run(root / "runs" / condition, phase)
    if manifest["run_fingerprint"] != freeze["runs"][label]:
        raise ValueError(f"Checkpoint changed for {label}")
    if manifest["lexicon_sha256"] != (file_sha256(lexicon) if lexicon else None):
        raise ValueError(f"Use the training lexicon for {label}, if one was used")
    device = choose_device(device_name)
    if device.type != "cuda":
        raise ValueError("Use CUDA to match the frozen validation inference precision")
    result = root / "test" / label
    if (result / "manifest.json").is_file():
        _test_predictions(result, freeze, label)
        print(result)
        return
    links = link_works(config, work, ("test",)) / "work_links.jsonl"
    rows = list(corpus.rows("test"))
    if fingerprint([corpus.id(row) for row in rows]) != freeze["test_ids_sha256"]:
        raise ValueError("Unexpected official test IDs")
    with tracked_run(
        f"Test · {label}", stage="lora-test", config={"freeze_id": freeze["freeze_id"], "run": label},
        rationale="Оцениваем закреплённый адаптер на всех официальных test ID.",
        log_system_metrics=True,
    ) as note:
        terms = TermInputs(lexicon, corpus, condition == "e5") if lexicon else None
        segmented = segment_rows(rows, corpus, config["segmentation"], root / "segment-cache", device) if condition == "e3" else None
        tokenizer = tokenizer_for(config, pinned_model(config, work, weights=False))
        transformed = transform_rows(rows, corpus, tokenizer, config, terms=terms, segmented=segmented)
        model = load_adapter(config, work, device, checkpoint)
        predictions = predict(config, model, tokenizer, transformed)
        scores = translation_scores(rows, predictions, corpus, links, freeze["benchmark"])
        result.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=result.parent) as scratch:
            temp = Path(scratch) / "test"
            temp.mkdir()
            path = temp / "predictions.jsonl"
            write_jsonl(path, predictions)
            write_json(temp / "manifest.json", {
                "run_id": note.stem, "training_run_id": manifest["run_id"], "label": label,
                "freeze_id": freeze["freeze_id"], "run_fingerprint": manifest["run_fingerprint"],
                "predictions_sha256": file_sha256(path), "metrics": scores,
            })
            mlflow.log_artifacts(str(temp))
            mlflow.log_metric("test_chrf", scores["corpus"]["chrf"])
            temp.rename(result)
    print(result)


def _test_predictions(directory, freeze, label):
    manifest = read_json(directory / "manifest.json")
    path = directory / "predictions.jsonl"
    if (
        manifest["freeze_id"] != freeze["freeze_id"] or manifest["label"] != label
        or manifest["run_fingerprint"] != freeze["runs"][label]
        or manifest["predictions_sha256"] != file_sha256(path)
    ):
        raise ValueError(f"Test predictions disagree with the frozen manifest: {label}")
    records = list(read_jsonl(path))
    if fingerprint([record["id"] for record in records]) != freeze["test_ids_sha256"]:
        raise ValueError(f"Test IDs are missing or out of order: {label}")
    return manifest, records


def _paper_results(path, freeze, manifests, ids, groups, exact_work):
    if path is None:
        return {}, {}
    data = read_json(path)
    if data["freeze_id"] != freeze["freeze_id"]:
        raise ValueError("External scores are for a different test freeze")
    results, segment_scores = {}, {}
    for entry in data["scores"]:
        system, metric, scope = (entry[key] for key in ("system", "metric", "scope"))
        if metric not in {"chrf", "bleurt", "gemba"} or (scope != "all" and scope not in freeze["benchmark"]["slices"]):
            raise ValueError(f"Unknown metric or scope: {metric} {scope}")
        protocol = data["protocols"][metric]
        if not protocol["version"] or not protocol["source"] or not protocol["aggregation"] or protocol["scale"] != "0-100":
            raise ValueError(f"Incomplete 0–100 protocol provenance for {metric}")
        if metric == "gemba" and not re.fullmatch(r"[0-9a-fA-F]{64}", protocol.get("prompt_sha256", "")):
            raise ValueError("A GEMBA protocol needs the exact prompt hash")
        if entry["predictions_sha256"] != manifests[system]["predictions_sha256"]:
            raise ValueError(f"Scoring input changed for {system}")
        expected = ids if scope == "all" else [identifier for identifier in ids if groups.get(identifier) == scope]
        if entry["ids_sha256"] != fingerprint(expected) or not expected:
            raise ValueError(f"Scored IDs differ for {system} {scope}")
        key = (system, metric, scope)
        if key in results:
            raise ValueError(f"Duplicate external score: {key}")
        value = float(entry["value"])
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite score for {key}")
        if "segment_scores" in entry:
            scores = entry["segment_scores"]
            if set(scores) != set(expected) or any(not math.isfinite(item) for item in scores.values()):
                raise ValueError(f"Segment scores do not match {key}")
            segment_scores[key] = [scores[identifier] for identifier in expected]
            if protocol["aggregation"] == "mean of segment scores" and not math.isclose(value, mean(scores.values()), abs_tol=0.005):
                raise ValueError(f"Aggregate and segment scores differ for {key}")
        comparable = (
            protocol.get("paper_equivalent") is True
            and (scope == "all" or exact_work.get(scope))
            and (metric != "gemba" or (
                protocol.get("judge") == "Gemini 3.1 Flash Lite" and protocol.get("reference_based") is True
            ))
            and (metric != "bleurt" or protocol.get("checkpoint") == "BLEURT-20")
        )
        results[key] = {"value": value, "n": len(expected), "protocol": protocol, "comparable": bool(comparable)}
    return results, segment_scores


def _paired_means(base, treatment):
    import numpy as np

    deltas = np.asarray(treatment) - np.asarray(base)
    rng = np.random.default_rng(42)
    means = [float(deltas[rng.integers(len(deltas), size=len(deltas))].mean()) for _ in range(2000)]
    return {"delta": float(deltas.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist(), "n": len(deltas)}


def _comparison(external, segment_scores, system, metric, scope, threshold, control):
    measured = external.get((system, metric, scope), {})
    baseline = segment_scores.get((control, metric, scope))
    variant = segment_scores.get((system, metric, scope))
    comparable = measured.get("comparable", False)
    return {
        "published": threshold, "measured": measured.get("value"), "protocol": measured.get("protocol"),
        "delta_vs_paper": measured["value"] - threshold if comparable else None,
        "status": ("exceeded" if measured["value"] > threshold else "not_exceeded") if comparable else "unverified",
        "paired_vs_control": _paired_means(baseline, variant) if baseline and variant else None,
    }


def _term_tasks(directory, rows, preds, freeze, lex):
    systems = ["control@main", "e4@main", "e5@main"]
    tasks, key, labels = [], [], []
    for usage in freeze["term_sample"]:
        identifier = usage["id"]
        row = rows[identifier]
        occurrence = fingerprint(usage)
        translations = {system: preds[system][identifier] for system in systems}
        options = {
            text: fingerprint([42, occurrence, text])[:16] for text in dict.fromkeys(translations.values())
        }
        shuffled = [{"option_id": option, "english": text} for text, option in options.items()]
        random.Random(int(occurrence[:16], 16)).shuffle(shuffled)
        tasks.append({
            **{name: usage[name] for name in ("start", "end", "form")}, "occurrence_id": occurrence,
            "sanskrit": normalize(row["sanskrit"]), "options": shuffled,
        })
        key.append({
            "occurrence_id": occurrence, "id": identifier, "options": list(options.values()),
            "selected": {system: options[text] for system, text in translations.items()},
        })
        lemma = usage["lemma"]
        sense = lex.reference_sense(lemma, normalize(row["english"]))
        group = {system: lex.equivalent(lemma, sense, text) if sense else None for system, text in translations.items()}
        labels.append({"id": identifier, **group, "oracle": any(group.values()) if sense else None})
    for name, records in (("expert-tasks", tasks), ("expert-key", key), ("proxy-labels", labels)):
        write_jsonl(directory / f"{name}.jsonl", records)
    return labels, systems


def score_experiments(config, work, lexicon, paper_scores=None, bleurt_checkpoint=None):
    """Report frozen test outcomes and export blinded tasks for term-sense evaluation."""
    corpus, _ = prepare_corpus(config, work)
    root = experiment_root(config, work, corpus)
    freeze = _read_freeze(root / "freeze.json", corpus)
    if file_sha256(lexicon) != freeze["lexicon_sha256"]:
        raise ValueError("Use the frozen lexicon")
    sources = root / "test"
    missing = [key for key in freeze["required_test_runs"] if not (sources / key / "manifest.json").exists()]
    if missing:
        raise ValueError(f"Complete the frozen test runs: {', '.join(missing)}")
    available = [key for key in freeze["runs"] if (sources / key / "manifest.json").exists()]
    manifests, predictions = {}, {}
    for label in available:
        manifests[label], records = _test_predictions(sources / label, freeze, label)
        predictions[label] = {row["id"]: row["prediction"] for row in records}
    rows = {corpus.id(row): row for row in corpus.rows("test")}
    ids = list(rows)
    links_path = link_works(config, work, ("test",)) / "work_links.jsonl"
    links = split_links(links_path, set(ids))
    exact_work = _verified_author_works(links_path, links, work, freeze["benchmark"])
    reference = {key: normalize(row["english"]) for key, row in rows.items()}
    external, segment_scores = _paper_results(paper_scores, freeze, manifests, ids, links, exact_work)
    local_bleurt = {}
    if bleurt_checkpoint:
        from bleurt.score import BleurtScorer

        scorer = BleurtScorer(str(bleurt_checkpoint))
        refs = [reference[key] for key in ids]
        for label in available:
            scores = scorer.score(references=refs, candidates=[predictions[label][key] for key in ids])
            if len(scores) != len(ids) or not all(math.isfinite(value) for value in scores):
                raise ValueError(f"Invalid BLEURT results for {label}")
            local_bleurt[label] = dict(zip(ids, scores, strict=True))
    phase = freeze["finalist_phase"]
    finalist = f"{freeze['validation_selection']['finalist']}@{phase}"
    overall_control = f"control@{phase}"
    overall = {
        "finalist": finalist, "control": overall_control, "local_chrf": _paired(
            predictions, reference, ids, overall_control, finalist,
        ),
        "paper": {
            metric: _comparison(external, segment_scores, finalist, metric, "all", freeze["benchmark"][metric], overall_control)
            for metric in ("chrf", "bleurt", "gemba")
        },
    }
    slices = {}
    for scope, hypothesis in freeze["benchmark"]["slices"].items():
        system = f"{hypothesis['condition']}@main"
        subset = [key for key in ids if links.get(key) == scope]
        slices[scope] = {
            "title": hypothesis["title"], "system": system, "n": len(subset), "matches_author_file": exact_work[scope],
            "ids_sha256": fingerprint(subset), "local_chrf": _paired(predictions, reference, subset, "control@main", system),
            "paper_gemba": _comparison(external, segment_scores, system, "gemba", scope, hypothesis["gemba"], "control@main"),
            "local_bleurt": _paired_means(
                [local_bleurt["control@main"][key] for key in subset], [local_bleurt[system][key] for key in subset],
            ) if local_bleurt and subset else None,
        }
    identity = {
        "freeze_id": freeze["freeze_id"], "predictions": {label: item["predictions_sha256"] for label, item in manifests.items()},
        "paper_scores_sha256": file_sha256(paper_scores) if paper_scores else None,
        "local_bleurt_checkpoint": _checkpoint_identity(bleurt_checkpoint) if bleurt_checkpoint else None,
        "work_links_sha256": file_sha256(links_path),
    }
    output = root / "reports" / fingerprint(identity)[:16]
    if (output / "report.json").is_file():
        print(output)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tracked_run(
        "Итоги Mitrasaṃgraha · общие метрики и срезы", stage="lora-score", config=identity,
        rationale="Сравниваем закреплённые условия на одинаковых ID и записываем сопоставимость с публикацией.",
    ) as note, TemporaryDirectory(dir=output.parent) as scratch:
        temp = Path(scratch) / "report"
        temp.mkdir()
        labels, systems = _term_tasks(temp, rows, predictions, freeze, Lexicon(lexicon, corpus))
        shutil.copyfile(links_path, temp / "work-links.jsonl")
        report = {
            **identity, "run_id": note.stem, "test_ids_sha256": freeze["test_ids_sha256"],
            "overall": overall, "slices": slices, "terms_proxy": compare_labels(labels, links, systems),
            "test_runs": manifests, "results_vs_main_control": {
                key: _paired(predictions, reference, ids, "control@main", key) for key in available if key.endswith("@main")
                and key != "control@main"
            },
        }
        if local_bleurt:
            report["local_bleurt_raw"] = {key: mean(value.values()) for key, value in local_bleurt.items()}
            write_json(temp / "bleurt-segment-scores.json", local_bleurt)
        write_json(temp / "report.json", report)
        # Keep the system-to-option key private. Export it from the persistent results directory only.
        for name in ("report.json", "expert-tasks.jsonl", "proxy-labels.jsonl"):
            mlflow.log_artifact(str(temp / name))
        mlflow.log_metric("test_chrf_finalist_delta", overall["local_chrf"]["delta"])
        temp.rename(output)
    print(output)


def _paired(predictions, reference, ids, control, system):
    return paired_chrf(
        [predictions[control][key] for key in ids], [predictions[system][key] for key in ids],
        [reference[key] for key in ids],
    ) if ids else None


def _checkpoint_identity(path):
    return {str(file.relative_to(path)): file_sha256(file) for file in sorted(path.rglob("*")) if file.is_file()}


def _verified_author_works(links_path, links, work, benchmark):
    from ..catalog import CATALOG_SPEC, catalog_file

    spec = read_json(CATALOG_SPEC)
    directory = work / "catalog" / spec["revision"]
    matched = {scope: Counter() for scope in benchmark["slices"]}
    for row in read_jsonl(links_path):
        scope = links.get(row["id"])
        if scope in matched:
            sources = tuple(sorted(
                item["row_index"] for item in row["sources"] if item["file"] == f"data/test/{scope}_test.tsv"
            ))
            matched[scope][sources] += 1
    verified = {}
    for scope, groups in matched.items():
        path = catalog_file(spec, directory, f"data/test/{scope}_test.tsv")
        with path.open(encoding="utf-8") as file:
            expected = {index for index, _ in enumerate(file)}
        indices = [index for group in groups for index in group]
        verified[scope] = (
            all(group and count == len(group) for group, count in groups.items())
            and len(indices) == len(set(indices)) and set(indices) == expected
        )
    return verified
