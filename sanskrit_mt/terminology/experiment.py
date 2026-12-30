import json
import math
import random
from collections import Counter
from pathlib import Path

from tracking import tracked_run
import mlflow

from ..config import file_sha256, fingerprint, read_json, read_jsonl, write_json, write_jsonl
from ..corpus import normalize, prepare_corpus
from ..metrics import corpus_chrf
from .forms import Use
from .lexicon import CONTEXT, ContextIndex, Lexicon, usage_dict
from .statistics import compare_labels, load_work_links

SYSTEMS = ("b1", "frequency", "context")
LAMBDA_GRID = (0.0, 0.1, 0.25, 0.5, 1.0)
SEED = 42


def _occurrence(usage: dict) -> str:
    return fingerprint([usage[key] for key in ("id", "lemma", "start", "end")])


def _use(usage: dict) -> Use:
    return Use(**{key: usage[key] for key in ("lemma", "start", "end", "form")})


def select_terms(config, work: Path, lexicon: Path, split: str, limit: int) -> None:
    corpus, _ = prepare_corpus(config, work)
    lex = Lexicon(lexicon, corpus)
    identity = {
        **corpus.prepared_identity(), "lexicon_sha256": file_sha256(lexicon),
        "split": split, "limit": limit, "seed": SEED, "selection": "seeded SHA-256 order of source occurrences",
    }
    directory = work / "terminology" / f"sample-{split}-{fingerprint(identity)[:16]}"
    if (directory / "sample.json").exists():
        print(directory)
        return
    rows = []
    count = segments = 0
    for row in corpus.rows(split):
        count += 1
        matches = [usage_dict(corpus.id(row), use) for use in lex.forms.find(normalize(row["sanskrit"]))]
        segments += bool(matches)
        rows.extend(matches)
    selected = sorted(rows, key=lambda record: fingerprint([SEED, _occurrence(record)]))[:limit]
    with tracked_run(
        f"Фиксация выборки употреблений · {split}",
        stage=f"terms-sample-{split}", config=identity,
        rationale=(
            "Выборка формируется по санскритскому исходнику до просмотра ответов модели. "
            "Используем фиксированный seed и ID конкретного употребления."
        ),
    ) as note:
        report = {
            **identity, "run_id": note.stem, "rows_scanned": count, "segments_with_terms": segments,
            "occurrences_found": len(rows), "occurrences": selected, "sample_id": fingerprint(selected),
        }
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "sample.json", report)
        mlflow.log_artifact(str(directory / "sample.json"))
        mlflow.log_metrics({
            "sample_occurrences": len(selected), "eligible_occurrences": len(rows),
            "target_coverage": segments / count,
        })
        with note.open("a", encoding="utf-8") as file:
            file.write(f"\n## Результат\n\nВ выборке {len(selected)} из {len(rows)} употреблений.\n")
    print(directory)


def _scores(source: str, candidates: list[dict], lex: Lexicon, index: ContextIndex) -> dict:
    uses = list(lex.forms.find(source))
    result = {"b1": [0.0] * len(candidates)}
    if not uses:
        result.update({"frequency": result["b1"], "context": result["b1"]})
        return result
    senses = {
        "frequency": [index.frequency[use.lemma] for use in uses],
        "context": [index.predict(source, use) for use in uses],
    }
    for system, values in senses.items():
        result[system] = [
            sum(
                sense is not None and lex.equivalent(use.lemma, sense, candidate["prediction"])
                for use, sense in zip(uses, values, strict=True)
            ) / len(uses)
            for candidate in candidates
        ]
    return result


def _choose(candidates: list[dict], lexical: list[float], weight: float) -> int:
    return max(range(len(candidates)), key=lambda index: (
        candidates[index]["model_score"] + weight * lexical[index], -index,
    ))


def _inputs(corpus, lexicon: Path, directory: Path, sample_path: Path):
    sample = read_json(sample_path)
    manifest = read_json(directory / "manifest.json")
    if (
        sample["lexicon_sha256"] != file_sha256(lexicon)
        or not corpus.matches_prepared(sample)
        or not corpus.matches_prepared(manifest)
        or manifest["split"] != sample["split"]
        or manifest["command"] != "candidates"
        or fingerprint(sample["occurrences"]) != sample["sample_id"]
    ):
        raise ValueError("Incompatible sample, lexicon or candidate manifest")
    candidate_file = directory / "candidates.jsonl"
    if file_sha256(candidate_file) != manifest["predictions_sha256"]:
        raise ValueError("Candidate file hash differs from its manifest")
    if manifest["generation"]["num_beams"] != 5 or manifest["generation"]["num_return_sequences"] != 5:
        raise ValueError("Expected the five-beam candidate artifact")
    rows = {}
    for row, saved in zip(corpus.rows(sample["split"], manifest["limit"]), read_jsonl(candidate_file), strict=True):
        expected = corpus.id(row)
        if saved["id"] != expected:
            raise ValueError(f"Candidate ID mismatch: expected {expected}, found {saved['id']}")
        entries = saved["candidates"]
        if not 1 <= len(entries) <= 5 or any(
            entry["rank"] != position or not math.isfinite(entry["model_score"])
            for position, entry in enumerate(entries, 1)
        ):
            raise ValueError(f"Invalid candidate ranks or scores: {expected}")
        rows[expected] = (normalize(row["sanskrit"]), normalize(row["english"]), entries)
    for use in sample["occurrences"]:
        if use["id"] not in rows:
            raise ValueError(f"No candidates for sampled ID {use['id']}")
    return sample, manifest, rows


def _proxy(lex: Lexicon, lemma: str, reference: str, candidates: list[dict]) -> list[bool | None]:
    sense = lex.reference_sense(lemma, reference)
    if sense is None:
        return [None] * len(candidates)
    return [lex.equivalent(lemma, sense, candidate["prediction"]) for candidate in candidates]


def tune_terms(config, work: Path, lexicon: Path, candidates: Path, sample_path: Path, test_sample_path: Path) -> None:
    corpus, _ = prepare_corpus(config, work)
    sample, candidate_manifest, rows = _inputs(corpus, lexicon, candidates, sample_path)
    test_sample = read_json(test_sample_path)
    if sample["split"] != "validation" or test_sample["split"] != "test":
        raise ValueError("Fit lambda on validation and freeze the previously selected test sample")
    if (
        test_sample["lexicon_sha256"] != sample["lexicon_sha256"]
        or not corpus.matches_prepared(test_sample)
        or fingerprint(test_sample["occurrences"]) != test_sample["sample_id"]
    ):
        raise ValueError("Test sample has different corpus or verified lexicon")
    lex = Lexicon(lexicon, corpus)
    index = ContextIndex(lex, CONTEXT)
    eligible = []
    for occurrence in sample["occurrences"]:
        source, reference, entries = rows[occurrence["id"]]
        labels = _proxy(lex, occurrence["lemma"], reference, entries)
        if labels[0] is not None:
            eligible.append((entries, _scores(source, entries, lex, index), labels))
    if not eligible:
        raise ValueError("No validation occurrences with an identifiable proxy sense")
    grid = []
    for weight in LAMBDA_GRID:
        values = {
            system: sum(labels[_choose(items, scores[system], weight)] for items, scores, labels in eligible) / len(eligible)
            for system in SYSTEMS
        }
        grid.append({"lambda": weight, "proxy_accuracy": values})
    selected = max(grid, key=lambda row: (
        (row["proxy_accuracy"]["frequency"] + row["proxy_accuracy"]["context"]) / 2, -row["lambda"],
    ))
    identity = {
        **corpus.prepared_identity(), "lexicon_sha256": sample["lexicon_sha256"],
        "validation_sample_id": sample["sample_id"], "test_sample_id": test_sample["sample_id"],
        "checkpoint_id": candidate_manifest["checkpoint_id"], "generation": candidate_manifest["generation"],
        "decode": candidate_manifest["decode"], "context": CONTEXT, "lambda": selected["lambda"],
        "validation_candidates_sha256": candidate_manifest["predictions_sha256"], "lambda_grid": LAMBDA_GRID,
    }
    directory = work / "terminology" / f"frozen-{fingerprint(identity)[:16]}"
    if (directory / "freeze.json").exists():
        print(directory)
        return
    with tracked_run(
        "Фиксация ранжирования после настройки на validation",
        stage="terms-validation-tuning", config=identity,
        rationale=(
            "Один коэффициент λ выбирается по среднему proxy двух вариантов на validation. "
            "При равенстве выбираем меньший λ. Список test-употреблений уже зафиксирован."
        ),
    ) as note:
        directory.mkdir(parents=True, exist_ok=True)
        report = {
            **identity, "validation_proxy_denominator": len(eligible), "validation_tuning": grid,
            "run_id": note.stem, "freeze_id": fingerprint(identity),
        }
        write_json(directory / "freeze.json", report)
        mlflow.log_artifact(str(directory / "freeze.json"))
        mlflow.log_metrics({"validation_proxy_denominator": len(eligible), "selected_lambda": selected["lambda"]})
        with note.open("a", encoding="utf-8") as file:
            file.write(f"\n## Результат\n\nλ = {selected['lambda']}, знаменатель proxy {len(eligible)}.\n")
    print(directory)


def rerank_terms(config, work: Path, lexicon: Path, candidates: Path, sample_path: Path, frozen: Path, work_links: Path | None) -> None:
    corpus, _ = prepare_corpus(config, work)
    sample, manifest, rows = _inputs(corpus, lexicon, candidates, sample_path)
    freeze = read_json(frozen)
    if not corpus.matches_prepared(freeze):
        raise ValueError("Candidate corpus differs from the frozen method")
    for field in ("checkpoint_id", "generation", "decode"):
        if freeze[field] != manifest[field]:
            raise ValueError(f"Candidate manifest differs from frozen method: {field}")
    if (
        freeze["lexicon_sha256"] != sample["lexicon_sha256"]
        or freeze[f"{sample['split']}_sample_id"] != sample["sample_id"]
        or (sample["split"] == "test" and manifest["limit"] is not None)
    ):
        raise ValueError("Use the frozen lexicon and sample and the complete official test")
    lex = Lexicon(lexicon, corpus)
    index = ContextIndex(lex, freeze["context"])
    identity = {
        "freeze_id": freeze["freeze_id"], "split": sample["split"],
        "candidates_sha256": manifest["predictions_sha256"], "sample_id": sample["sample_id"],
        "work_links_sha256": file_sha256(work_links) if work_links else None,
    }
    directory = work / "terminology" / f"evaluation-{fingerprint(identity)[:16]}"
    if (directory / "metrics.json").exists():
        print(directory)
        return
    work_groups = load_work_links(work_links)
    with tracked_run(
        f"Контекстный выбор терминов · {sample['split']}",
        stage=f"terms-rerank-{sample['split']}", config=identity,
        rationale=(
            "Все условия используют один файл beam-кандидатов. Балл модели дополняется "
            "средним бинарным бонусом по распознанным употреблениям. При нехватке "
            "свидетельств или равных баллах сохраняется приоритет исходного кандидата."
        ),
    ) as note:
        predictions = {system: [] for system in SYSTEMS}
        selected = {}
        references = []
        changed = Counter()
        occurrence_count = target_segments = 0
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "predictions.jsonl").open("w", encoding="utf-8") as file:
            for identifier, (source, reference, entries) in rows.items():
                count = sum(1 for _ in lex.forms.find(source))
                occurrence_count += count
                target_segments += count > 0
                scores = _scores(source, entries, lex, index)
                positions = {system: _choose(entries, scores[system], freeze["lambda"]) for system in SYSTEMS}
                selected[identifier] = positions
                translations = {system: entries[positions[system]]["prediction"] for system in SYSTEMS}
                record = {
                    "id": identifier,
                    **{system: {"prediction": text, "rank": positions[system] + 1} for system, text in translations.items()},
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                for system, text in translations.items():
                    predictions[system].append(text)
                    changed[system] += text != translations["b1"]
                references.append(reference)

        tasks, key, proxy_rows = [], [], []
        for usage in sample["occurrences"]:
            identifier = usage["id"]
            source, reference, entries = rows[identifier]
            use = _use(usage)
            if use not in lex.forms.find(source):
                raise ValueError(f"Frozen span no longer matches Sanskrit source: {usage}")
            occurrence_id = _occurrence(usage)
            by_text = {}
            options = []
            for entry in entries:
                translation = entry["prediction"]
                if translation not in by_text:
                    option = fingerprint([SEED, occurrence_id, translation])[:16]
                    by_text[translation] = option
                    options.append({"option_id": option, "english": translation})
            random.Random(int(occurrence_id[:16], 16) ^ SEED).shuffle(options)
            tasks.append({
                "occurrence_id": occurrence_id, "sanskrit": source,
                "start": use.start, "end": use.end, "form": use.form, "options": options,
            })
            key.append({
                "occurrence_id": occurrence_id, "id": identifier, "options": list(by_text.values()),
                "selected": {system: by_text[entries[position]["prediction"]] for system, position in selected[identifier].items()},
            })
            labels = _proxy(lex, use.lemma, reference, entries)
            proxy_rows.append({
                "id": identifier,
                **{system: labels[position] for system, position in selected[identifier].items()},
                "oracle": True if any(labels) else None if None in labels else False,
            })

        write_jsonl(directory / "expert-tasks.jsonl", tasks)
        write_jsonl(directory / "expert-key.jsonl", key)
        write_jsonl(directory / "proxy-labels.jsonl", proxy_rows)
        scores = {system: corpus_chrf(items, references) for system, items in predictions.items()}
        report = {
            **identity, "run_id": note.stem, "segments": len(rows), "target_occurrences": occurrence_count,
            "target_segments": target_segments, "coverage": target_segments / len(rows),
            "changed_segments": dict(changed),
            "changed_fraction": {system: changed[system] / len(rows) for system in SYSTEMS},
            "changed_fraction_of_target": {
                system: changed[system] / target_segments if target_segments else None for system in SYSTEMS
            },
            "chrf": scores, "automatic_proxy": compare_labels(proxy_rows, work_groups),
        }
        write_json(directory / "metrics.json", report)
        mlflow.log_artifacts(str(directory))
        mlflow.log_metrics({
            **{f"chrf_{system}": scores[system]["chrf"] for system in SYSTEMS},
            "coverage": report["coverage"], "target_occurrences": occurrence_count,
        })
        with note.open("a", encoding="utf-8") as file:
            file.write(
                f"\n## Результат\n\nСравнено {len(rows)} сегментов, в них {occurrence_count} "
                "целевых употреблений. Смысловой результат по автоматическому совпадению "
                "размечен как proxy. Для экспертов сохранены обезличенные кандидаты.\n"
            )
    print(directory)
