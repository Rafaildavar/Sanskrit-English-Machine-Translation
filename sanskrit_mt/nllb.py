import json
import os
import time
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

from tracking import tracked_run
import mlflow
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .config import file_sha256, fingerprint, read_json, write_json
from .corpus import Corpus, normalize, prepare_corpus
from .metrics import corpus_chrf

MODEL_FILES = (
    "config.json", "generation_config.json", "pytorch_model.bin", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model",
)


def pinned_model(config: dict, work: Path, *, weights: bool = True) -> Path:
    spec = config["model"]
    path = work / "model" / spec["revision"]
    names = MODEL_FILES if weights else tuple(name for name in MODEL_FILES if name != "pytorch_model.bin")
    missing = [name for name in names if not (path / name).is_file()]
    if missing:
        from huggingface_hub import snapshot_download

        snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=missing, local_dir=path)
    expected = {"tokenizer.json": spec["tokenizer_sha256"]}
    if weights:
        expected["pytorch_model.bin"] = spec["weights_sha256"]
    for name, digest in expected.items():
        if file_sha256(path / name) != digest:
            raise ValueError(f"SHA-256 mismatch for {path / name}")
    return path


def tokenizer_for(config: dict, path: Path):
    spec = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        path, src_lang=spec["source_lang"], tgt_lang=spec["target_lang"], local_files_only=True,
    )
    source_id = tokenizer.convert_tokens_to_ids(spec["source_lang"])
    target_id = tokenizer.convert_tokens_to_ids(spec["target_lang"])
    if source_id == tokenizer.unk_token_id or target_id == tokenizer.unk_token_id:
        raise ValueError("Required NLLB language tags are missing")
    if source_id not in tokenizer("धर्मः").input_ids or target_id not in tokenizer(text_target="Dharma.").input_ids:
        raise ValueError("Tokenizer did not add the requested source/target language tags")
    return tokenizer


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def generation_kwargs(config: dict, tokenizer, *, candidates: bool = False) -> dict:
    beams = 5 if candidates else 1
    return {
        "forced_bos_token_id": tokenizer.convert_tokens_to_ids(config["model"]["target_lang"]),
        "max_new_tokens": config["decode"]["max_new_tokens"],
        "num_beams": beams,
        "num_return_sequences": beams,
        "length_penalty": config["decode"]["length_penalty"],
        "do_sample": False,
    }


def token_lengths(tokenizer, source: list[str], target: list[str]) -> tuple[list[int], list[int]]:
    source_lengths = [len(ids) for ids in tokenizer(source, truncation=False, verbose=False).input_ids]
    target_lengths = [len(ids) for ids in tokenizer(text_target=target, truncation=False, verbose=False).input_ids]
    return source_lengths, target_lengths


def generate(config: dict, model, tokenizer, rows, *, candidates: bool = False):
    params = config["decode"]
    decoding = generation_kwargs(config, tokenizer, candidates=candidates)
    with torch.inference_mode():
        for batch in batched(rows, params["batch_size"]):
            source = [row["model_source"] for row in batch]
            source_lengths = [len(ids) for ids in tokenizer(source, truncation=False, verbose=False).input_ids]
            inputs = tokenizer(
                source, padding=True, truncation=True,
                max_length=params["max_source_tokens"], return_tensors="pt",
            ).to(model.device)
            if candidates:
                outputs = model.generate(**inputs, **decoding, return_dict_in_generate=True, output_scores=True)
                sequences = outputs.sequences
                scores = outputs.sequences_scores.tolist()
            else:
                sequences = model.generate(**inputs, **decoding)
                scores = None
            if not sequences[:, 1].eq(decoding["forced_bos_token_id"]).all().item():
                raise RuntimeError("Generation did not start with the forced English token")
            texts = tokenizer.batch_decode(sequences, skip_special_tokens=True)
            for index, row in enumerate(batch):
                if candidates:
                    start = index * decoding["num_return_sequences"]
                    items = [
                        {"rank": rank + 1, "prediction": texts[start + rank], "model_score": scores[start + rank]}
                        for rank in range(decoding["num_return_sequences"])
                    ]
                else:
                    items = [{"rank": 1, "prediction": texts[index]}]
                yield row, items, source_lengths[index]


def baseline_checkpoint(directory: Path, config: dict, corpus: Corpus) -> tuple[Path, dict]:
    manifest = json.loads((directory / "checkpoint-manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["model"] != config["model"]
        or not corpus.matches_prepared(manifest)
    ):
        raise ValueError(f"B1 manifest does not match pinned model and corpus: {directory}")
    if manifest.get("train", {}).get("name") == "full" and manifest["optimizer_steps_completed"] != 2000:
        raise ValueError(f"Full B1 manifest must record 2,000 completed optimizer updates: {directory}")
    selected = directory / manifest["selected_checkpoint"]
    if not selected.is_dir():
        raise FileNotFoundError(f"Selected checkpoint is missing: {selected}")
    for filename, digest in manifest.get("selected_files", manifest["selected_weights"]).items():
        if file_sha256(selected / filename) != digest:
            raise ValueError(f"Checkpoint weight hash mismatch: {selected / filename}")
    return selected, manifest


def evaluate_model(
    config: dict, work: Path, *, command: str, split: str, limit: int | None,
    device_name: str, checkpoint: Path | None, frozen: Path | None = None,
) -> None:
    corpus, _ = prepare_corpus(config, work)
    device = choose_device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))

    checkpoint_manifest = None
    if checkpoint:
        source, checkpoint_manifest = baseline_checkpoint(checkpoint, config, corpus)
        checkpoint_id = checkpoint_manifest["checkpoint_id"]
        if split == "test" and checkpoint_manifest.get("train", {}).get("name") in {"smoke", "pilot"}:
            raise ValueError("Final test requires the common full B1 checkpoint")
    else:
        source = pinned_model(config, work)
        checkpoint_id = config["model"]["revision"]

    tokenizer = tokenizer_for(config, source)
    candidates = command == "candidates"
    decoding = generation_kwargs(config, tokenizer, candidates=candidates)
    identity = {
        "command": command, "split": split, "limit": limit, "device": str(device),
        "model": config["model"], "checkpoint_id": checkpoint_id,
        "prepared_fingerprint": corpus.manifest["fingerprint"], "decode": config["decode"],
        "generation": decoding,
    }
    if checkpoint_manifest:
        identity.update(corpus.prepared_identity())
    if candidates and split == "test":
        if frozen is None or limit is not None:
            raise ValueError("Test candidates require --freeze and the complete official split")
        freeze = read_json(frozen)
        if not corpus.matches_prepared(freeze):
            raise ValueError("Test candidate corpus differs from the frozen method")
        for field in ("checkpoint_id", "generation", "decode"):
            if identity[field] != freeze[field]:
                raise ValueError(f"Test candidate settings differ from the frozen method: {field}")
        identity["freeze_id"] = freeze["freeze_id"]
    result = work / "eval" / f"{command}-{fingerprint(identity)[:16]}"
    if (result / "metrics.json").exists():
        print((result / "metrics.json").read_text(encoding="utf-8"))
        print(f"Reused {result}")
        return

    rationale = (
        "Исходная NLLB с жадным декодированием проверяет полный путь перевода от "
        "валидированного санскритского входа до corpus chrF2."
        if command == "b0" else
        "Общий замороженный B1 оценивается на фиксированных ID. Для ранжирования "
        "сохраняется один список кандидатов с исходными оценками и повторами."
    )
    stage = f"{command}-{'smoke' if limit is not None else split}"
    with tracked_run(
        f"{command.upper()} · {split}", stage=stage, config=identity, rationale=rationale,
    ) as note:
        start = time.monotonic()
        dtype = getattr(torch, config["decode"]["dtype"])
        model = AutoModelForSeq2SeqLM.from_pretrained(source, dtype=dtype, local_files_only=True)
        model.to(device).eval()
        result.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=result.parent) as tmp:
            directory = Path(tmp) / "result"
            directory.mkdir()
            name = "candidates.jsonl" if candidates else "predictions.jsonl"
            predictions, references, ids = [], [], []
            source_truncated = target_truncated = duplicates = 0
            with (directory / name).open("w", encoding="utf-8") as file:
                rows = corpus.rows(split, limit)
                for row, items, source_length in generate(
                    config, model, tokenizer, rows, candidates=candidates,
                ):
                    reference = normalize(row["english"])
                    target_length = len(tokenizer(text_target=reference, truncation=False, verbose=False).input_ids)
                    identifier = corpus.id(row)
                    if candidates:
                        record = {"id": identifier, "candidates": items}
                        duplicates += len(items) - len({item["prediction"] for item in items})
                    else:
                        record = {"id": identifier, "prediction": items[0]["prediction"]}
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    ids.append(identifier)
                    predictions.append(items[0]["prediction"])
                    references.append(reference)
                    source_truncated += source_length > config["decode"]["max_source_tokens"]
                    target_truncated += target_length > config["decode"]["max_target_tokens"]

            metrics = corpus_chrf(predictions, references)
            metrics.update({
                "run_id": note.stem, "checkpoint_id": checkpoint_id, "split": split,
                "ids_sha256": fingerprint(ids), "source_truncated": source_truncated,
                "target_truncated": target_truncated, "duplicate_hypotheses": duplicates,
                "seconds": time.monotonic() - start,
            })
            for field in ("source_truncated", "target_truncated"):
                metrics[field + "_fraction"] = metrics[field] / metrics["segments"]
            write_json(directory / "metrics.json", metrics)
            write_json(directory / "manifest.json", {
                **identity, "metrics": metrics, "predictions_sha256": file_sha256(directory / name),
            })
            if checkpoint_manifest:
                write_json(directory / "checkpoint-manifest.json", checkpoint_manifest)
            directory.rename(result)

        mlflow.log_artifacts(str(result))
        mlflow.log_metrics({key: value for key, value in metrics.items() if isinstance(value, (int, float))})
        mlflow.set_tag("sacrebleu_signature", metrics["signature"])
        with note.open("a", encoding="utf-8") as file:
            file.write(
                f"\n## Результат\n\n{metrics['segments']} сегментов {split}. "
                f"Corpus chrF2 {metrics['chrf']:.4f}. Сигнатура `{metrics['signature']}`. "
                f"Усечено входов {source_truncated}, целей {target_truncated}.\n"
            )
    print(json.dumps(metrics, ensure_ascii=False))
    print(result)
