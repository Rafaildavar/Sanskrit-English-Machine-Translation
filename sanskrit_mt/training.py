import gc
import json
import os
import random
import resource
import shutil
import statistics
import sys
import time
from contextlib import nullcontext
from itertools import batched
from pathlib import Path

from tracking import tracked_run
import mlflow
import psutil
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, GenerationConfig,
    Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback,
)

from .config import file_sha256, fingerprint, read_json, write_json
from .corpus import Corpus, normalize, prepare_corpus
from .metrics import corpus_chrf
from .nllb import baseline_checkpoint, generate, generation_kwargs, pinned_model, token_lengths, tokenizer_for


class Examples(Dataset):
    def __init__(
        self, corpus: Corpus, split: str, limit: int | None, batch_multiple: int = 1,
        *, sample_seed: int | None = None,
    ):
        self.corpus = corpus
        self.split = split
        row_limit = limit if sample_seed is None else None
        self.indices = [row["row_idx"] for row in corpus.rows(split, row_limit, eligible=split == "train")]
        if sample_seed is not None and limit is not None and limit < len(self.indices):
            self.indices = sorted(random.Random(sample_seed).sample(self.indices, limit))
        if not self.indices:
            raise ValueError(f"No usable examples in {split}")
        padding = -len(self.indices) % batch_multiple
        self.length = len(self.indices) + padding
        self.connection = None

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        if self.connection is None:
            self.connection = self.corpus.connect()
        return self.connection.execute(
            "SELECT * FROM examples WHERE split=? AND row_idx=?",
            (self.split, self.indices[index % len(self.indices)]),
        ).fetchone()


class TrainingProgress(TrainerCallback):
    def __init__(self, effective_batch: int, device: torch.device):
        self.batch = effective_batch
        self.device = device
        self.seconds = []
        self.skipped_steps = []

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            directory = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            write_json(directory / "step-timings.json", self.seconds)
            write_json(directory / "amp-skipped-steps.json", self.skipped_steps)
            if (destination := os.environ.get("SANSKRIT_MT_CHECKPOINT_BUNDLE")):
                from .run_archive import export_runs

                mlflow.log_dict({
                    "checkpoint": directory.name, "global_step": state.global_step,
                    "optimizer_steps_completed": state.global_step - len(self.skipped_steps),
                    "examples_seen": state.global_step * self.batch, "best_validation_chrf": state.best_metric,
                }, "checkpoint-progress.json")
                run_id = mlflow.active_run().info.run_id
                export_runs(Path(destination), [run_id], include_active=True)

    def on_step_begin(self, args, state, control, **kwargs):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.started_at = time.monotonic()

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        if not state.is_world_process_zero:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = time.monotonic() - self.started_at
        self.seconds.append(seconds)
        if getattr(optimizer, "step_was_skipped", False):
            self.skipped_steps.append(state.global_step)
        mlflow.log_metrics({
            "optimizer_step_seconds": seconds,
            "examples_seen": state.global_step * self.batch,
            "optimizer_updates": state.global_step - len(self.skipped_steps),
        }, step=state.global_step)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            mlflow.log_metrics({
                name: value for name, value in logs.items() if isinstance(value, (int, float))
            }, step=state.global_step)


def _budget(args, path: Path, config: dict) -> dict:
    # With fp32 parameters and AdamW, two moments, weights and gradients are resident.
    # AMP in the Trainer changes operation precision while keeping the parameters in fp32.
    path.mkdir(parents=True, exist_ok=True)
    file_bytes = config["model"]["weights_bytes"]
    memory_min = 4 * file_bytes
    checkpoint_min = 3 * file_bytes
    if args.device.type == "cuda":
        gpu = torch.cuda.get_device_properties(args.device)
        memory = gpu.total_memory
        accelerator = gpu.name
    else:
        memory = psutil.virtual_memory().total
        accelerator = None
    free = shutil.disk_usage(path).free
    return {
        "device": str(args.device), "accelerator": accelerator, "precision": config["train"]["precision"],
        "physical_memory_bytes": memory, "available_disk_bytes": free,
        "parameter_gradient_moment_bytes_estimate": memory_min,
        "one_resumable_checkpoint_bytes_estimate": checkpoint_min,
        "fits_minimum": memory >= memory_min and free >= checkpoint_min,
    }


def _last_resumable(directory: Path, world_size: int) -> Path | None:
    checkpoints = (
        path for path in directory.glob("checkpoint-*")
        if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
    )
    rng = ["rng_state.pth"] if world_size == 1 else [f"rng_state_{index}.pth" for index in range(world_size)]
    required = ("model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json", *rng)
    for checkpoint in sorted(checkpoints, key=lambda path: int(path.name.removeprefix("checkpoint-")), reverse=True):
        if not all((checkpoint / name).is_file() and (checkpoint / name).stat().st_size for name in required):
            continue
        try:
            state = read_json(checkpoint / "trainer_state.json")
        except (OSError, ValueError):
            continue
        if state.get("global_step") == int(checkpoint.name.removeprefix("checkpoint-")):
            return checkpoint
    return None


def _tokenization_profile(config: dict, tokenizer, examples: Examples) -> dict:
    counts = {"source_truncated": 0, "target_truncated": 0, "rows": len(examples.indices)}
    for batch in batched((examples[index] for index in range(len(examples.indices))), 64):
        source = [row["model_source"] for row in batch]
        target = [normalize(row["english"]) for row in batch]
        source_lengths, target_lengths = token_lengths(tokenizer, source, target)
        counts["source_truncated"] += sum(
            length > config["decode"]["max_source_tokens"] for length in source_lengths
        )
        counts["target_truncated"] += sum(
            length > config["decode"]["max_target_tokens"] for length in target_lengths
        )
    for name in ("source_truncated", "target_truncated"):
        counts[name + "_fraction"] = counts[name] / counts["rows"]
    return counts


def _write_validation(config, corpus, model, tokenizer, examples, path: Path) -> dict:
    refs, predictions, ids = [], [], []
    with path.open("w", encoding="utf-8") as file:
        for row, items, _ in generate(config, model, tokenizer, iter(examples)):
            identifier, predicted = corpus.id(row), items[0]["prediction"]
            file.write(json.dumps({"id": identifier, "prediction": predicted}, ensure_ascii=False) + "\n")
            ids.append(identifier)
            refs.append(normalize(row["english"]))
            predictions.append(predicted)
    return {**corpus_chrf(predictions, refs), "ids_sha256": fingerprint(ids)}


def train_b1(config: dict, work: Path, *, resume: bool, device: str) -> None:
    recipe = config["train"]
    precision = recipe["precision"]
    effective = recipe["micro_batch"] * recipe["grad_accumulation"] * recipe["world_size"]
    if recipe["name"] == "full" and (effective, recipe["optimizer_steps"]) != (512, 2000):
        raise ValueError("Full B1 requires effective batch 512 and 2,000 optimizer steps")
    train_args = Seq2SeqTrainingArguments(
        output_dir=str(work), use_cpu=device == "cpu", report_to=[],
        max_steps=recipe["optimizer_steps"], per_device_train_batch_size=recipe["micro_batch"],
        per_device_eval_batch_size=recipe["eval_batch"], gradient_accumulation_steps=recipe["grad_accumulation"],
        learning_rate=recipe["learning_rate"], warmup_steps=recipe["warmup_steps"],
        lr_scheduler_type="linear", optim="adamw_torch", weight_decay=0.0, max_grad_norm=recipe["max_grad_norm"],
        seed=recipe["seed"], data_seed=recipe["seed"], gradient_checkpointing=True,
        eval_strategy="steps", eval_steps=recipe["eval_steps"],
        save_strategy="steps", save_steps=recipe["eval_steps"], save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="chrf", greater_is_better=True,
        predict_with_generate=True, remove_unused_columns=False, dataloader_num_workers=0,
        dataloader_drop_last=False, logging_steps=1, save_only_model=False,
        bf16=precision == "bf16", fp16=precision == "fp16",
    )
    if train_args.world_size != recipe["world_size"]:
        raise ValueError(f"Configured world size {recipe['world_size']}, actual {train_args.world_size}")
    rank_zero = train_args.process_index == 0
    if not rank_zero:
        torch.distributed.barrier()
    corpus, _ = prepare_corpus(config, work)
    if rank_zero and train_args.world_size > 1:
        torch.distributed.barrier()
    identity = {
        "recipe_version": 2, "train": recipe, "model": config["model"],
        "decode": config["decode"], **corpus.prepared_identity(),
        "effective_batch": effective,
    }
    directory = work / "training" / f"b1-{recipe['name']}-{fingerprint(identity)[:16]}"
    if (directory / "checkpoint-manifest.json").is_file():
        selected, _ = baseline_checkpoint(directory, config, corpus)
        if rank_zero:
            print(f"Reused B1 checkpoint {selected}")
        return
    directory.mkdir(parents=True, exist_ok=True)
    train_args.output_dir = str(directory)
    last_resumable = _last_resumable(directory, train_args.world_size)
    previous = str(last_resumable) if last_resumable else None
    if previous and not resume:
        raise ValueError(f"Interrupted training found at {previous}. Use --resume.")
    previous_state = read_json(last_resumable / "trainer_state.json") if last_resumable else {}
    already_trained = previous_state.get("global_step", 0) >= recipe["optimizer_steps"]

    reason = (
        "Дообучаем все параметры исходной NLLB на санскритско-английских парах. "
        "Выбираем общий чекпойнт по validation corpus chrF2. Сохраняем состояние оптимизатора "
        "для воспроизводимого возобновления."
    )
    run = tracked_run(
        f"B1 · {recipe['name']}", stage=f"b1-{recipe['name']}",
        config={**identity, "resume_from": previous}, rationale=reason, log_system_metrics=True,
    ) if rank_zero else nullcontext()
    with run as note:
        budget = _budget(train_args, work / "model" / config["model"]["revision"], config)
        if rank_zero:
            mlflow.log_dict(budget, "budget.json")
        if not budget["fits_minimum"] and not already_trained:
            if rank_zero:
                with note.open("a", encoding="utf-8") as file:
                    file.write(
                        "\n## Ограничение среды\n\nПроверка ресурсов для обучения всех "
                        "параметров и записи возобновляемого чекпойнта зафиксирована в `budget.json`. "
                        "Фактических шагов обучения 0.\n"
                    )
                mlflow.log_metric("optimizer_steps_completed", 0)
            raise RuntimeError(f"Insufficient memory or disk for full-parameter B1: {json.dumps(budget)}")

        train_set = Examples(
            corpus, "train", recipe.get("train_limit"), effective,
            sample_seed=recipe["seed"] if recipe.get("sample_train") else None,
        )
        validation = Examples(corpus, "validation", recipe.get("validation_limit"))
        if already_trained:
            if not rank_zero:
                return
            step = previous_state["global_step"]
            selected = directory / Path(previous_state["best_model_checkpoint"]).name
            last = last_resumable
            best_metric = previous_state["best_metric"]
            profile_path = directory / "tokenization.json"
            profile = read_json(profile_path) if profile_path.is_file() else None
            measurements_path = directory / "training-measurements.json"
            measurements = read_json(measurements_path) if measurements_path.is_file() else {}
            timings_path = last / "step-timings.json"
            timings = measurements.get("step_timings") or (
                read_json(timings_path) if timings_path.is_file() else []
            )
            skipped_path = last / "amp-skipped-steps.json"
            skipped_steps = read_json(skipped_path) if skipped_path.is_file() else []
            peak_rss = measurements.get("peak_rss_bytes")
            peak_gpu = measurements.get("peak_cuda_allocated_bytes")
        else:
            if not rank_zero:
                torch.distributed.barrier()
            model_path = pinned_model(config, work)
            if rank_zero and train_args.world_size > 1:
                torch.distributed.barrier()
            tokenizer = tokenizer_for(config, model_path)
            references = [normalize(validation[index]["english"]) for index in range(len(validation))]
            profile = None
            if rank_zero:
                profile = {
                    "train": _tokenization_profile(config, tokenizer, train_set),
                    "validation": _tokenization_profile(config, tokenizer, validation),
                }
                write_json(directory / "tokenization.json", profile)
                mlflow.log_dict(profile, "tokenization.json")

            model = AutoModelForSeq2SeqLM.from_pretrained(model_path, dtype=torch.float32, local_files_only=True)
            decoding = generation_kwargs(config, tokenizer)
            train_args.generation_config = GenerationConfig.from_model_config(model.config)
            train_args.generation_config.update(**decoding)
            model.generation_config = train_args.generation_config
            padding_collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)

            def collate(rows):
                inputs = tokenizer(
                    [row["model_source"] for row in rows], truncation=True,
                    max_length=config["decode"]["max_source_tokens"],
                )
                targets = tokenizer(
                    text_target=[normalize(row["english"]) for row in rows], truncation=True,
                    max_length=config["decode"]["max_target_tokens"],
                )
                features = [
                    {**{key: value[i] for key, value in inputs.items()}, "labels": targets.input_ids[i]}
                    for i in range(len(rows))
                ]
                return padding_collator(features)

            def metrics(batch):
                ids = batch.predictions.copy()
                ids[ids == -100] = tokenizer.pad_token_id
                predictions = tokenizer.batch_decode(ids, skip_special_tokens=True)
                return {"chrf": corpus_chrf(predictions, references)["chrf"]}

            progress = TrainingProgress(effective, train_args.device)
            if last_resumable and (timing_path := last_resumable / "step-timings.json").is_file():
                progress.seconds = read_json(timing_path)
            if last_resumable and (skipped_path := last_resumable / "amp-skipped-steps.json").is_file():
                progress.skipped_steps = read_json(skipped_path)
            trainer = Seq2SeqTrainer(
                model=model, args=train_args, train_dataset=train_set, eval_dataset=validation,
                data_collator=collate, processing_class=tokenizer, compute_metrics=metrics, callbacks=[progress],
            )
            # M2M100 computes a microbatch mean without using num_items_in_batch.
            trainer.model_accepts_loss_kwargs = False
            if train_args.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(train_args.device)
            trainer.train(resume_from_checkpoint=previous)
            if not rank_zero:
                return
            peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
            peak_gpu = (
                torch.cuda.max_memory_allocated(train_args.device) if train_args.device.type == "cuda" else None
            )
            step = trainer.state.global_step
            selected = Path(trainer.state.best_model_checkpoint)
            last = _last_resumable(directory, train_args.world_size)
            if last is None:
                raise RuntimeError("B1 finished without a resumable checkpoint")
            best_metric = trainer.state.best_metric
            del trainer, padding_collator, model
            gc.collect()
            timings = progress.seconds
            skipped_steps = progress.skipped_steps
            write_json(directory / "training-measurements.json", {
                "step_timings": timings, "peak_rss_bytes": peak_rss, "peak_cuda_allocated_bytes": peak_gpu,
            })
            if train_args.device.type == "cuda":
                torch.cuda.empty_cache()
        selected_weights = {path.name: file_sha256(path) for path in sorted(selected.glob("*.safetensors"))}
        if not selected_weights:
            raise ValueError(f"Missing weights in {selected}")
        selected_files = {**selected_weights}
        for file in selected.iterdir():
            if file.name in {"config.json", "generation_config.json"} or file.name.startswith(("tokenizer", "special_tokens", "sentencepiece")):
                selected_files[file.name] = file_sha256(file)
        checkpoint_id = fingerprint({"recipe": identity, "files": selected_files})
        evaluation_model = AutoModelForSeq2SeqLM.from_pretrained(
            selected, dtype=getattr(torch, config["decode"]["dtype"]), local_files_only=True,
        ).to(train_args.device).eval()
        metrics_path = directory / "validation_predictions.jsonl"
        measured = _write_validation(
            config, corpus, evaluation_model, tokenizer_for(config, selected), validation, metrics_path,
        )
        completed_updates = step - len(skipped_steps)
        report = {
            **identity, "run_id": note.stem, "checkpoint_id": checkpoint_id,
            "selected_checkpoint": selected.name, "selected_weights": selected_weights,
            "selected_files": selected_files,
            "last_checkpoint": last.name, "best_validation_chrf": best_metric,
            "optimizer_steps_completed": completed_updates, "optimizer_attempts": step,
            "amp_skipped_steps": skipped_steps, "examples_seen": step * effective,
            "train_examples_selected": len(train_set.indices), "validation": measured,
            "train_ids_sha256": fingerprint([corpus.revision, "train", train_set.indices]),
            "median_optimizer_step_seconds": statistics.median(timings) if timings else None,
            "peak_rss_bytes": peak_rss, "peak_cuda_allocated_bytes": peak_gpu,
            "tokenization": profile, "resumed_from": previous,
        }
        write_json(directory / "checkpoint-manifest.json", report)
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(directory / "checkpoint-manifest.json"))
        mlflow.log_metrics({
            "reloaded_validation_chrf": measured["chrf"], "optimizer_steps_completed": completed_updates,
            "examples_seen": step * effective,
        })
        if report["median_optimizer_step_seconds"] is not None:
            mlflow.log_metric("median_optimizer_step_seconds", report["median_optimizer_step_seconds"])
        if peak_rss is not None:
            mlflow.log_metric("peak_rss_bytes", peak_rss)
        if peak_gpu is not None:
            mlflow.log_metric("peak_cuda_allocated_bytes", peak_gpu)
        with note.open("a", encoding="utf-8") as file:
            file.write(
                f"\n## Результат\n\nОбновлений {completed_updates} из {step} попыток, "
                f"обработано {step * effective:,} примеров. "
                f"После повторной загрузки `{selected.name}` corpus chrF2 {measured['chrf']:.4f}. "
                f"Идентификатор чекпойнта `{checkpoint_id}`.\n"
            )
    print(directory)
