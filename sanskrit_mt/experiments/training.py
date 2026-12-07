"""Single-GPU LoRA training with resumable, measured updates."""

import json
import os
import shutil
import time
from collections import Counter
from contextlib import closing
from itertools import batched
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import mlflow
import torch
from tracking import tracked_run
from transformers import AutoModelForSeq2SeqLM, set_seed

from ..catalog import link_works
from ..config import file_sha256, fingerprint, read_json, read_jsonl, write_json, write_jsonl
from ..corpus import normalize, prepare_corpus
from ..nllb import choose_device, generate, generation_kwargs, pinned_model, tokenizer_for
from ..run_archive import export_runs
from .data import TermInputs, segment_rows, selected_rows, train_schedule, transform_rows
from .scores import translation_scores

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
RECOVERY_EVERY = 16
TRAIN_PROGRESS_EVERY = 8
VALIDATION_PROGRESS_EVERY = 512


def experiment_root(config, work, corpus):
    """Locate a shared output directory for the fixed corpus and recipe."""
    identity = {key: config[key] for key in ("experiments", "model", "decode", "segmentation", "benchmark")}
    output = Path(os.environ.get("SANSKRIT_MT_EXPERIMENT_OUTPUT", work)).resolve()
    return output / f"series-{fingerprint([1, identity, corpus.prepared_identity()])[:16]}"


def train_identity(config, corpus, condition, lexicon, links_path, device, smoke=False):
    """Bind checkpoints to the recipe, permitted input artifacts and runtime precision."""
    return {
        **corpus.prepared_identity(),
        "recipe_version": 1, "condition": condition, "smoke": smoke, "recipe": config["experiments"],
        "model": config["model"], "decode": config["decode"],
        "segmentation": config["segmentation"] if condition == "e3" else None,
        "lexicon_sha256": file_sha256(lexicon) if lexicon else None,
        "train_links_sha256": file_sha256(links_path) if condition in {"e1", "e2"} else None,
        "precision": "amp-fp16" if device.type == "cuda" else "fp32",
    }


def _latest_checkpoint(directory):
    candidates = []
    for path in directory.iterdir():
        kind, _, suffix = path.name.partition("-")
        if path.is_dir() and kind in {"checkpoint", "recovery"} and suffix.isdigit():
            candidates.append((int(suffix), kind == "checkpoint", path))
    for step, validated, path in sorted(candidates, reverse=True):
        required = (*ADAPTER_FILES, "optimizer-rng.pt", "state.json")
        if validated:
            required += ("validation-predictions.jsonl",)
        try:
            if all((path / name).stat().st_size > 0 for name in required) and read_json(path / "state.json")["step"] == step:
                return path
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def load_adapter(config, work, device, adapter=None, *, trainable=False):
    """Load NLLB from verified base weights, then attach or restore a LoRA adapter."""
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    source = pinned_model(config, work)
    model = AutoModelForSeq2SeqLM.from_pretrained(source, dtype=torch.float32, local_files_only=True).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    else:
        recipe = config["experiments"]
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM, r=recipe["lora_rank"], lora_alpha=recipe["lora_alpha"],
            target_modules=["q_proj", "v_proj"], lora_dropout=0.0, bias="none",
        ))
    if trainable:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def predict(config, model, tokenizer, rows, *, progress=None):
    """Generate one English hypothesis per pinned ID with treatment diagnostics."""
    model.eval()
    model.generation_config.use_cache = True
    predictions = []
    with torch.autocast(model.device.type, dtype=torch.float16, enabled=model.device.type == "cuda"):
        for count, (row, hypotheses, lengths) in enumerate(generate(config, model, tokenizer, iter(rows)), start=1):
            predictions.append({
                "id": row["id"], "prediction": hypotheses[0]["prediction"], **row["features"],
                "source_truncated": lengths > config["decode"]["max_source_tokens"],
            })
            if progress and (count % VALIDATION_PROGRESS_EVERY == 0 or count == len(rows)):
                progress(count, len(rows))
    return predictions


def _update(config, model, tokenizer, optimizer, scaler, rows):
    recipe = config["experiments"]
    inputs, n_source, n_target = [], 0, 0
    for batch in batched(rows, recipe["micro_batch"]):
        source = tokenizer(
            [row["model_source"] for row in batch], padding=True, truncation=True,
            max_length=config["decode"]["max_source_tokens"], return_tensors="pt",
        )
        target = tokenizer(
            text_target=[normalize(row["english"]) for row in batch], padding=True, truncation=True,
            max_length=config["decode"]["max_target_tokens"], return_tensors="pt",
        )
        target_tokens = int(target.attention_mask.sum())
        target.input_ids.masked_fill_(target.attention_mask == 0, -100)
        inputs.append((source, target.input_ids, target_tokens))
        n_source += int(source.attention_mask.sum())
        n_target += target_tokens
    amp = model.device.type == "cuda"
    for retry in range(8):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=model.device)
        for source, labels, tokens in inputs:
            with torch.autocast(model.device.type, dtype=torch.float16, enabled=amp):
                loss = model(**source.to(model.device), labels=labels.to(model.device)).loss * (tokens / n_target)
            scaler.scale(loss).backward()
            loss_sum += loss.detach()
        scale = scaler.get_scale()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            (param for param in model.parameters() if param.requires_grad), 1.0, error_if_nonfinite=not amp,
        )
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            return float(loss_sum), n_source, n_target, retry, float(grad_norm)
    raise RuntimeError("AMP skipped eight attempts on the same batch")


def _save_checkpoint(directory, model, optimizer, scaler, state, predictions=None):
    kind = "recovery" if predictions is None else "checkpoint"
    target = directory / f"{kind}-{state['step']:04d}"
    with TemporaryDirectory(dir=directory) as path:
        temporary = Path(path) / "checkpoint"
        model.save_pretrained(temporary, safe_serialization=True)
        if predictions is not None:
            write_jsonl(temporary / "validation-predictions.jsonl", predictions)
        write_json(temporary / "state.json", state)
        torch.save({
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if model.device.type == "cuda" else None,
        }, temporary / "optimizer-rng.pt")
        temporary.rename(target)
    return target


def _report_checkpoint(checkpoint, note, state, validation=None):
    progress = {"step": state["step"], "best_step": state["best_step"], "checkpoint": checkpoint.name}
    if validation is not None:
        progress["validation"] = validation
    mlflow.log_dict(progress, "checkpoint-progress.json")
    if destination := os.environ.get("SANSKRIT_MT_CHECKPOINT_BUNDLE"):
        export_runs(Path(destination), [note.stem], include_active=True)


def _verified_checkpoint(directory, manifest):
    checkpoint = directory / manifest["selected_checkpoint"]
    for name in (*ADAPTER_FILES, "validation-predictions.jsonl"):
        if file_sha256(checkpoint / name) != manifest["checkpoint_files"][name]:
            raise ValueError(f"Checkpoint artifact hash differs: {checkpoint / name}")
    return checkpoint


def read_run(directory, phase):
    """Verify the saved adapter and validation predictions before using a run."""
    manifest = read_json(directory / f"{phase}.json")
    checkpoint = _verified_checkpoint(directory, manifest)
    body = {key: value for key, value in manifest.items() if key != "run_fingerprint"}
    if fingerprint(body) != manifest["run_fingerprint"]:
        raise ValueError(f"Run manifest was modified: {directory}/{phase}.json")
    return manifest, checkpoint


def _validation_comparisons(root, condition, phase, validation, identity):
    baselines = [] if condition == "control" else ["control"]
    if condition == "e5":
        baselines.append("e4")
    result = {}
    branch = "smoke" if phase == "smoke" else "runs"
    for baseline in baselines:
        directory = root / branch / baseline
        comparison_phase = "main" if phase == "extended" and baseline == "e4" else phase
        if not (directory / f"{comparison_phase}.json").exists():
            continue
        manifest, _ = read_run(directory, comparison_phase)
        reference = manifest["validation"]
        if reference["ids_sha256"] != validation["ids_sha256"] or manifest["precision"] != identity["precision"]:
            continue
        result[baseline] = {
            "run_id": manifest["run_id"], "phase": comparison_phase,
            "chrf_delta": validation["corpus"]["chrf"] - reference["corpus"]["chrf"],
            "slices_chrf_delta": {
                key: value["chrf"] - reference["slices"][key]["chrf"]
                for key, value in validation["slices"].items() if key in reference["slices"]
            },
        }
    return result


def train_experiment(config, work: Path, condition: str, *, resume, smoke, extend, lexicon, device_name):
    """Train one condition and return its verified manifest path.

    Args:
        config: Pinned model, corpus and experiment settings.
        work: Local directory for downloadable inputs and corpus preparation.
        condition: Control or one of E1 through E5.
        resume: Restore the last complete optimizer and RNG checkpoint.
        smoke: Use two updates and eight validation segments.
        extend: Continue a validation-selected run to the extended budget.
        lexicon: Verified train-only lexicon for E4 and E5.
        device_name: CUDA for measured runs or CPU for a smoke run.

    Returns:
        Path to the saved phase manifest.
    """
    recipe = config["experiments"]
    device = choose_device(device_name)
    if device.type not in {"cpu", "cuda"} or (not smoke and device.type != "cuda"):
        raise ValueError("Use one CUDA GPU for training or --device cpu --smoke for a short check")
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA GPU for this experiment")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    if smoke and extend:
        raise ValueError("A smoke run cannot be extended")
    if recipe["effective_batch"] % recipe["micro_batch"] or recipe["micro_batch"] < 1:
        raise ValueError("effective_batch must be divisible by the positive micro_batch")
    if (condition in {"e4", "e5"}) != (lexicon is not None):
        raise ValueError("Pass a manually verified --lexicon for E4 and E5 only")
    print(f"{condition} · подготавливаем корпус и метаданные", flush=True)
    corpus, _ = prepare_corpus(config, work)
    root = experiment_root(config, work, corpus)
    if not smoke and (root / "freeze.json").exists():
        raise ValueError("The series is frozen for test. Use a new work directory for a new series")
    if extend:
        from .evaluation import extension_selection

        selection = extension_selection(config, work, corpus)
        if condition not in selection["extension_conditions"]:
            raise ValueError(f"Extend only the validation-selected conditions: {selection['extension_conditions']}")
    phase = "smoke" if smoke else "extended" if extend else "main"
    ends_at = 2 if smoke else recipe["extended_steps"] if extend else recipe["steps"]
    directory = root / ("smoke" if smoke else "runs") / condition
    splits = ("train", "validation") if condition in {"e1", "e2"} else ("validation",)
    links = link_works(config, work, splits) / "work_links.jsonl"
    identity = train_identity(config, corpus, condition, lexicon, links, device, smoke)
    directory.mkdir(parents=True, exist_ok=True)
    identity_file = directory / "identity.json"
    if identity_file.exists() and read_json(identity_file) != identity:
        raise ValueError(f"Training inputs changed for {directory}")
    write_json(identity_file, identity)
    target = directory / f"{phase}.json"
    if target.exists():
        read_run(directory, phase)
        print(target)
        return target
    previous = _latest_checkpoint(directory)
    if previous and not (resume or extend):
        raise ValueError("Checkpoints exist. Use --resume to restore optimizer and RNG")
    state = (
        read_json(previous / "state.json") if previous else
        {"step": 0, "best_step": 0, "best_chrf": -1, "feature_counts": {}, "step_seconds": [],
         "source_tokens": 0, "target_tokens": 0, "amp_retries": 0, "peak_cuda_bytes": 0, "training_run_ids": []}
    )
    if state["step"] > ends_at:
        raise ValueError("A later phase was started before finalizing this manifest")
    if previous:
        print(f"{condition} · возобновление со шага {state['step']}/{ends_at} · {previous.name}", flush=True)
    batch = 2 if smoke else recipe["effective_batch"]
    training_recipe = {**recipe, "effective_batch": batch, "micro_batch": 1 if smoke else recipe["micro_batch"]}
    scheduled, sampling = train_schedule(
        corpus, condition, training_recipe, links if condition in {"e1", "e2"} else None,
        ends_at if smoke else recipe["extended_steps"],
    )
    first = state["step"] * batch
    validation = list(corpus.rows("validation", 8 if smoke else None))
    with closing(corpus.connect()) as conn:
        training = selected_rows(conn, "train", scheduled[first:ends_at * batch])
    terms = TermInputs(lexicon, corpus, condition == "e5") if lexicon else None
    with tracked_run(
        f"LoRA {condition.upper()} · {phase}", stage=f"lora-{condition}-{phase}",
        config={
            **identity, "target_steps": ends_at, "resume_from": str(previous) if previous else None,
            "recovery_every": RECOVERY_EVERY, "train_progress_every": TRAIN_PROGRESS_EVERY,
        },
        rationale="Обучаем один LoRA-адаптер. Выбираем чекпойнт по corpus chrF2 на фиксированном validation.",
        log_system_metrics=device.type == "cuda",
    ) as note:
        state["training_run_ids"].append(note.stem)
        segmented = segment_rows(training + validation, corpus, config["segmentation"], root / "segment-cache", device) if condition == "e3" else None
        tokenizer = tokenizer_for(config, pinned_model(config, work, weights=False))
        training = transform_rows(training, corpus, tokenizer, config, terms=terms, segmented=segmented)
        evaluation = transform_rows(validation, corpus, tokenizer, config, terms=terms, segmented=segmented)
        if condition == "e3":
            examples = (
                {"id": output["id"], "original": row["model_source"], "segmented": output["model_source"]}
                for row, output in zip(validation, evaluation, strict=True) if output["features"]["input_changed"]
            )
            sample = sorted(examples, key=lambda row: fingerprint([recipe["seed"], row["id"]]))[:30]
            mlflow.log_dict(sample, "validation-segmentation-review.json")
        set_seed(recipe["seed"])
        model = load_adapter(config, work, device, previous, trainable=True)
        optimizer = torch.optim.AdamW(
            (param for param in model.parameters() if param.requires_grad), lr=recipe["learning_rate"], weight_decay=0.0,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        if previous:
            saved = torch.load(previous / "optimizer-rng.pt", map_location="cpu", weights_only=True)
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            torch.set_rng_state(saved["cpu_rng"])
            if saved["cuda_rng"] is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"])
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            mlflow.set_tag("gpu", torch.cuda.get_device_name(device))
        mlflow.log_dict(sampling, "sampling.json")
        mlflow.log_dict(generation_kwargs(config, tokenizer), "generation.json")
        timings = state["step_seconds"]
        features = Counter(state["feature_counts"])

        def validate():
            step = state["step"]
            print(f"{condition} · step {step}/{ends_at} · начинаем validation ({len(evaluation)} сегментов)", flush=True)

            def progress(count, total):
                print(f"{condition} · step {step}/{ends_at} · validation {count}/{total} сегментов", flush=True)

            predictions = predict(config, model, tokenizer, evaluation, progress=progress)
            result = translation_scores(validation, predictions, corpus, links, config["benchmark"])
            main_score = result["corpus"]["chrf"]
            if main_score > state["best_chrf"]:
                state.update(best_step=step, best_chrf=main_score, best_validation=result)
            checkpoint = _save_checkpoint(directory, model, optimizer, scaler, state, predictions)
            mlflow.log_metrics({
                "validation_chrf": main_score, "peak_cuda_bytes": state["peak_cuda_bytes"],
                **{f"validation_chrf_{name}": score["chrf"] for name, score in result["slices"].items()},
            }, step=step)
            with note.open("a", encoding="utf-8") as file:
                file.write(f"\nШаг {step}. Validation chrF2 {main_score:.4f}.\n")
            print(f"{condition} · step {step}/{ends_at} · validation chrF2 {main_score:.4f}", flush=True)
            _report_checkpoint(checkpoint, note, state, result)

        if previous and previous.name.startswith("recovery-") and (
            state["step"] % recipe["checkpoint_steps"] == 0 or state["step"] == ends_at
        ):
            validate()
        if training:
            print(f"{condition} · обучение · шаг {state['step']}/{ends_at}", flush=True)
        for step, rows in enumerate(batched(training, batch), state["step"] + 1):
            model.train()
            for group in optimizer.param_groups:
                group["lr"] = recipe["learning_rate"] * min(1.0, step / max(1, recipe["warmup_steps"]))
            start = time.monotonic()
            loss, source_tokens, target_tokens, retries, grad_norm = _update(
                {**config, "experiments": training_recipe}, model, tokenizer, optimizer, scaler, rows,
            )
            timings.append(time.monotonic() - start)
            state["step"] = step
            for key, increment in (("source_tokens", source_tokens), ("target_tokens", target_tokens), ("amp_retries", retries)):
                state[key] += increment
            for row in rows:
                features.update(row["features"])
            mlflow.log_metrics({
                "loss": loss, "learning_rate": optimizer.param_groups[0]["lr"], "optimizer_step_seconds": timings[-1],
                "grad_norm": grad_norm, "examples_seen": step * batch, "optimizer_updates": step,
                "source_tokens": state["source_tokens"], "target_tokens": state["target_tokens"], "amp_retries": state["amp_retries"],
            }, step=step)
            if step % TRAIN_PROGRESS_EVERY == 0 or step in {1, ends_at}:
                print(f"{condition} · step {step}/{ends_at} · loss {loss:.4f}", flush=True)
            validation_due = step % recipe["checkpoint_steps"] == 0 or step == ends_at
            if validation_due or step % RECOVERY_EVERY == 0:
                state["feature_counts"] = dict(features)
                if device.type == "cuda":
                    state["peak_cuda_bytes"] = max(state["peak_cuda_bytes"], torch.cuda.max_memory_allocated(device))
                checkpoint = _save_checkpoint(directory, model, optimizer, scaler, state)
                print(f"{condition} · step {step}/{ends_at} · сохранён {checkpoint.name}", flush=True)
                _report_checkpoint(checkpoint, note, state)
                for obsolete in sorted(directory.glob("recovery-[0-9][0-9][0-9][0-9]"))[:-2]:
                    shutil.rmtree(obsolete)
            if validation_due:
                validate()
        best = directory / f"checkpoint-{state['best_step']:04d}"
        if best != previous or training:
            print(f"{condition} · повторная загрузка {best.name} и проверка validation", flush=True)
            del optimizer, model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            best_model = load_adapter(config, work, device, best)
            reloaded = predict(config, best_model, tokenizer, evaluation, progress=lambda count, total: print(
                f"{condition} · проверка {best.name} · validation {count}/{total} сегментов", flush=True,
            ))
            saved_predictions = list(read_jsonl(best / "validation-predictions.jsonl"))
            if reloaded != saved_predictions:
                raise RuntimeError(f"Reloaded adapter changed validation predictions: {best}")
        checkpoint_files = {
            name: file_sha256(best / name) for name in (*ADAPTER_FILES, "validation-predictions.jsonl")
        }
        report = {
            **identity, "phase": phase, "run_id": note.stem, "training_run_ids": state["training_run_ids"],
            "selected_checkpoint": best.name, "last_checkpoint": f"checkpoint-{ends_at:04d}",
            "checkpoint_files": checkpoint_files, "steps": ends_at, "examples_seen": ends_at * batch,
            "train_ids_sha256": fingerprint([corpus.revision, scheduled[:ends_at * batch]]),
            "unique_train_pairs": len(set(scheduled[:ends_at * batch])), "sampling": sampling,
            "validation": state["best_validation"], "source_tokens": state["source_tokens"],
            "target_tokens": state["target_tokens"], "median_step_seconds": median(timings),
            "peak_cuda_bytes": state["peak_cuda_bytes"], "features": state["feature_counts"],
        }
        comparisons = _validation_comparisons(root, condition, phase, report["validation"], identity)
        report["validation_comparisons"] = comparisons
        report["run_fingerprint"] = fingerprint(report)
        mlflow.log_artifact(str(best / "validation-predictions.jsonl"))
        mlflow.log_dict(report, "experiment-manifest.json")
        mlflow.log_metric("best_validation_chrf", state["best_chrf"])
        for baseline, comparison in comparisons.items():
            mlflow.log_metric(f"validation_chrf_delta_vs_{baseline}", comparison["chrf_delta"])
        with note.open("a", encoding="utf-8") as file:
            file.write(f"\nВыбран {best.name}. Validation chrF2 {state['best_chrf']:.4f}.\n")
        with TemporaryDirectory(dir=directory) as scratch:
            temporary = Path(scratch) / target.name
            write_json(temporary, report)
            temporary.replace(target)
    print(json.dumps({"manifest": str(target), "run_id": note.stem, "validation_chrf": state["best_chrf"]}))
    return target
