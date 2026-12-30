import argparse
import json
from pathlib import Path

from tracking import tracked_run
import mlflow

from .config import DEFAULT_CONFIG, DEFAULT_WORK_DIR, PROJECT, SPLITS, load_config
from .experiments import CONDITIONS


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sanskrit_mt")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    metadata = commands.add_parser("link-works")
    metadata.add_argument("--splits", nargs="+", choices=SPLITS, default=["validation", "test"])

    for name in ("b0", "b1-eval", "candidates"):
        command = commands.add_parser(name)
        command.add_argument("--split", choices=("validation", "test"), default="validation")
        command.add_argument("--limit", type=_positive)
        command.add_argument("--batch-size", type=_positive)
        command.add_argument("--device", default="auto")
        command.add_argument("--dtype", choices=("float32", "bfloat16", "float16"))
        if name != "b0":
            command.add_argument("--checkpoint", type=Path, required=True)
        if name == "candidates":
            command.add_argument("--freeze", type=Path)

    train = commands.add_parser("b1")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--device", choices=("auto", "cpu"), default="auto")

    terms = commands.add_parser("train-terms")
    terms.add_argument("--limit", type=_positive, default=15)
    sample = commands.add_parser("sample-terms")
    sample.add_argument("--lexicon", type=Path, required=True)
    sample.add_argument("--split", choices=("validation", "test"), required=True)
    sample.add_argument("--limit", type=_positive, default=100)
    for name in ("tune-terms", "rerank-terms"):
        command = commands.add_parser(name)
        command.add_argument("--lexicon", type=Path, required=True)
        command.add_argument("--candidates", type=Path, required=True)
        command.add_argument("--sample", type=Path, required=True)
        if name == "tune-terms":
            command.add_argument("--test-sample", type=Path, required=True)
        else:
            command.add_argument("--freeze", type=Path, required=True)
            command.add_argument("--work-links", type=Path)
    expert = commands.add_parser("score-experts")
    expert.add_argument("--key", type=Path, required=True)
    expert.add_argument("--annotations", type=Path, required=True)
    expert.add_argument("--work-links", type=Path)
    train_experiment = commands.add_parser("experiment-train")
    test_experiment = commands.add_parser("experiment-test")
    for experiment in (train_experiment, test_experiment):
        experiment.add_argument("condition", choices=CONDITIONS)
        experiment.add_argument("--lexicon", type=Path)
        experiment.add_argument("--device", default="auto")
    train_experiment.add_argument("--resume", action="store_true")
    train_experiment.add_argument("--smoke", action="store_true")
    train_experiment.add_argument("--extend", action="store_true")
    test_experiment.add_argument("--extended", action="store_true")
    commands.add_parser("experiment-select")
    freeze_experiment = commands.add_parser("experiment-freeze")
    freeze_experiment.add_argument("--lexicon", type=Path, required=True)
    score_experiment = commands.add_parser("experiment-score")
    score_experiment.add_argument("--lexicon", type=Path, required=True)
    score_experiment.add_argument("--paper-scores", type=Path)
    score_experiment.add_argument("--bleurt-checkpoint", type=Path)
    export = commands.add_parser("export-runs")
    export.add_argument("bundle", type=Path)
    export.add_argument("--run-id", action="append", default=[])
    export.add_argument("--stage-prefix")
    archive_import = commands.add_parser("import-runs")
    archive_import.add_argument("bundle", type=Path)

    args = parser.parse_args()
    experiment_config = PROJECT / "configs" / "experiments.toml" if args.command.startswith("experiment-") else None
    config = load_config(args.config, experiment_config, args.overlay)
    work = args.work_dir.resolve()

    if args.command == "audit":
        _audit(config, work)
    elif args.command == "link-works":
        from .catalog import link_works

        link_works(config, work, tuple(dict.fromkeys(args.splits)))
    elif args.command == "b1":
        from .training import train_b1

        train_b1(config, work, resume=args.resume, device=args.device)
    elif args.command == "train-terms":
        from .terminology.proposals import propose_terms

        propose_terms(config, work, args.limit)
    elif args.command == "sample-terms":
        from .terminology.experiment import select_terms

        select_terms(config, work, args.lexicon, args.split, args.limit)
    elif args.command == "tune-terms":
        from .terminology.experiment import tune_terms

        tune_terms(config, work, args.lexicon, args.candidates, args.sample, args.test_sample)
    elif args.command == "rerank-terms":
        from .terminology.experiment import rerank_terms

        rerank_terms(config, work, args.lexicon, args.candidates, args.sample, args.freeze, args.work_links)
    elif args.command == "score-experts":
        from .terminology.statistics import score_experts

        score_experts(work, args.key, args.annotations, args.work_links)
    elif args.command.startswith("experiment-"):
        _experiment(config, work, args)
    elif args.command == "export-runs":
        from .run_archive import export_runs

        export_runs(args.bundle, args.run_id, stage_prefix=args.stage_prefix)
    elif args.command == "import-runs":
        from .run_archive import import_runs

        import_runs(args.bundle)
    else:
        from .nllb import evaluate_model

        for name in ("batch_size", "dtype"):
            if (value := getattr(args, name)) is not None:
                config["decode"][name] = value
        evaluate_model(
            config, work, command=args.command, split=args.split, limit=args.limit,
            device_name=args.device, checkpoint=getattr(args, "checkpoint", None),
            frozen=getattr(args, "freeze", None),
        )


def _experiment(config, work, args):
    if args.command == "experiment-train":
        from .experiments.training import train_experiment

        train_experiment(
            config, work, args.condition, resume=args.resume, smoke=args.smoke,
            extend=args.extend, lexicon=args.lexicon, device_name=args.device,
        )
    elif args.command == "experiment-test":
        from .experiments.evaluation import test_experiment

        test_experiment(
            config, work, args.condition, extended=args.extended, lexicon=args.lexicon, device_name=args.device,
        )
    elif args.command == "experiment-select":
        from .corpus import prepare_corpus
        from .experiments.evaluation import extension_selection

        corpus, _ = prepare_corpus(config, work)
        print(json.dumps(extension_selection(config, work, corpus), ensure_ascii=False, indent=2))
    elif args.command == "experiment-freeze":
        from .experiments.evaluation import freeze_experiments

        freeze_experiments(config, work, args.lexicon)
    else:
        from .experiments.evaluation import score_experiments

        score_experiments(config, work, args.lexicon, args.paper_scores, args.bleurt_checkpoint)


def _audit(config: dict, work: Path) -> None:
    from .corpus import prepare_corpus

    with tracked_run(
        "Аудит закреплённого корпуса Mitrasaṃgraha",
        stage="data-audit",
        config={"data": config["data"]},
        rationale=(
            "## Обоснование\n\n"
            "Сохраняем индексы официального релиза. Сравниваем исходники после "
            "нормализации Unicode и письменности, чтобы совпадения IAST и деванагари "
            "не попадали в обучение и поиск контекстов."
        ),
    ) as note:
        corpus, reused = prepare_corpus(config, work)
        audit = {**corpus.manifest, "content_sha256": corpus.content_sha256}
        mlflow.log_dict(audit, "audit.json")
        mlflow.log_artifact(str(corpus.directory / "train_excluded.jsonl"))
        mlflow.log_metrics({
            **{f"{split}_rows": audit["splits"][split]["rows"] for split in SPLITS},
            "eligible_train_rows": audit["train_eligible"],
            "train_release_minus_published": audit["release_minus_published"],
        })
        mlflow.set_tag("prepared_fingerprint", audit["fingerprint"])
        counts = ", ".join(f"{split} {audit['splits'][split]['rows']:,}" for split in SPLITS)
        with note.open("a", encoding="utf-8") as file:
            file.write(
                f"\n## Результат\n\nРелиз содержит {counts} строк. "
                f"К обучению допущено {audit['train_eligible']:,} строк. "
                "Точные повторы, письменности и пересечения по каждой паре сплитов "
                "сохранены в `audit.json`.\n"
            )
    print(json.dumps({
        "run_id": note.stem, "prepared": str(corpus.directory),
        "reused": reused, "manifest": audit,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
