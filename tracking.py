import argparse
import hashlib
import os
import platform
import shlex
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

# MLflow reads this setting when it initializes telemetry at import time.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow
from mlflow.exceptions import MlflowException


PROJECT_DIR = Path(__file__).resolve().parent
HISTORY_DIR = Path(os.environ.get("SANSKRIT_MT_HISTORY_DIR", PROJECT_DIR / "history")).expanduser().resolve()
NOTES_DIR = HISTORY_DIR / "runs"
TRACKING_DIR = HISTORY_DIR / "mlflow"
ARTIFACT_DIR = TRACKING_DIR / "artifacts"
TRACKING_URI = f"sqlite:///{(TRACKING_DIR / 'tracking.db').as_posix()}"
EXPERIMENT_NAME = "sanskrit-english-mt"


def note_location(note: Path) -> str:
    return note.relative_to(PROJECT_DIR).as_posix() if note.is_relative_to(PROJECT_DIR) else str(note)


def _experiment_id() -> str:
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is not None:
        return experiment.experiment_id

    try:
        return mlflow.create_experiment(
            EXPERIMENT_NAME, artifact_location=ARTIFACT_DIR.as_uri()
        )
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
        experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            raise
        return experiment.experiment_id


def _config_params(config: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from _config_params(value, f"{name}.")
        elif value is None or isinstance(value, (str, int, float, bool)):
            yield name, value


def _git_output(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=PROJECT_DIR, capture_output=True, text=True
        )
    except FileNotFoundError:
        return None
    if result.returncode == 0:
        return result.stdout.strip()
    return None


def _environment() -> dict[str, Any]:
    commit = _git_output("rev-parse", "HEAD")
    status = _git_output("status", "--porcelain") if commit else None
    source_files = [
        PROJECT_DIR / "tracking.py", PROJECT_DIR / "pyproject.toml",
        *(PROJECT_DIR / "sanskrit_mt").rglob("*.py"),
        *(PROJECT_DIR / "configs").glob("*.toml"),
    ]
    return {
        "command": shlex.join(sys.orig_argv),
        "cwd": str(Path.cwd()),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": commit,
        "git_dirty": bool(status) if status is not None else None,
        "sources_sha256": {
            path.relative_to(PROJECT_DIR).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(source_files) if path.is_file()
        },
        "packages": {
            package.name: package.version
            for package in distributions()
            if package.name
        },
    }


@contextmanager
def tracked_run(
    name: str,
    *,
    stage: str,
    config: dict[str, Any],
    rationale: str,
    log_system_metrics: bool = False,
) -> Iterator[Path]:
    """Start a local MLflow run and yield its editable Markdown note."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    environment = _environment()

    with mlflow.start_run(
        experiment_id=_experiment_id(),
        run_name=name,
        tags={"stage": stage},
        log_system_metrics=log_system_metrics,
    ) as run:
        run_id = run.info.run_id
        note = NOTES_DIR / f"{run_id}.md"
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        note.write_text(
            f"# {name}\n\n"
            f"- MLflow Run ID `{run_id}`\n"
            f"- Этап `{stage}`\n"
            f"- Начало `{started_at}`\n\n"
            f"{rationale.strip()}\n",
            encoding="utf-8",
        )
        mlflow.set_tag("history.note", note_location(note))
        try:
            mlflow.log_dict(config, "config.json")
            mlflow.log_params(dict(_config_params(config)))
            mlflow.log_dict(environment, "environment.json")
            yield note
        finally:
            mlflow.log_text(note.read_text(encoding="utf-8"), "notes.md")


def _smoke() -> None:
    with tracked_run(
        "Проверка локального MLflow",
        stage="tracking-smoke",
        config={"check": {"storage": "sqlite", "artifact_store": "local"}},
        rationale=(
            "## Цель\n\n"
            "Проверить запись параметров, метрик, артефактов и обоснования "
            "перед прогонами перевода."
        ),
    ) as note:
        mlflow.log_metric("tracking_check", 1.0, step=0)
        mlflow.log_dict({"check": "tracking", "passed": True}, "check.json")
        with note.open("a", encoding="utf-8") as stream:
            stream.write(
                "\n## Наблюдение\n\n"
                "В MLflow отправлены тестовая метрика и артефакт. "
                "Запуск относится к инфраструктуре трекинга.\n"
            )
    print(f"Run ID {note.stem}")
    print(note_location(note))


def main() -> None:
    parser = argparse.ArgumentParser(description="Локальный MLflow проекта")
    parser.add_argument("command", choices=("smoke", "ui"))
    args = parser.parse_args()
    if args.command == "smoke":
        _smoke()
        return

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    os.execv(
        sys.executable,
        [
            sys.executable, "-m", "mlflow", "server",
            "--host", "127.0.0.1",
            "--port", "5000",
            "--backend-store-uri", TRACKING_URI,
            "--no-serve-artifacts",
            "--default-artifact-root", ARTIFACT_DIR.as_uri(),
        ],
    )


if __name__ == "__main__":
    main()
