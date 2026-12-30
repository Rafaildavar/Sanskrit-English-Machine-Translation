import json
import re
import shutil
import time
from itertools import batched
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

import tracking
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

ARCHIVE_FORMAT = "sanskrit-mt-mlflow/1"
FINISHED_STATES = {"FINISHED", "FAILED", "KILLED"}
SOURCE_TAG = "portable.source_run_id"
DONE_TAG = "portable.import_complete"
SNAPSHOT_TAG = "portable.snapshot_time_ms"


def _client() -> MlflowClient:
    tracking.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    return MlflowClient(tracking_uri=tracking.TRACKING_URI)


def _artifacts(uri: str) -> Path:
    location = urlsplit(uri)
    path = Path(unquote(location.path)).resolve()
    if location.scheme != "file" or not path.is_relative_to(tracking.ARTIFACT_DIR.resolve()):
        raise ValueError(f"Expected a local MLflow artifact URI: {uri}")
    return path


def export_runs(
    bundle: Path, ids: list[str], *, include_active: bool = False, stage_prefix: str | None = None,
) -> None:
    client = _client()
    experiment = client.get_experiment_by_name(tracking.EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError("No runs to export")
    accepted_states = FINISHED_STATES | ({"RUNNING"} if include_active else set())
    if ids:
        runs = [client.get_run(run_id) for run_id in dict.fromkeys(ids)]
        if any(run.info.experiment_id != experiment.experiment_id for run in runs):
            raise ValueError("A requested run belongs to a different MLflow experiment")
    else:
        runs = []
        token = None
        while True:
            page = client.search_runs([experiment.experiment_id], page_token=token)
            runs.extend(run for run in page if run.info.status in accepted_states)
            token = page.token
            if not token:
                break
    if stage_prefix:
        runs = [run for run in runs if run.data.tags.get("stage", "").startswith(stage_prefix)]
    if not runs or any(run.info.status not in accepted_states for run in runs):
        raise ValueError("No runs with exportable status")

    bundle = bundle.resolve()
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=bundle.parent) as scratch:
        archive = Path(scratch) / "runs.zip"
        metadata = []
        with ZipFile(archive, "w", ZIP_DEFLATED) as output:
            for run in runs:
                run_id = run.info.run_id
                source = _artifacts(run.info.artifact_uri)
                prefix = f"runs/{run_id}"
                metrics = [
                    [metric.key, metric.value, metric.timestamp, metric.step]
                    for key in run.data.metrics for metric in client.get_metric_history(run_id, key)
                ]
                snapshot_time = time.time_ns() // 1_000_000 if run.info.status == "RUNNING" else None
                metadata.append({
                    "id": run_id, "name": run.info.run_name,
                    "status": "KILLED" if snapshot_time else run.info.status,
                    "start_time": run.info.start_time, "end_time": snapshot_time or run.info.end_time,
                    "snapshot_time_ms": snapshot_time,
                    "params": run.data.params, "tags": run.data.tags, "metrics": metrics,
                })
                local_note = tracking.NOTES_DIR / f"{run_id}.md"
                for path in source.rglob("*"):
                    if path.is_file() and not (local_note.is_file() and path == source / "notes.md"):
                        output.write(path, f"{prefix}/artifacts/{path.relative_to(source).as_posix()}")
                if local_note.is_file():
                    output.write(local_note, f"{prefix}/artifacts/notes.md")
            output.writestr(
                "manifest.json",
                json.dumps({"format": ARCHIVE_FORMAT, "runs": metadata}, ensure_ascii=False),
            )
        archive.replace(bundle)
    print(f"Exported {len(runs)} runs to {bundle}")


def _tags(source: dict) -> dict:
    return {
        key: value for key, value in source["tags"].items()
        if key not in {"mlflow.runName", "history.note", SOURCE_TAG, DONE_TAG, SNAPSHOT_TAG}
    }


def _destination(client: MlflowClient, experiment_id: str, source: dict):
    source_id = source["id"]
    if not re.fullmatch(r"[a-f0-9]{32}", source_id):
        raise ValueError(f"Invalid original MLflow run ID: {source_id}")
    existing = client.search_runs([experiment_id], f"tags.`{SOURCE_TAG}` = '{source_id}'")
    if existing:
        return existing[0]
    return client.create_run(
        experiment_id, start_time=source["start_time"], run_name=source["name"],
        tags={**_tags(source), SOURCE_TAG: source_id},
    )


def import_runs(bundle: Path) -> None:
    client = _client()
    experiment = client.get_experiment_by_name(tracking.EXPERIMENT_NAME)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        tracking.EXPERIMENT_NAME, artifact_location=tracking.ARTIFACT_DIR.as_uri(),
    )
    tracking.NOTES_DIR.mkdir(parents=True, exist_ok=True)
    with ZipFile(bundle) as archive, TemporaryDirectory() as scratch:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["format"] != ARCHIVE_FORMAT:
            raise ValueError("Unrecognized MLflow run archive")
        for source in manifest["runs"]:
            if source["status"] not in FINISHED_STATES:
                raise ValueError(f"Unrecognized archived status {source['status']}")
            run = _destination(client, experiment_id, source)
            run_id = run.info.run_id
            if run.data.tags.get(DONE_TAG) == "true":
                print(f"{source['id']} → {run_id} (already imported)")
                continue
            snapshot_time = source.get("snapshot_time_ms")
            if snapshot_time and snapshot_time <= int(run.data.tags.get(SNAPSHOT_TAG, "0")):
                print(f"{source['id']} → {run_id} (snapshot already imported)")
                continue
            for group in batched((Param(key, value) for key, value in source["params"].items()), 100):
                client.log_batch(run_id, params=list(group))
            for group in batched((Metric(*row) for row in source["metrics"]), 500):
                client.log_batch(run_id, metrics=list(group))
            for group in batched((RunTag(key, value) for key, value in _tags(source).items()), 100):
                client.log_batch(run_id, tags=list(group))
            prefix = f"runs/{source['id']}/artifacts/"
            files = Path(scratch) / run_id
            files.mkdir()
            for member in archive.infolist():
                if member.is_dir() or not member.filename.startswith(prefix):
                    continue
                relative = PurePosixPath(member.filename.removeprefix(prefix))
                if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe archive path: {member.filename}")
                path = files.joinpath(*relative.parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as input_file, path.open("wb") as output:
                    shutil.copyfileobj(input_file, output)
            archived_note = files / "notes.md"
            if archived_note.exists():
                note = tracking.NOTES_DIR / f"{run_id}.md"
                text = archived_note.read_text(encoding="utf-8").replace(
                    f"- MLflow Run ID `{source['id']}`",
                    f"- MLflow Run ID `{run_id}`\n- Исходный облачный Run ID `{source['id']}`",
                    1,
                )
                note.write_text(text, encoding="utf-8")
                archived_note.write_text(text, encoding="utf-8")
                client.set_tag(run_id, "history.note", tracking.note_location(note))
            client.log_artifacts(run_id, str(files))
            client.set_terminated(run_id, status=source["status"], end_time=source["end_time"])
            if snapshot_time:
                client.set_tag(run_id, SNAPSHOT_TAG, str(snapshot_time))
            else:
                if SNAPSHOT_TAG in run.data.tags:
                    client.delete_tag(run_id, SNAPSHOT_TAG)
                client.set_tag(run_id, DONE_TAG, "true")
            print(f"{source['id']} → {run_id}")
