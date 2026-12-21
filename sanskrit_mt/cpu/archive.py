"""Publish aggregate summaries from selected local runs or check a committed snapshot."""

import argparse
from contextlib import closing
from pathlib import Path
import re
import sqlite3

from ..config import PROJECT, file_sha256, read_json, write_json
from .common import SOURCES, VALIDATION_IDS

PACKAGES = {
    "numpy",
    "scipy",
    "sacrebleu",
    "scikit-learn",
    "mlflow",
    "torch",
    "peft",
    "transformers",
    "tokenizers",
    "indic-transliteration",
    "matplotlib",
}


def run_data(root, run_id):
    """Check status, source lock, run notes and metrics before returning aggregates."""
    if not re.fullmatch("[0-9a-f]{32}", run_id):
        raise ValueError(f"Bad run ID {run_id}")
    db = root / "mlflow" / "tracking.db"
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        row = conn.execute(
            "SELECT r.status,t.value FROM runs r JOIN tags t ON t.run_uuid=r.run_uuid "
            "WHERE r.run_uuid=? AND t.key='stage'",
            (run_id,),
        ).fetchone()
        if not row or row[0] != "FINISHED" or not re.fullmatch("cpu-c[0-9]+[a-z]?", row[1]):
            raise ValueError(f"Expected a finished CPU run {run_id}")
        name = row[1].removeprefix("cpu-")
        metrics = dict(
            conn.execute("SELECT key,value FROM latest_metrics WHERE run_uuid=? AND is_nan=0", (run_id,))
        )
    path = root / "mlflow" / "artifacts" / run_id / "artifacts"
    note = root / "runs" / f"{run_id}.md"
    if file_sha256(note) != file_sha256(path / "notes.md"):
        raise ValueError(f"Note differs for {name}")
    env = read_json(path / "environment.json")
    data = read_json(path / "study" / "measurement.json")
    if data["params"]["device"] != "cpu" or data["sources_sha256"] != file_sha256(path / "cpu-sources.json"):
        raise ValueError(f"Check device or sources for {name}")
    if metrics != {**data["metrics"], "elapsed_seconds": data["elapsed_seconds"]}:
        raise ValueError(f"Metrics differ for {name}")
    summary = path / "study" / "summary.json"
    manifest = {
        "run_id": run_id,
        "summary_sha256": file_sha256(summary),
        "sources_sha256": data["sources_sha256"],
        "note_sha256": file_sha256(note),
        "params": data["params"],
        "inputs": data["inputs"],
        "python": env["python"],
        "packages": {k: v for k, v in sorted(env["packages"].items()) if k.lower() in PACKAGES},
    }
    return name, manifest, summary


def verify(root, snapshot, local=False):
    """Verify aggregate hashes and IDs. Git-only verification needs no data cache."""
    folder = root / "cpu"
    for name, item in snapshot.items():
        run_id = item["run_id"]
        note = root / "runs" / f"{run_id}.md"
        if item["summary_sha256"] != file_sha256(folder / f"{name}.json") or item[
            "note_sha256"
        ] != file_sha256(note):
            raise ValueError(f"Snapshot changed for {name}")
        if f"`cpu-{name}`" not in note.read_text(encoding="utf-8"):
            raise ValueError(f"Wrong stage for {name}")
        if item["params"]["device"] != "cpu" or item["sources_sha256"] != file_sha256(SOURCES):
            raise ValueError(f"Wrong device or version of inputs for {name}")
        if item["inputs"].get("validation_ids", VALIDATION_IDS) != VALIDATION_IDS:
            raise ValueError(f"Unexpected validation set for {name}")
        if local:
            key, manifest, _ = run_data(root, run_id)
            if key != name or item != manifest:
                raise ValueError(f"Local MLflow snapshot differs for {name}")
        print(f"{name}: {run_id} OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=PROJECT / "history")
    parser.add_argument("--add", nargs="+", help="Copy summaries by explicit local MLflow run ID")
    parser.add_argument("--local", action="store_true", help="Compare the snapshot to local MLflow as well")
    args = parser.parse_args()
    root = args.history
    path = root / "cpu" / "manifest.json"
    if not path.exists() and not args.add:
        parser.error("Provide runs with --add for the initial snapshot")
    snapshot = read_json(path) if path.exists() else {}
    if args.add:
        path.parent.mkdir(parents=True, exist_ok=True)
        for run_id in args.add:
            name, manifest, summary = run_data(root, run_id)
            dest = path.parent / f"{name}.json"
            if dest.exists() and file_sha256(dest) != manifest["summary_sha256"]:
                raise FileExistsError(f"Refusing to overwrite {dest}")
            if name in snapshot and snapshot[name] != manifest:
                raise ValueError(f"A different {name} has already been published")
            if not dest.exists():
                dest.write_bytes(summary.read_bytes())
            snapshot[name] = manifest
        write_json(path, dict(sorted(snapshot.items())))
    verify(root, snapshot, args.local)


if __name__ == "__main__":
    main()
