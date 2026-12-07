import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT / "configs" / "baseline.toml"
DEFAULT_WORK_DIR = PROJECT / ".cache" / "sanskrit-mt"
SPLITS = ("train", "validation", "test")


def load_config(base: Path, *overlays: Path | None) -> dict[str, Any]:
    with base.open("rb") as file:
        config = tomllib.load(file)
    for overlay in (path for path in overlays if path is not None):
        with overlay.open("rb") as file:
            for name, values in tomllib.load(file).items():
                config[name] = {**config.get(name, {}), **values}
    return config


def fingerprint(value: object) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
