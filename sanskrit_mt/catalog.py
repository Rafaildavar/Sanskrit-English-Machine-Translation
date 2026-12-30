import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from tracking import tracked_run
import mlflow

from .config import PROJECT, fingerprint, write_json
from .corpus import model_source, normalize, normalized_hashes, prepare_corpus

CATALOG_SPEC = PROJECT / "configs" / "catalog.json"
PARTITIONS = {"train": "train", "validation": "val", "test": "test"}


def _git_blob_id(path: Path) -> str:
    with path.open("rb") as file:
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
        while data := file.read(1 << 20):
            digest.update(data)
    return digest.hexdigest()


def catalog_file(spec: dict, directory: Path, name: str) -> Path:
    path = directory / name
    expected = spec["files"][name]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['revision']}/{name}"
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as output, urlopen(url, timeout=90) as response:
            while data := response.read(1 << 20):
                output.write(data)
            output.close()
            if _git_blob_id(Path(output.name)) != expected:
                raise ValueError(f"Git blob hash mismatch for {name}")
            Path(output.name).replace(path)
    if _git_blob_id(path) != expected:
        raise ValueError(f"Git blob hash mismatch for {path}")
    return path


def _work_id(name: str) -> str | None:
    stem = Path(name).stem
    if stem.startswith("itihasa-"):
        return None
    for suffix in ("_train", "_val", "_test"):
        if stem.endswith(suffix):
            return stem.removesuffix(suffix)
    return stem


def link_works(config: dict, work: Path, splits: tuple[str, ...]) -> Path:
    corpus, _ = prepare_corpus(config, work)
    spec = json.loads(CATALOG_SPEC.read_text(encoding="utf-8"))
    source = work / "catalog" / spec["revision"]
    identity = {
        "catalog_repo": spec["repo"], "revision": spec["revision"], "splits": list(splits),
        "prepared_fingerprint": corpus.manifest["fingerprint"], "policy_version": 1,
    }
    directory = work / "metadata" / fingerprint(identity)[:16]
    if (directory / "manifest.json").exists():
        print(f"Reused {directory}")
        return directory
    catalog = defaultdict(list)
    path = catalog_file(spec, source, "final_catalog.tsv")
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            catalog[_work_id(row["Filename"])].append(row)

    with tracked_run(
        "Привязка произведений Mitrasaṃgraha",
        stage="work-metadata", config=identity,
        rationale=(
            "Привязываем запись HF по совпадению нормализованной пары с конкретной "
            "строкой файла авторов из того же сплита. Принадлежность к произведению "
            "берём из файла авторов. Лицензию и жанр переносим из каталога "
            "по однозначному имени. Группировку по соседству в HF не используем."
        ),
    ) as note:
        directory.mkdir(parents=True, exist_ok=True)
        summary = {}
        malformed = 0
        links = directory / "work_links.jsonl"
        with links.open("w", encoding="utf-8") as output:
            for split in splits:
                keys = defaultdict(list)
                files = [name for name in spec["files"] if name.startswith(f"data/{PARTITIONS[split]}/")]
                for name in files:
                    path = catalog_file(spec, source, name)
                    with path.open(encoding="utf-8", newline="") as file:
                        for index, pair in enumerate(csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE)):
                            if len(pair) != 2:
                                malformed += 1
                                continue
                            _, key = normalized_hashes(model_source(pair[0])[0], normalize(pair[1]))
                            if key:
                                keys[key].append((name, index))
                counts = Counter()
                for row in corpus.rows(split):
                    matches = keys.get(row["pair_hash"], [])
                    works = {_work_id(name) for name, _ in matches}
                    work_id = next(iter(works)) if len(works) == 1 else None
                    if len(matches) == 1:
                        status = "unique_segment"
                    elif work_id is not None:
                        status = "ambiguous_segment_same_work"
                    elif matches:
                        status = "ambiguous_work"
                    else:
                        status = "missing"
                    catalog_matches = catalog.get(work_id, []) if work_id else []
                    counts[status] += 1
                    counts["known_work"] += work_id is not None
                    counts["known_catalog_entry"] += len(catalog_matches) == 1
                    output.write(json.dumps({
                        "id": corpus.id(row), "status": status, "work_id": work_id,
                        "sources": [{"file": name, "row_index": index} for name, index in matches],
                        "catalog": catalog_matches[0] if len(catalog_matches) == 1 else None,
                    }, ensure_ascii=False) + "\n")
                summary[split] = {"rows": corpus.manifest["splits"][split]["rows"], **counts}
        report = {**identity, "coverage": summary, "malformed_source_rows": malformed, "run_id": note.stem}
        write_json(directory / "manifest.json", report)
        mlflow.log_artifacts(str(directory))
        with note.open("a", encoding="utf-8") as file:
            file.write(f"\n## Результат\n\n`{json.dumps(summary, ensure_ascii=False)}`\n")
    print(json.dumps(report, ensure_ascii=False))
    print(directory)
    return directory
