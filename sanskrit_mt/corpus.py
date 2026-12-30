import hashlib
import json
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from functools import cache, cached_property
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from indic_transliteration import sanscript

from .config import SPLITS, file_sha256, fingerprint, write_json

SCHEMA_VERSION = 1
IAST_LETTERS = frozenset("aāiīuūṛṝḷḹeoṃṁḥkgṅcjñṭḍṇtdnpbmyrlvśṣsh")
TRAIN_POLICY = "Use nonempty pairs. Exclude train sources matching validation/test. Keep within-train repeats."


def normalize(text: str | None) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").split())


@cache
def character_script(char: str) -> str:
    if not char.isalpha():
        return ""
    name = unicodedata.name(char, "")
    if name.startswith("LATIN "):
        return "latin"
    if name.startswith("DEVANAGARI "):
        return "devanagari"
    return "other"


def model_source(text: str | None) -> tuple[str, str]:
    text = normalize(text)
    scripts = {script for char in text if (script := character_script(char))}
    if scripts == {"latin"}:
        lower = text.lower()
        letters = {char for char in lower if char.isalpha()}
        if letters <= IAST_LETTERS:
            return normalize(sanscript.transliterate(lower, sanscript.IAST, sanscript.DEVANAGARI)), "iast"
        return text, "latin_other"
    if scripts == {"devanagari"}:
        return text, "devanagari"
    if len(scripts) > 1:
        return text, "mixed"
    return text, "unknown" if text else "empty"


def normalized_hashes(source: str, target: str) -> tuple[str | None, str | None]:
    if not source:
        return None, None
    source_key = hashlib.sha256(source.casefold().encode()).hexdigest()
    pair_key = fingerprint([source_key, target.casefold()]) if target else None
    return source_key, pair_key


def stable_id(revision: str, split: str, index: int) -> str:
    return f"{revision}:{split}:{index}"


def dataset_files(config: dict, work: Path) -> dict[str, Path]:
    data = config["data"]
    directory = work / "dataset" / data["revision"]
    paths = {}
    for split in SPLITS:
        relative = f"data/{split}-00000-of-00001.parquet"
        path = directory / relative
        if not path.is_file():
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                data["repo"], relative, repo_type="dataset",
                revision=data["revision"], local_dir=directory,
            )
        actual = file_sha256(path)
        if actual != data["sha256"][split]:
            raise ValueError(f"SHA-256 mismatch for {path}: {actual}")
        paths[split] = path
    return paths


class Corpus:
    def __init__(self, directory: Path):
        self.directory = directory

    @cached_property
    def manifest(self) -> dict:
        return json.loads((self.directory / "audit.json").read_text(encoding="utf-8"))

    @property
    def revision(self) -> str:
        return self.manifest["provenance"]["data"]["revision"]

    @cached_property
    def content_sha256(self) -> str:
        if digest := self.manifest.get("content_sha256"):
            return digest
        with closing(self.connect()) as conn:
            return _content_digest(conn, self.revision)

    def prepared_identity(self) -> dict:
        return {
            "prepared_fingerprint": self.manifest["fingerprint"],
            "prepared_content_sha256": self.content_sha256,
        }

    def matches_prepared(self, artifact: dict) -> bool:
        if digest := artifact.get("prepared_content_sha256"):
            return digest == self.content_sha256
        return artifact.get("prepared_fingerprint") == self.manifest["fingerprint"]

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"{(self.directory / 'examples.sqlite').as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def rows(self, split: str, limit: int | None = None, *, eligible: bool = False) -> Iterator[sqlite3.Row]:
        condition = " AND eligible_train = 1" if eligible else ""
        with closing(self.connect()) as conn:
            yield from conn.execute(
                f"SELECT * FROM examples WHERE split=?{condition} ORDER BY row_idx LIMIT ?",
                (split, -1 if limit is None else limit),
            )

    def id(self, row: sqlite3.Row) -> str:
        return stable_id(self.revision, row["split"], row["row_idx"])


def _content_digest(conn: sqlite3.Connection, revision: str) -> str:
    digest = hashlib.sha256(revision.encode("utf-8") + b"\n")
    rows = conn.execute(
        """SELECT split, row_idx, sanskrit, english, model_source, script, eligible_train
        FROM examples ORDER BY split, row_idx"""
    )
    for split, index, sanskrit, english, model_source, script, eligible in rows:
        record = [split, index, normalize(sanskrit), normalize(english), model_source, script, eligible]
        digest.update(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def _insert_split(conn: sqlite3.Connection, path: Path, split: str) -> dict:
    stats: Counter = Counter()
    scripts: Counter = Counter()
    row_index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["sanskrit", "english"]):
        values = batch.to_pydict()
        entries = []
        for original, english in zip(values["sanskrit"], values["english"], strict=True):
            source, script = model_source(original)
            target = normalize(english)
            source_key, pair_key = normalized_hashes(source, target)
            scripts[script] += 1
            stats["missing_sanskrit"] += original is None
            stats["missing_english"] += english is None
            stats["empty_sanskrit"] += original is not None and not source
            stats["empty_english"] += english is not None and not target
            stats["nonempty_pairs"] += pair_key is not None
            entries.append((split, row_index, original, english, source, script, source_key, pair_key))
            row_index += 1
        conn.executemany("INSERT INTO examples VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)", entries)
    return {"rows": row_index, **stats, "scripts": dict(sorted(scripts.items()))}


def _overlap(conn: sqlite3.Connection, field: str, left: str, right: str) -> dict:
    rows = conn.execute(
        f"""SELECT COUNT(*), COALESCE(SUM(n_left), 0), COALESCE(SUM(n_right), 0)
        FROM (
            SELECT SUM(split = ?) AS n_left, SUM(split = ?) AS n_right
            FROM examples WHERE split IN (?, ?) AND {field} IS NOT NULL
            GROUP BY {field} HAVING n_left > 0 AND n_right > 0
        )""", (left, right, left, right),
    ).fetchone()
    return dict(zip(("distinct_keys", "left_rows", "right_rows"), rows, strict=True))


def prepare_corpus(config: dict, work: Path) -> tuple[Corpus, bool]:
    data = config["data"]
    provenance = {
        "data": data,
        "schema": SCHEMA_VERSION,
        "unicode": unicodedata.unidata_version,
        "indic_transliteration": version("indic-transliteration"),
        "train_policy": TRAIN_POLICY,
    }
    key = fingerprint(provenance)
    target = work / "prepared" / key[:16]
    if (target / "audit.json").is_file() and (target / "examples.sqlite").is_file():
        corpus = Corpus(target)
        if corpus.manifest["fingerprint"] != key:
            raise ValueError(f"Incompatible prepared corpus at {target}")
        return corpus, True

    paths = dataset_files(config, work)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as scratch:
        directory = Path(scratch) / "corpus"
        directory.mkdir()
        with closing(sqlite3.connect(directory / "examples.sqlite")) as conn:
            conn.executescript("""
                CREATE TABLE examples (
                    split TEXT NOT NULL, row_idx INTEGER NOT NULL, sanskrit TEXT, english TEXT,
                    model_source TEXT NOT NULL, script TEXT NOT NULL, source_hash TEXT, pair_hash TEXT,
                    eligible_train INTEGER NOT NULL, PRIMARY KEY (split, row_idx)
                ) WITHOUT ROWID;
            """)
            splits = {split: _insert_split(conn, paths[split], split) for split in SPLITS}
            actual = {split: stats["rows"] for split, stats in splits.items()}
            if actual != data["expected_rows"]:
                raise ValueError(f"Unexpected pinned dataset row counts: {actual}")
            conn.executescript("""
                CREATE INDEX sources ON examples (source_hash, split);
                CREATE INDEX pairs ON examples (pair_hash, split);
                UPDATE examples AS t SET eligible_train = 1
                  WHERE t.split = 'train' AND t.pair_hash IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM examples AS h
                    WHERE h.source_hash = t.source_hash AND h.split IN ('validation', 'test')
                );
            """)
            overlaps = {}
            for field in ("source_hash", "pair_hash"):
                for split, stats in splits.items():
                    distinct, total = conn.execute(
                        f"SELECT COUNT(DISTINCT {field}), COUNT({field}) FROM examples WHERE split=?",
                        (split,),
                    ).fetchone()
                    stats[field + "_repeats"] = total - distinct
                    stats[field + "_denominator"] = total
                overlaps[field] = {
                    f"{left}__{right}": _overlap(conn, field, left, right)
                    for left, right in combinations(SPLITS, 2)
                }

            exclusion_counts: Counter = Counter()
            with (directory / "train_excluded.jsonl").open("w", encoding="utf-8") as file:
                for index, pair in conn.execute(
                    "SELECT row_idx, pair_hash FROM examples WHERE split='train' AND eligible_train=0"
                ):
                    reason = "empty_pair" if pair is None else "holdout_source_overlap"
                    exclusion_counts[reason] += 1
                    identifier = stable_id(data["revision"], "train", index)
                    file.write(json.dumps({"id": identifier, "reason": reason}) + "\n")
            conn.commit()
            content_sha256 = _content_digest(conn, data["revision"])

        manifest = {
            "fingerprint": key,
            "content_sha256": content_sha256,
            "provenance": provenance,
            "splits": splits,
            "cross_split": overlaps,
            "train_excluded": dict(exclusion_counts),
            "train_eligible": actual["train"] - sum(exclusion_counts.values()),
            "published_train": data["published_train"],
            "release_minus_published": actual["train"] - data["published_train"],
            "id_format": "revision:split:zero_based_parquet_row_index",
            "comparison": "NFC, collapsed whitespace, IAST to Devanagari, casefold, SHA-256",
        }
        write_json(directory / "audit.json", manifest)
        directory.rename(target)
    return Corpus(target), False
