"""Shared pinned data, group statistics and local artifacts for the CPU series."""

from collections import defaultdict
from functools import cached_property
from pathlib import Path
import unicodedata

import numpy as np

from ..config import (
    DEFAULT_CONFIG,
    PROJECT,
    file_sha256,
    fingerprint,
    load_config,
    read_json,
    read_jsonl,
    write_jsonl,
)
from ..corpus import normalize, prepare_corpus
from ..metrics import corpus_chrf

SEED = 42
SOURCES = PROJECT / "configs" / "cpu-sources.json"
VALIDATION_IDS = "89171f874fab08b41c6fb2b5242511f07c456300c35c976a832b90b928076501"
KAGGLE_RUNS = {"e1": "132e8411c7fc4955b6b1a46c1b05951f", "e2": "051e74cd9ab943d6829efc9cbaee5a44"}


def ascii_text(text):
    """Strip diacritics without discarding punctuation or word boundaries."""
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def groups(values):
    result = defaultdict(list)
    for i, key in enumerate(values):
        result[key].append(i)
    return dict(sorted(result.items()))


def interval(samples):
    return np.quantile(samples, [0.025, 0.975], axis=0).tolist()


def paired_mean(diffs, labels=None, draws=2000):
    """Paired, row-weighted difference resampling whole groups."""
    values = np.asarray(diffs, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite, nonempty pairs")
    if labels is None:
        labels = list(range(len(values)))
    if len(labels) != len(values):
        raise ValueError("One group per observation required")
    indices = list(groups(labels).values())
    totals = np.array([values[idx].sum() for idx in indices])
    counts = np.array([len(idx) for idx in indices])
    rng = np.random.default_rng(SEED)
    estimates = []
    for start in range(0, draws, 100):
        sample = rng.integers(len(counts), size=(min(100, draws - start), len(counts)))
        estimates.extend(totals[sample].sum(1) / counts[sample].sum(1))
    return {
        "delta": float(values.mean()),
        "n": len(values),
        "clusters": len(counts),
        "ci95": interval(estimates) if len(counts) > 1 else None,
        "draws": draws,
    }


def chrf(hyps, refs):
    return corpus_chrf(hyps, refs)["chrf"]


def check(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing pinned input {path}")
    if file_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


class Study:
    def __init__(self, work: Path, code: str):
        self.work = work.resolve()
        self.code = code
        self.base = self.work / "cpu"
        self.out = self.base / code
        self.out.mkdir(parents=True, exist_ok=True)
        self.sources = read_json(SOURCES)
        self.config = load_config(DEFAULT_CONFIG)
        self.inputs = {}
        self.params = {"device": "cpu", "seed": SEED, "data": self.config["data"]["revision"]}
        self.metrics = {}
        self.notes = []

    def data(self, name):
        info = self.sources["public"][name]
        self.inputs[name] = info["sha256"]
        return check(self.base / "sources" / name, info["sha256"])

    def hf_dir(self, folder):
        names = [name for name in self.sources["public"] if name.startswith(folder + "/")]
        if not names:
            raise ValueError(f"Missing model {folder}")
        for name in names:
            self.data(name)
        return self.base / "sources" / folder

    @cached_property
    def corpus(self):
        corpus, _ = prepare_corpus(self.config, self.work)
        self.inputs["corpus"] = corpus.manifest["fingerprint"]
        return corpus

    def links(self, split):
        if split not in {"validation", "train"}:
            raise ValueError("Expected train or validation")
        spec = read_json(PROJECT / "configs" / "catalog.json")
        for manifest in sorted((self.work / "metadata").glob("*/manifest.json")):
            info = read_json(manifest)
            if (
                info["revision"] == spec["revision"]
                and split in info["splits"]
                and self.corpus.matches_prepared(info)
            ):
                path = manifest.parent / "work_links.jsonl"
                self.inputs["links_" + split] = file_sha256(path)
                prefix = f"{self.corpus.revision}:{split}:"
                for record in read_jsonl(path):
                    if record["id"].startswith(prefix):
                        yield record
                return
        raise FileNotFoundError(f"Run link-works for {split}")

    @cached_property
    def validation(self):
        rows = []
        for original, link in zip(self.corpus.rows("validation"), self.links("validation"), strict=True):
            identifier = self.corpus.id(original)
            if link["id"] != identifier or original["row_idx"] != len(rows):
                raise ValueError("Metadata order mismatch")
            book = link["work_id"]
            if not book and all("/itihasa-" in x["file"] for x in link["sources"]):
                book = "itihasa"
            if not book:
                raise ValueError("Missing validation group")
            meta = link["catalog"] or {}
            rows.append(
                {
                    "id": identifier,
                    "i": original["row_idx"],
                    "work": book,
                    "genre": meta.get("category", "unknown"),
                    "period": meta.get("period", "unknown"),
                    "translator": (meta.get("Translator") or "unknown").strip(),
                    "sa": normalize(original["sanskrit"]),
                    "deva": original["model_source"],
                    "en": normalize(original["english"]),
                    "script": original["script"],
                }
            )
        digest = fingerprint([r["id"] for r in rows])
        if digest != VALIDATION_IDS or len(rows) != self.config["data"]["expected_rows"]["validation"]:
            raise ValueError("Unexpected validation IDs")
        self.inputs["validation_ids"] = digest
        return rows

    def kaggle(self, system, step, filename):
        suffix = f"/runs/{system}/checkpoint-{step:04d}/{filename}"
        (name,) = [name for name in self.sources["kaggle"] if name.endswith(suffix)]
        digest = self.sources["kaggle"][name]
        self.inputs[name] = digest
        self.params[system + "_run"] = KAGGLE_RUNS[system]
        return check(self.work / name, digest)

    def predictions(self, system, step=384):
        path = self.kaggle(system, step, "validation-predictions.jsonl")
        records = list(read_jsonl(path))
        if [r["id"] for r in records] != [r["id"] for r in self.validation]:
            raise ValueError(f"Prediction ID mismatch: {path}")
        return [r["prediction"] for r in records]

    def rows(self, name, records):
        write_jsonl(self.out / (name + ".jsonl"), records)

    def log(self, metrics, note):
        self.metrics.update(metrics)
        self.notes.append(note)


def gita(study):
    """Match the 219 validation segments to 5.25–11.44. Exclude merged verse spans."""
    # Monotone alignment of Sanskrit readings, checked at all ten non-1:1 boundaries.
    merged = {2: 2, 14: 2, 15: 2, 21: 3, 22: 2, 141: 2, 148: 2, 187: 2, 202: 2, 216: 2}
    verses = {v["id"]: v for v in read_json(study.data("gita-verse.json"))}
    english = defaultdict(dict)
    for t in read_json(study.data("gita-translation.json")):
        if t["lang"] == "english" and t["author_id"] in {16, 18, 19, 21}:
            english[t["verse_id"]][str(t["author_id"])] = normalize(t["description"])
    aligned, number = [], 229
    for row in study.validation:
        if row["work"] != "GE07bhg":
            continue
        i = row["i"]
        if i in merged:
            number += merged[i]
            continue
        v = verses[number]
        canonical = "".join(c if c not in "।॥.0123456789" else " " for c in v["text"])
        versions = {"M": row["en"], **english[number]}
        if len(versions) != 5 or not all(versions.values()):
            raise ValueError(f"Incomplete verse {number}")
        aligned.append(
            {
                **row,
                "number": number,
                "chapter": v["chapter_number"],
                "verse": v["verse_number"],
                "continuous": normalize(canonical),
                "versions": versions,
            }
        )
        number += 1
    if number != 459 or len(aligned) != 209:
        raise ValueError("Check Gita verse alignment")
    return aligned


def mitra_items(study):
    """Restrict the external annotations to the authors' train IDs and verify both sides."""
    items = [x for x in read_json(study.data("lex-items.json")) if x["id"].startswith("train/")]
    wanted = {(normalize(x["sanskrit"]), normalize(x["english"])) for x in items}
    found = {}
    for row in study.corpus.rows("train"):
        key = (normalize(row["sanskrit"]), normalize(row["english"]))
        if key in wanted:
            found[key] = (study.corpus.id(row), bool(row["eligible_train"]))
    for x in items:
        key = normalize(x["sanskrit"]), normalize(x["english"])
        x["corpus_id"], x["eligible"] = found[key]
    if len(items) != 80 or len(found) != len(items):
        raise ValueError("Unexpected train match count")
    return items
