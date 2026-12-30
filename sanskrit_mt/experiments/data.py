"""Paired training schedules and Sanskrit-only input transformations."""

import random
from collections import Counter, defaultdict
from contextlib import closing
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from indic_transliteration import sanscript

from ..config import fingerprint, read_jsonl, write_jsonl
from ..corpus import model_source, normalize
from ..terminology.lexicon import CONTEXT, ContextIndex, Lexicon

TARGET_LEMMAS = {"dharma", "artha", "karman", "guṇa"}
UNKNOWN = "unknown"


def train_schedule(corpus, condition, recipe, links: Path | None, steps: int):
    """Build a reproducible schedule whose shorter run is a prefix of its extension."""
    batch = recipe["effective_batch"]
    total = steps * batch
    rng = random.Random(recipe["seed"])
    metadata = {}
    if links:
        prefix = f"{corpus.revision}:train:"
        metadata = {
            int(row["id"].removeprefix(prefix)): (row["catalog"] or {}).get("category") or UNKNOWN
            for row in read_jsonl(links) if row["id"].startswith(prefix)
        }
    with closing(corpus.connect()) as conn:
        lengths = ""
        if condition == "e1":
            conn.create_function("normalized_length", 1, lambda text: len(normalize(text)), deterministic=True)
            lengths = ", length(model_source) src_len, normalized_length(english) tgt_len"
        rows = list(conn.execute(
            "SELECT row_idx" + lengths + " FROM examples WHERE split='train' AND eligible_train=1 ORDER BY row_idx",
        ))
    order = [row["row_idx"] for row in rows]
    rng.shuffle(order)
    if not order:
        raise ValueError("No eligible train pairs")
    details = {}
    if condition == "e1":
        ratios = {row["row_idx"]: row["src_len"] / row["tgt_len"] for row in rows}
        groups = defaultdict(list)
        for index, ratio in ratios.items():
            groups[metadata.get(index, UNKNOWN)].append(ratio)
        bounds = {
            group: np.quantile(values, [0.01, 0.99]).tolist()
            for group, values in groups.items() if group != UNKNOWN
        }
        bounds[UNKNOWN] = np.quantile(list(ratios.values()), [0.01, 0.99]).tolist()
        excluded = set()
        for index in order:
            low, high = bounds[metadata.get(index, UNKNOWN)]
            if not low <= ratios[index] <= high:
                excluded.add(index)
        kept = [index for index in order if index not in excluded]
        if len(kept) < total:
            raise ValueError(f"E1 has only {len(kept)} qualifying rows for {total} presentations")
        replacements = iter(index for index in order[total:] if index not in excluded)
        selected = [next(replacements) if index in excluded else index for index in order[:total]]
        details = {
            "ratio_bounds": bounds,
            "eligible_by_category": dict(Counter(metadata.get(index, UNKNOWN) for index in order)),
            "removed_by_category": dict(Counter(metadata.get(index, UNKNOWN) for index in excluded)),
            "replaced_presentations": sum(index in excluded for index in order[:total]),
        }
    elif condition == "e2":
        groups = defaultdict(list)
        for index in order:
            groups[metadata.get(index, UNKNOWN)].append(index)
        categories = sorted(groups)
        draws = rng.choices(categories, weights=[len(groups[name]) ** 0.5 for name in categories], k=total)
        offsets = Counter()
        selected = []
        for name in draws:
            selected.append(groups[name][offsets[name] % len(groups[name])])
            offsets[name] += 1
        details = {
            "eligible_by_category": {name: len(groups[name]) for name in categories},
            "presented_by_category": dict(offsets),
        }
    else:
        if len(order) < total:
            raise ValueError(f"Need {total} eligible train pairs, found {len(order)}")
        selected = order[:total]
    return selected, {"scheduled_presentations": total, **details}


def selected_rows(conn, split, indices):
    """Read rows in schedule order, including repeated presentations."""
    return [
        conn.execute("SELECT * FROM examples WHERE split=? AND row_idx=?", (split, index)).fetchone()
        for index in indices
    ]


def _fold(source_hash: str) -> int:
    return int(source_hash[:16], 16) % 5


class TermInputs:
    """Insert source-span markers and optional train-derived contextual glosses."""

    def __init__(self, path, corpus, hints):
        self.lexicon = Lexicon(path, corpus)
        self.indexes = {}
        if not TARGET_LEMMAS.intersection(self.lexicon.lemmas):
            raise ValueError("Review at least one of dharma, artha, karman or guṇa")
        if hints:
            prefix = f"{corpus.revision}:train:"
            with closing(corpus.connect()) as conn:
                folds = {
                    key[0]: _fold(conn.execute(
                        "SELECT source_hash FROM examples WHERE split='train' AND row_idx=?",
                        (int(key[0].removeprefix(prefix)),),
                    ).fetchone()["source_hash"])
                    for entries in self.lexicon.evidence.values() for key, _, _ in entries
                }
            self.indexes = {
                fold: ContextIndex(self.lexicon, CONTEXT, include=lambda key: folds[key[0]] != fold)
                for fold in range(5)
            }
            self.indexes[None] = ContextIndex(self.lexicon, CONTEXT)

    def convert(self, row):
        """Mark unambiguous whole-word occurrences without reading the English target."""
        source = normalize(row["sanskrit"])
        by_span = defaultdict(list)
        for use in self.lexicon.forms.find(source):
            by_span[use.start, use.end].append(use)
        uses = [hits[0] for hits in by_span.values() if len(hits) == 1 and hits[0].lemma in TARGET_LEMMAS]
        if not uses:
            return row["model_source"], {}
        output, previous, hints = [], 0, 0
        fold = _fold(row["source_hash"]) if row["split"] == "train" else None
        index = self.indexes.get(fold)
        for use in uses:
            output.extend([model_source(source[previous:use.start])[0], "[", model_source(use.form)[0], "]"])
            if index and (sense := index.predict(source, use)) is not None:
                gloss = normalize(self.lexicon.lemmas[use.lemma]["senses"][sense][0])
                output.extend(["{", gloss, "}"])
                hints += 1
            previous = use.end
        output.append(model_source(source[previous:])[0])
        return " ".join(part for part in output if part), {"term_spans": len(uses), "glosses": hints}


def _as_iast(row):
    return sanscript.transliterate(row["model_source"], sanscript.DEVANAGARI, sanscript.IAST)


def _segment_batch(model, tokenizer, rows, spec, device):
    import torch

    sources = [_as_iast(row) for row in rows]
    inputs = tokenizer(["S " + source for source in sources], padding=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=False, num_beams=1, max_new_tokens=spec["max_new_tokens"],
        )
    for tokens, answer in zip(
        output, tokenizer.batch_decode(output, skip_special_tokens=True), strict=True,
    ):
        text = normalize(answer).replace("_", " ")
        has_eos = bool(tokens.eq(tokenizer.eos_token_id).any())
        yield model_source(text)[0] if has_eos and text and any(c.isalpha() for c in text) else None


def segment_rows(rows, corpus, spec, cache: Path, device):
    """Cache source-only segmentation by ID and model recipe before NLLB takes the GPU."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    cache = cache / fingerprint([2, corpus.prepared_identity(), spec])
    cache.mkdir(parents=True, exist_ok=True)
    by_id = {corpus.id(row): row for row in rows}
    answers = {}
    for path in sorted(cache.glob("*.jsonl")):
        for record in read_jsonl(path):
            if record["id"] in by_id:
                answers[record["id"]] = record["segmented"]
    pending = sorted(by_id.keys() - answers.keys())
    if not pending:
        return answers
    model = tokenizer = None
    for chunk in batched(pending, 256):
        results = dict.fromkeys(chunk)
        valid = [identifier for identifier in chunk if len(_as_iast(by_id[identifier]).encode()) < spec["max_input_bytes"]]
        if model is None and valid:
            tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
            model = AutoModelForSeq2SeqLM.from_pretrained(
                spec["repo"], revision=spec["revision"],
                dtype=torch.float32,
            ).to(device).eval()
        for batch in batched(valid, spec["batch_size"]):
            segments = _segment_batch(model, tokenizer, [by_id[identifier] for identifier in batch], spec, device)
            results.update(zip(batch, segments, strict=True))
        with NamedTemporaryFile(dir=cache, delete=False) as temporary:
            path = Path(temporary.name)
        write_jsonl(path, ({"id": identifier, "segmented": results[identifier]} for identifier in chunk))
        path.replace(cache / f"{fingerprint(chunk)}.jsonl")
        answers.update(results)
    return answers


def transform_rows(rows, corpus, tokenizer, config, *, terms=None, segmented=None):
    """Apply one input treatment and preserve ID and source diagnostics."""
    converted = []
    for row in rows:
        identifier = corpus.id(row)
        text, details = row["model_source"], {}
        if terms:
            text, details = terms.convert(row)
        elif segmented is not None:
            text = segmented[identifier]
            details["segmentation_fallback"] = int(text is None)
        converted.append({**dict(row), "id": identifier, "input": text, "features": details})
    changed = [record for record in converted if record["input"] and record["input"] != record["model_source"]]
    for batch in batched(changed, 128):
        lengths = tokenizer([record["input"] for record in batch], truncation=False, verbose=False).input_ids
        for record, ids in zip(batch, lengths, strict=True):
            if len(ids) > config["decode"]["max_source_tokens"]:
                record["input"] = record["model_source"]
                record["features"] = {"overlength_fallback": 1}
    for record in converted:
        source = record["input"] or record["model_source"]
        record["features"]["input_changed"] = int(source != record["model_source"])
        record["model_source"] = source
        del record["input"]
    return converted
