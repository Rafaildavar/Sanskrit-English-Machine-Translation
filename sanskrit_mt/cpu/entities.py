"""C6b. English NER, projected word links and sensitivity to spellings."""

from collections import Counter, defaultdict
from itertools import batched, combinations
import re
import unicodedata

import numpy as np

from ..config import fingerprint, read_json, read_jsonl, write_json
from .common import SEED, ascii_text, groups, interval, paired_mean
from .review import MAIN, OTHERS, load, positions


def bio_mentions(text, ids, offsets, labels):
    """Use the first piece per input word and retain its full character span."""
    words = []
    for i, (start, end), label in zip(ids, offsets, labels, strict=True):
        if i is None or end <= start:
            continue
        if not words or words[-1][0] != i:
            words.append([i, start, end, label])
        else:
            words[-1][2] = end
    mentions, previous = [], None
    for _, start, end, label in words:
        if label == "O":
            previous = None
            continue
        prefix, kind = label.split("-", 1)
        if prefix == "I" and previous == kind:
            mentions[-1]["end"] = end
        else:
            mentions.append({"start": start, "end": end, "type": kind})
        previous = kind
    return [dict(m, text=text[m["start"] : m["end"]]) for m in mentions]


def ner(study, texts):
    path = study.hf_dir("ner")
    cache = study.base / (
        "ner-" + fingerprint([1, texts, study.inputs["ner/model.safetensors"]])[:16] + ".json"
    )
    if cache.exists():
        return read_json(cache)
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    from .inference import configure

    configure()
    model = AutoModelForTokenClassification.from_pretrained(path, local_files_only=True).to("cpu").eval()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    records = [None] * len(texts)
    with torch.inference_mode():
        for k, idx in enumerate(batched(sorted(range(len(texts)), key=lambda i: len(texts[i])), 16)):
            source = [texts[i] for i in idx]
            features = tok(
                source,
                padding=True,
                truncation=True,
                max_length=512,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = features.pop("offset_mapping").tolist()
            outputs = model(**features).logits.argmax(-1).tolist()
            for j, i in enumerate(idx):
                tags = [model.config.id2label[label] for label in outputs[j]]
                mentions = bio_mentions(texts[i], features.word_ids(batch_index=j), offsets[j], tags)
                records[i] = {
                    "mentions": mentions,
                    "truncated": len(tok(texts[i], verbose=False).input_ids) > 512,
                }
            if k % 100 == 0:
                print(f"NER {k * 16}/{len(texts)}", flush=True)
    write_json(cache, records)
    return records


def prf(expected, predicted):
    tp = len(expected & predicted)
    return {
        "true": len(expected),
        "predicted": len(predicted),
        "tp": tp,
        "precision": tp / len(predicted) if predicted else None,
        "recall": tp / len(expected) if expected else None,
        "f1": 2 * tp / (len(expected) + len(predicted)) if expected or predicted else None,
    }


def compare_projections(expected, predicted, items, tasks, metadata):
    """Keep all mentions of a source file together when resampling micro-F1."""
    identifiers = sorted({t["id"] for t in tasks})
    result = {}
    for level in ("genre", "period", "file"):
        grouped = groups([items[i]["file"] if level == "file" else metadata[i][level] for i in identifiers])
        by_label = {}
        for label, idx in grouped.items():
            subset = {identifiers[i] for i in idx}
            target = {p for p in expected if p[0] in subset}
            by_label[label] = {
                name: prf(target, {p for p in spans if p[0] in subset}) for name, spans in predicted.items()
            }
        if level != "file":
            result[level] = by_label
            continue
        n = len(grouped)
        result["works"] = n
        draw = np.random.default_rng(SEED).integers(n, size=(2000, n))
        scores = {}
        for name in predicted:
            data = np.asarray([[v[name][k] for k in ("tp", "true", "predicted")] for v in by_label.values()])
            tp, truth, assigned = data[draw].sum(1).T
            scores[name] = np.divide(
                2 * tp, truth + assigned, out=np.full(len(tp), np.nan), where=truth + assigned > 0
            )
        result["f1_difference_ci95"] = {}
        for a, b in [(MAIN, "eflomal"), (MAIN, "fast_align"), ("qwen35-9b-mitra-3ep", MAIN)]:
            dif = scores[a] - scores[b]
            result["f1_difference_ci95"][a + "_minus_" + b] = {
                "ci95": interval(dif[np.isfinite(dif)]),
                "valid_draws": int(np.isfinite(dif).sum()),
            }
    return result


def project(study, items, gold, students, entities):
    methods = ["fast_align", "mgiza", "eflomal", MAIN, *OTHERS]
    baseline = {
        row["id"]: row for row in read_jsonl(study.data("lex-baseline_links.jsonl")) if row["id"] in items
    }
    predicted = {k: set() for k in methods}
    expected = set()
    tasks = []
    for (key, item), record in zip(items.items(), entities, strict=True):
        if baseline[key]["english"] != item["english"]:
            raise ValueError(f"Unpaired links {key}")
        for j, mention in enumerate(record["mentions"]):
            words = positions(item["english"], mention["start"], mention["end"])
            if not words:
                continue
            units = []
            for token in item["tokens"]:
                i = token["i"]
                if sum(bool(links[i] & words) for links in gold[key].values()) >= 2:
                    expected.add((key, j, i))
                    units.append(i)
                for name in (MAIN, *OTHERS):
                    links = students[name][key][0] or {}
                    if links.get(i, set()) & words:
                        predicted[name].add((key, j, i))
                for name in ("fast_align", "mgiza", "eflomal"):
                    if any(s == i - 1 and t in words for s, t in baseline[key][name]):
                        predicted[name].add((key, j, i))
            tasks.append(
                {
                    "id": key,
                    "mention": mention,
                    "units": units,
                    "predicted": {
                        m: [u for k, n, u in sorted(ps) if (k, n) == (key, j)] for m, ps in predicted.items()
                    },
                }
            )
    study.rows("silver", tasks)
    metadata = {k: v for k, v in read_json(study.data("lex-genre.json")).items() if k in items}
    return {
        "n_mentions": len(tasks),
        "aligned": sum(bool(t["units"]) for t in tasks),
        "sentences": len({t["id"] for t in tasks}),
        "systems": {m: prf(expected, spans) for m, spans in predicted.items()},
        **compare_projections(expected, predicted, items, tasks, metadata),
    }


def key_text(text, folded):
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join(re.findall(r"[^\W\d_]+", ascii_text(text) if folded else text))


def network(study, records):
    results = {}
    outputs = [study.predictions(system) for system in ("e1", "e2")]
    for folded in (False, True):
        counts, edges = Counter(), Counter()
        short_edges, clean_counts = Counter(), Counter()
        long_lists = 0
        strata = defaultdict(lambda: {"names": Counter(), "edges": Counter()})
        hits = [[], []]
        books = []
        details = defaultdict(Counter)
        for i, (r, record) in enumerate(zip(study.validation, records, strict=True)):
            names = {
                key_text(entity["text"], folded) for entity in record["mentions"] if entity["type"] == "PER"
            }
            names.discard("")
            counts.update(names)
            edges.update(combinations(sorted(names), 2))
            if len(names) <= 10:
                short_edges.update(combinations(sorted(names), 2))
            else:
                long_lists += 1
            clean_counts.update(n for n in names if len(n) > 1)
            for key in ("period", "genre"):
                group = strata[(key, r[key])]
                group["names"].update(names)
                group["edges"].update(combinations(sorted(names), 2))
            details[r["work"]]["unique_mentions"] += len(names)
            for name in sorted(names):
                books.append(r["work"])
                for j, system in enumerate(outputs):
                    ok = int(" " + name + " " in " " + key_text(system[i], folded) + " ")
                    hits[j].append(ok)
                    details[r["work"]][f"e{j + 1}"] += ok

        def frac(values):
            return sum(values) / len(values) if values else None

        name = "folded" if folded else "exact"
        study.rows(
            "edges-" + name, ({"left": a, "right": b, "count": n} for (a, b), n in edges.most_common())
        )
        results[name] = {
            "nodes": len(counts),
            "edges": len(edges),
            "recurring": sum(n >= 2 for n in edges.values()),
            "long_lists": long_lists,
            "edges_without_long_lists": len(short_edges),
            "recurring_without_long_lists": sum(n >= 2 for n in short_edges.values()),
            "single_character_occurrences": len(books) - sum(clean_counts.values()),
            "strata": {
                key: {
                    label: {
                        "nodes": len(g["names"]),
                        "edges": len(g["edges"]),
                        "occurrences": sum(g["names"].values()),
                    }
                    for (field, label), g in strata.items()
                    if field == key
                }
                for key in ("genre", "period")
            },
            "denominator": len(books),
            "e1_hits": sum(hits[0]),
            "e2_hits": sum(hits[1]),
            "e1_rate": frac(hits[0]),
            "e2_rate": frac(hits[1]),
            "books": dict(details),
            "e2_minus_e1": paired_mean([b - a for a, b in zip(*hits, strict=True)], books),
        }
    return results


def run(study):
    study.params.update(
        {
            "ner": "dslim/distilbert-NER",
            "dtype": "float32",
            "limit": 512,
            "batch": 16,
            "bio": "first piece, merge I of matching type",
            "threshold": 2,
            "draws": 2000,
            "network_max_names_sensitivity": 10,
            "threads": 4,
        }
    )
    items, gold, students = load(study)
    texts = [r["english"] for r in items.values()] + [r["en"] for r in study.validation]
    outputs = ner(study, texts)
    train, validation = outputs[: len(items)], outputs[len(items) :]
    projection = project(study, items, gold, students, train)
    names = network(study, validation)
    study.rows(
        "validation-entities",
        ({"id": r["id"], **prediction} for r, prediction in zip(study.validation, validation, strict=True)),
    )
    counts = Counter(m["type"] for record in validation for m in record["mentions"])
    study.log(
        {
            "mentions": projection["n_mentions"],
            "person_mentions": counts["PER"],
            "e1_hit_rate": names["exact"]["e1_rate"],
            "e2_hit_rate": names["exact"]["e2_rate"],
        },
        f"В 80 train-предложениях найдено {projection['n_mentions']} упоминаний. "
        f"На validation модель выделила {counts['PER']} упоминаний людей. "
        "Качество проекции условно на выделенных английских фрагментах.",
    )
    return {
        "train_projection": projection,
        "validation_types": dict(counts),
        "truncated": sum(r["truncated"] for r in outputs),
        "people": names,
    }
