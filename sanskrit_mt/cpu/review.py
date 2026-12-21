"""C6. Agreement-based triage on published train-only Sanskrit–English alignments."""

from collections import Counter, defaultdict
from functools import partial
import re

import numpy as np

from ..config import read_jsonl
from .common import SEED, groups, interval, mitra_items

MAIN = "qwen35-9b-mitra"
OTHERS = (
    "gemma2-9b-mitra",
    "qwen35-2b-mitra-3ep",
    "qwen35-2b-mitra",
    "qwen35-9b-mitra-3ep",
    "qwen35-9b-vanilla",
)
TAG = re.compile(r"<(/?)(\d+(?:,\d+)*)>")


def positions(text, start, end):
    """Project half-open character offsets onto non-punctuation word positions."""
    return frozenset(
        i
        for i, m in enumerate(re.finditer(r"\w+|[^\w\s]", text))
        if m.start() < end and start < m.end() and re.match(r"\w", m[0])
    )


def annotated_positions(item, text, start, end):
    return frozenset(
        i
        for i, t in enumerate(item["en_tokens"])
        if t["s"] < end and start < t["e"] and re.search(r"\w", t["t"])
    )


def aligned(item, bounds, locate=positions):
    if bounds is None:
        return frozenset()
    words = item["en_tokens"]
    return locate(item["english"], words[bounds[0]]["s"], words[bounds[1]]["e"])


def parse_tags(output, text, locate=positions):
    """Reconstruct positions without searching for matching fragments in edited texts."""
    if TAG.sub("", output) != text:
        return None
    opened, spans = {}, defaultdict(set)
    offset = 0
    for m in TAG.finditer(output):
        label = m[2]
        here = m.start() - offset
        offset += len(m[0])
        if m[1]:
            if label not in opened:
                return None
            linked = locate(text, opened.pop(label), here)
            for i in label.split(","):
                spans[int(i)].update(linked)
        else:
            if label in opened:
                return None
            opened[label] = here
    if opened:
        return None
    return {i: frozenset(indices) for i, indices in spans.items()}


def load(study, *, annotation_tokens=False):
    items = {x["id"]: x for x in mitra_items(study) if x["eligible"]}

    def locate(key):
        return partial(annotated_positions, items[key]) if annotation_tokens else positions

    gold = defaultdict(dict)
    for row in read_jsonl(study.data("lex-sa-en_gold_alignments.jsonl")):
        if row["id"] not in items:
            continue
        item = items[row["id"]]
        if row["english"] != item["english"] or row["sanskrit"] != item["sanskrit"]:
            raise ValueError(f"Gold mismatch {item['id']}")
        links = {}
        for u in row["units"]:
            if u["kind"] == "token":
                g = u["gold"]
                bounds = None if g["status"] == "none" else (g["start_word"], g["end_word"])
                links[u["indices"][0]] = aligned(item, bounds, locate(item["id"]))
        gold[row["id"]][row["annotator"]] = links
    students = {}
    for who in (MAIN, *OTHERS):
        students[who] = {}
        for row in read_jsonl(study.data(f"lex-{who}.ndjson")):
            key = row["id"]
            if key not in items:
                continue
            if row["target"] != items[key]["english"]:
                raise ValueError(f"Student target mismatch {key}")
            students[who][key] = (parse_tags(row["output"], row["target"], locate(key)), row["conf"])
        if set(students[who]) != set(items):
            raise ValueError(f"Missing student items {who}")
    return items, gold, students


def decisions(items, gold, students, *, annotation_tokens=False):
    for key, item in items.items():
        if set(gold[key]) != {"A", "B", "C"}:
            raise ValueError("Expected three expert decisions for every word")
        proposals, conf = students[MAIN][key]
        for u in item["units"]:
            if u["kind"] != "token":
                continue
            i = u["indices"][0]
            primary = proposals.get(i, frozenset())
            # A tag can cover one part of a hyphenated word the annotation UI
            # treated as one token. Keep raw positions and quantify this separately.
            locator = partial(annotated_positions, item) if annotation_tokens else positions
            widened = primary != aligned(item, u["pred"], locator)
            choices = [
                spans.get(i, frozenset()) for who in OTHERS if (spans := students[who][key][0]) is not None
            ]
            answers = [g[i] for g in gold[key].values()]
            votes = sum(x == primary for x in choices)
            most, count = Counter(answers).most_common(1)[0]
            yield {
                "id": key,
                "work": item["file"],
                "word": i,
                "conf": conf,
                "proposed": bool(primary),
                "widened": widened,
                "votes": votes,
                "available": len(choices),
                "fraction": votes / len(choices) if choices else 0,
                "error": sum(x == primary for x in answers) < 2,
                "no_majority": count == 1,
                "expert_none": count >= 2 and not most,
                "partial_error": sum(bool(x & primary) for x in answers) < 2,
            }


def expected(scores, errors, budget):
    """Expected hits with uniform random tie breaking, integrated exactly."""
    if not 0 <= budget <= len(scores):
        raise ValueError("Invalid budget")
    if budget == 0:
        return 0.0
    scores, errors = np.asarray(scores), np.asarray(errors, float)
    cutoff = np.partition(scores, budget - 1)[budget - 1]
    lower = scores < cutoff
    return float(errors[lower].sum() + (budget - lower.sum()) * errors[scores == cutoff].mean())


def compare(records, budget, outcome="error"):
    errors = [x[outcome] for x in records]
    hits = {"random": budget * sum(errors) / len(errors)}
    for key in ("votes", "fraction", "conf"):
        hits[key] = expected([x[key] for x in records], errors, budget)
    return {
        "budget": budget,
        "total": len(records),
        "errors": sum(errors),
        "hits": hits,
        "recall": {k: v / sum(errors) if sum(errors) else None for k, v in hits.items()},
    }


def uncertainty(records, field):
    """Keep the original sampling fraction and rerank the resampled works."""
    clusters = list(groups([x["work"] for x in records]).values())
    rng = np.random.default_rng(SEED)

    def values(k):
        return np.array([x[k] for x in records])

    votes, conf, errors = values("votes"), values("conf"), values(field)
    rate = (votes < 3).mean()
    deltas = []
    for _ in range(2000):
        idx = np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
        n = round(rate * len(idx))
        if errors[idx].sum():
            measure = partial(expected, errors=errors[idx], budget=n)
            deltas.append((measure(votes[idx]) - measure(conf[idx])) / errors[idx].sum())
    return interval(deltas)


def run(study):
    study.params.update(
        {
            "tokenization": "en_tokens, skip punctuation",
            "main": MAIN,
            "others": OTHERS,
            "threshold": 3,
            "gold_minimum": 2,
            "ties": "exact expectation",
            "draws": 2000,
            "unit": "work",
        }
    )
    items, gold, students = load(study, annotation_tokens=True)
    all_rows = list(decisions(items, gold, students, annotation_tokens=True))
    alternate = [r for r in decisions(*load(study)) if r["proposed"]]
    rows = [x for x in all_rows if x["proposed"]]
    study.rows("words", all_rows)
    queue = [r for r in rows if r["votes"] < 3]
    study.rows(
        "queue",
        ({"id": r["id"], "word": r["word"], "votes": r["votes"], "available": r["available"]} for r in queue),
    )
    budget = len(queue)
    main = compare(rows, budget)
    works = sorted({x["work"] for x in rows})
    changed = [
        {"id": a["id"], "word": a["word"]}
        for a, b in zip(rows, alternate, strict=True)
        if a["error"] != b["error"]
    ]
    result = {
        "main": main,
        "split_hyphens": compare(alternate, sum(r["votes"] < 3 for r in alternate)),
        "different_labels": changed,
        "sentences": len(items),
        "works": len(works),
        "tokens": len(all_rows),
        "widened": sum(r["widened"] for r in rows),
        "widened_errors": sum(r["widened"] and r["error"] for r in rows),
        "no_majority": sum(r["no_majority"] for r in rows),
        "unproposed_majority_alignment": sum(
            not r["proposed"] and not r["no_majority"] and not r["expert_none"] for r in all_rows
        ),
        "main_ci95_vote_minus_conf_recall": uncertainty(rows, "error"),
        "overlap": compare(rows, budget, "partial_error"),
        "overlap_ci95_vote_minus_conf_recall": uncertainty(rows, "partial_error"),
        "no_vote_sentences": {
            name: sum(spans is None for spans, _ in data.values()) for name, data in students.items()
        },
        "unavailable": sum(x["available"] < 5 for x in rows),
        "unanimous_errors": sum(x["votes"] == 5 and x["error"] for x in rows),
        "unanimous": sum(x["votes"] == 5 for x in rows),
        "curve": [
            compare(rows, round(len(rows) * p / 100)) for p in (1, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100)
        ],
        "leave_one_out": {},
        "by_vote": {},
    }
    for v in range(6):
        subset = [r for r in rows if r["votes"] == v]
        result["by_vote"][str(v)] = {"n": len(subset), "errors": sum(r["error"] for r in subset)}
    for work in works:
        subset = [r for r in rows if r["work"] != work]
        result["leave_one_out"][work] = compare(subset, sum(r["votes"] < 3 for r in subset))
    for label, subset in [
        ("all_available", [r for r in rows if r["available"] == 5]),
        ("majority_only", [r for r in rows if not r["no_majority"]]),
    ]:
        result[label] = compare(subset, sum(r["votes"] < 3 for r in subset))
    study.log(
        {"n": len(rows), "budget": budget, "errors": main["errors"], **main["hits"]},
        f"Из {len(rows)} соответствий в очередь попали {budget}. Из {main['errors']} расхождений "
        f"голосование нашло {main['hits']['votes']:.0f}, уверенность при том же бюджете в среднем "
        f"{main['hits']['conf']:.2f}, случайный отбор — {main['hits']['random']:.2f}.",
    )
    return result
