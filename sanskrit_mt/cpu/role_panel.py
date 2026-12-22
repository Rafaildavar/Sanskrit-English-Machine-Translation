"""Card 02, C5d. Score masked AI judgements separately from the human review files."""

from hashlib import sha256
import json

from ..config import PROJECT, read_jsonl

LABELS = PROJECT / "configs" / "cpu-role-ai.tsv"
CATEGORIES = ("preserved", "reversed", "missing", "unclear")


def prompt(event, prediction):
    a, b = event["a"], event["b"]
    prefix, suffix = a[0].upper() + a[1:] + " ", " " + b + "."
    right = event["right"]
    verb = right[len(prefix) : -len(suffix)]
    if not verb or a.casefold() == b.casefold() or prefix + verb + suffix != right:
        raise ValueError("Check role template")
    first, second = sorted([a, b], key=str.casefold)
    return (first, second, verb, prediction)


def digest(task):
    return sha256(json.dumps(task, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def masked(events, translations):
    tasks = {}
    for r in translations:
        task = prompt(events[r["id"]], r["prediction"])
        key = digest(task)
        if tasks.setdefault(key, task) != task:
            raise ValueError("Inconsistent masked prompt")
    return dict(sorted(tasks.items()))


def read_c5(base):
    events = {e["id"]: e for e in read_jsonl(base / "events.jsonl")}
    rows = list(read_jsonl(base / "translations.jsonl"))
    return events, rows


def direction(task, event, code):
    if code in ("M", "U"):
        return "missing" if code == "M" else "unclear"
    if code not in ("A", "B") or {event["a"], event["b"]} != set(task[:2]):
        raise ValueError("Bad participant or judgement")
    return "preserved" if event["a"] == task[0 if code == "A" else 1] else "reversed"
