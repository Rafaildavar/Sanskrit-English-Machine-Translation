"""Post-hoc reading of C5q's fixed 72 assignments, separate from the primary grammar."""

from collections import Counter

from ..config import DEFAULT_WORK_DIR, PROJECT, file_sha256, read_json, read_jsonl, write_jsonl
from .card_review import mixed_focus
from .mixed_cases import panel
from .role_panel import digest, direction, prompt, ratings
from .roles import SYSTEMS
from .short_generation import masked_rows

LABELS = PROJECT / "configs" / "cpu-role-mixed-audit-ai.tsv"


def pairs(raw):
    """Match the exact focus subset by event and system. Only masked prompts leave this function."""
    events = {x["id"]: x for x in panel()}
    tasks = {}
    uses = {}
    for sa, output, key, _, model in mixed_focus(raw):
        event = events[key]
        if sa != event["sa"] or model not in SYSTEMS or (model, key) in uses:
            raise ValueError("Changed or duplicated source")
        task = prompt(event, output)
        identifier = digest(task)
        if tasks.setdefault(identifier, task) != task:
            raise ValueError("Conflict in the masked panel")
        uses[model, key] = identifier
    if len(uses) != 72 or len({key for s, key in uses}) != 24:
        raise ValueError("Incomplete focus subset")
    return dict(sorted(tasks.items())), uses


def inputs():
    mf = read_json(PROJECT / "history" / "cpu" / "manifest.json")["c5q"]
    path = PROJECT / "history" / "mlflow" / "artifacts" / mf["run_id"] / "artifacts" / "study"
    if file_sha256(path / "summary.json") != mf["summary_sha256"]:
        raise ValueError("Changed C5q measurements")
    for s in SYSTEMS:
        for x in read_jsonl(path / (s + "-free.jsonl")):
            yield x["sa"], x["prediction"], x["id"], "mixed", s


def reviewed(raw=None, labels=LABELS):
    tasks, uses = pairs(inputs() if raw is None else raw)
    answers = ratings(tasks, labels)
    events = {x["id"]: x for x in panel()}
    mapped = {}
    for (model, key), identifier in uses.items():
        code, borderline = answers[identifier]
        label = direction(tasks[identifier], events[key], code)
        mapped[model, key] = dict(
            audit_sha256=identifier,
            audit_label=label,
            audit_strict="unclear" if borderline else label,
        )
    return mapped


def main():
    tasks, _ = pairs(inputs())
    dest = DEFAULT_WORK_DIR / "cpu" / "c5q-masked.jsonl"
    write_jsonl(dest, masked_rows(tasks))
    print(len(tasks), "masked tasks in", dest)
    if LABELS.exists():
        records = reviewed()
        print(len(records), "assignments", dict(Counter(r["audit_strict"] for r in records.values())))


if __name__ == "__main__":
    main()
