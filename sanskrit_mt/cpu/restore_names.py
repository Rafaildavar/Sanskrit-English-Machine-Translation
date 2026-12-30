"""Card 02, C5j. Select anonymous translations before seeing actions, labels or keys."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from ..config import DEFAULT_WORK_DIR, file_sha256, read_jsonl, write_jsonl
from .common import Study, ascii_text
from .role_panel import masked
from .roles import SYSTEMS
from .short_generation import masked_rows

ALIASES = {
    "Rama": r"r(?:a|aa)m(?:a|ah)?",
    "Krishna": r"krishna(?:m)?",
    "Bhima": r"bhim(?:ma|a|am)?",
    "Arjuna": r"arjun(?:a|am)?",
}
RULES = ("cross_pair", "any_two", "other_events")


def anonymize(text, names):
    plain = ascii_text(text)
    matches = []
    for i, name in enumerate(names):
        found = list(re.finditer(r"\b" + ALIASES[name] + r"\b", plain, re.I))
        if len(found) != 1:
            return None
        m = found[0]
        matches.append((m.start(), m.end(), "{" + str(i) + "}"))
    (a, b, first), (c, d, second) = sorted(matches)
    if not re.search("[a-z]", plain[b:c], re.I):
        return None
    masked_text = plain[:a] + first + plain[b:c] + second + plain[d:]
    signature = tuple(re.findall(r"\{[01]\}|[a-z]+", masked_text.casefold()))
    return signature, masked_text


def select(candidates, *, cross_pair):
    """The candidate carries only a pair ID and the mapping to source positions."""
    assigned = defaultdict(list)
    for pair, names, text, capped in candidates:
        if capped:
            continue
        result = anonymize(text, names)
        if result:
            signature, variant = result
            assigned[signature].append((pair, variant))
    choices = [
        v for v in assigned.values() if len(v) >= 2 and (not cross_pair or len({a for a, _ in v}) == 2)
    ]
    if not choices:
        return None
    return max(choices, key=len)[0][1]


def dictionary(event):
    a, b, _ = event["sov"].split(" ", 2)
    return {a: event["a"], b: event["b"]}


def lookup(event, events, *, exclude):
    forms = dictionary(event)
    if exclude:
        terms = defaultdict(set)
        for e in events.values():
            if e["id"] != event["id"]:
                for s, t in dictionary(e).items():
                    terms[s].add(t)
        if any(len(terms[s]) != 1 for s in forms):
            return None
        forms = {s: next(iter(terms[s])) for s in forms}
    seq = list(forms.values())
    if event["first"] == "O":
        seq.reverse()
    return seq


def fill(text, terms):
    line = re.sub(r"\{([01])\}", lambda m: terms[int(m[1])], text)
    return line[:1].upper() + line[1:]


def prepare(study):
    def source(code, name):
        path = study.base / code / (name + ".jsonl")
        study.inputs[code + "-" + path.name] = file_sha256(path)
        return read_jsonl(path)

    events = {r["id"]: r for r in source("c5c", "b0-order")}
    baseline = {
        (r["system"], r["id"]): r["prediction"]
        for r in source("c5e", "translations")
        if events[r["id"]]["observed"] == r["order"]
    }
    groups = defaultdict(list)
    for r in source("c5i", "translations"):
        if r["mode"] == "canonical":
            groups[r["system"], r["id"]].append((r["pair"], r["names"], r["prediction"], r["capped"]))
    if (
        len(events) != 46
        or len(baseline) != 138
        or len(groups) != 135
        or any(len(v) != 4 for v in groups.values())
    ):
        raise ValueError("Check prior generation files")
    results = []
    for system in SYSTEMS:
        for i, event in events.items():
            first = baseline[system, i]
            strict = select(groups[system, i], cross_pair=True)
            loose = select(groups[system, i], cross_pair=False)
            for k in RULES:
                names = lookup(event, events, exclude=k == "other_events")
                choice = loose if k == "any_two" else strict
                active = names is not None and choice is not None
                text = fill(choice, names) if active else first
                results.append(
                    dict(
                        id=i,
                        system=system,
                        policy=k,
                        prediction=text,
                        baseline=first,
                        active=active,
                        dictionary=names is not None,
                        consensus=choice is not None,
                    )
                )
    counts = Counter(r["policy"] for r in results)
    if any(counts[k] != 138 for k in RULES):
        raise ValueError("Missing assignment")
    return events, results, masked(events, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    args = parser.parse_args()
    study = Study(args.work_dir, "c5j")
    _, _, panel = prepare(study)
    path = study.base / "c5j-masked.jsonl"
    write_jsonl(path, masked_rows(panel))
    print(len(panel), "masked tasks in", path)


if __name__ == "__main__":
    main()
