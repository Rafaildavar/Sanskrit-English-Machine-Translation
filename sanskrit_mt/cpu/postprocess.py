"""Choose among aligned translations with no reference text or retrieval."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from ..config import read_jsonl


def collapse(text, max_period=12, copies=3):
    """Replace adjacent, exactly repeated word sequences with one copy, left to right."""
    tokens = text.split()
    out, i = [], 0
    while i < len(tokens):
        for size in range(1, min(max_period, (len(tokens) - i) // copies) + 1):
            block = tokens[i : i + size]
            if tokens[i + size : i + size * copies] != block * (copies - 1):
                continue
            out.extend(block)
            i += size * copies
            while tokens[i : i + size] == block:
                i += size
            break
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out) if len(out) != len(tokens) else text


def repetition(text):
    """Fraction of repeated word trigrams. An empty candidate loses to any nonempty one."""
    tokens = text.casefold().split()
    if not tokens:
        return 1.0
    if len(tokens) < 3:
        return 0.0
    return 1 - len(set(zip(tokens, tokens[1:], tokens[2:]))) / (len(tokens) - 2)


def agreements(texts):
    """Mean pairwise character trigram Dice after collapsing exact loops."""
    grams = []
    for text in texts:
        text = "".join(text.casefold().split())
        grams.append(Counter(text[i : i + 3] for i in range(len(text) - 2)))
    totals = [sum(x.values()) for x in grams]
    scores = [[] for _ in texts]
    for i, a in enumerate(grams):
        for j in range(i):
            value = 2 * sum((a & grams[j]).values()) / max(1, totals[i] + totals[j])
            scores[i].append(value)
            scores[j].append(value)
    return [mean(x) if x else 1.0 for x in scores]


def choose(texts, rule="repeat"):
    """Return a cleaned hypothesis and zero-based selection index. Ties keep input order."""
    if not texts or not all(isinstance(text, str) for text in texts):
        raise ValueError("Expected at least one candidate string")
    cleaned = list(map(collapse, texts))
    risk = list(map(repetition, texts))
    if rule == "repeat":
        index = min(range(len(texts)), key=risk.__getitem__)
    elif rule in ("consensus", "weighted"):
        support = agreements(cleaned)
        index = max(
            range(len(texts)),
            key=lambda i: (bool(cleaned[i].strip()), support[i] * (1 - risk[i] if rule == "weighted" else 1)),
        )
    else:
        raise ValueError(rule)
    return cleaned[index], index


def select(files, rule):
    seen = set()
    for rows in zip(*[read_jsonl(p) for p in files], strict=True):
        identifier = rows[0]["id"]
        if identifier in seen or any(x["id"] != identifier for x in rows):
            raise ValueError(f"Unpaired or duplicate ID {identifier}")
        seen.add(identifier)
        prediction, index = choose([x["prediction"] for x in rows], rule)
        yield {"id": identifier, "prediction": prediction, "selected": index}
    if not seen:
        raise ValueError("No translations to select")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--rule", choices=["repeat", "consensus", "weighted"], default="repeat")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # Validate all rows before publishing the new file. Never overwrite an input.
    rows = list(select(args.files, args.rule))
    with args.output.open("x", encoding="utf-8") as stream:
        for record in rows:
            print(json.dumps(record, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
