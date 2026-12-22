"""Card 02, C5n. Vote on anonymous templates even when the two name pairs disagree."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

from ..config import DEFAULT_WORK_DIR, file_sha256, read_jsonl, write_jsonl
from ..corpus import model_source
from .common import Study
from .isolated_roles import no_article
from .render_names import inputs, render, surface_forms
from .restore_names import anonymize, fill, lookup
from .role_panel import masked
from .roles import SYSTEMS
from .short_generation import masked_rows

POLICIES = ("plurality", "any_two", "other_works", "supported", "supplied")


def vote(candidates):
    matching = defaultdict(list)
    for _, names, text, capped in candidates:
        result = None if capped else anonymize(text, names)
        if result is not None:
            signature, variant = result
            matching[signature].append(variant)
    if not matching:
        return None, 0
    key = min(matching, key=lambda k: (-len(matching[k]), len(k)))
    return matching[key][0], len(matching[key])


def evidence(term, word, isolated):
    if not term:
        return False
    return no_article(term) in {no_article(render(word)), no_article(isolated)}


def eligible(terms, votes, policy, attested):
    if len(terms) != 2 or not all(terms) or len(set(terms)) != 2:
        return False
    if policy == "supported" and not attested:
        return False
    return votes >= (2 if policy == "any_two" else 1)


def prepare(study):
    def prior(code, stem):
        path = study.base / code / (stem + ".jsonl")
        study.inputs[code + "-" + stem] = file_sha256(path)
        return read_jsonl(path)

    dictionary = {(r["policy"], r["source"]): r["term"] for r in prior("c5m", "words")}
    words = {(r["system"], r["source"]): r["usable"] for r in prior("c5l", "terms")}
    events, variants, choices = inputs(study)
    raw = []
    for system in SYSTEMS:
        for i, event in events.items():
            first = variants[system, i][event["observed"]][0]
            template, frequency = vote(choices.get((system, i), []))
            forms = surface_forms(event["forms"][event["observed"]], event["verb"])
            single = [words[system, model_source(re.sub("[mḥ]$", "", w))[0]] for w in forms]
            for k in POLICIES:
                if k == "supplied":
                    terms = lookup(event, events, exclude=False)
                else:
                    source = "other_works" if k == "other_works" else "dice"
                    terms = [dictionary[source, w.casefold()] for w in forms]
                agreed = all(evidence(*args) for args in zip(terms, forms, single, strict=True))
                active = eligible(terms, frequency, k, agreed)
                raw.append(
                    dict(
                        id=i,
                        system=system,
                        policy=k,
                        terms=terms,
                        dictionary=eligible(terms, 4, k, agreed),
                        active=active,
                        consensus=frequency >= (2 if k == "any_two" else 1),
                        occurrences=frequency,
                        baseline=first,
                        prediction=fill(template, terms) if active else first,
                    )
                )
    return events, raw, masked(events, raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    study = Study(parser.parse_args().work_dir, "c5n")
    _, _, panel = prepare(study)
    path = study.base / "c5n-masked.jsonl"
    write_jsonl(path, masked_rows(panel))
    print(len(panel), "masked tasks in", path)


if __name__ == "__main__":
    main()
