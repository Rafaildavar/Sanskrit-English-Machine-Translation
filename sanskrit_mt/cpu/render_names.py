"""Card 02, C5k. Restore source forms without looking up English participants."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import unicodedata

from ..config import DEFAULT_WORK_DIR, file_sha256, read_jsonl, write_jsonl
from .common import Study, ascii_text
from .frame_order import ORDERS
from .restore_names import fill, select
from .role_panel import masked
from .roles import SYSTEMS
from .short_generation import masked_rows

POLICIES = ("attested", "together", "all")
LATIN = str.maketrans({"ṛ": "ri", "ś": "sh", "ṣ": "sh"})


def render(form):
    form = unicodedata.normalize("NFC", form).casefold()
    plain = ascii_text(re.sub("[ḥm]$", "", form).translate(LATIN))
    if not re.fullmatch("[a-z]+", plain):
        raise ValueError("Expected one isolated IAST form")
    return plain.capitalize()


def surface_forms(source, verb):
    """Use the verb span to obtain two forms in mention order, without their role tags."""
    left, hit, right = (" " + source + " ").partition(" " + verb + " ")
    words = (left + " " + right).split()
    if not hit or len(words) != 2:
        raise ValueError("Expected the verb and two source forms")
    return words


def participants(source, verb):
    return [render(w) for w in surface_forms(source, verb)]


def gates(terms, predictions):
    want = {t.casefold() for t in terms}
    if len(want) != 2:
        return dict.fromkeys(POLICIES, False)
    evidence = [
        set(re.findall("[a-z]+", ascii_text(s).casefold())) for s, capped in predictions if not capped
    ]
    return dict(
        attested=want.issubset(set().union(*evidence)), together=any(want <= s for s in evidence), all=True
    )


def choose(source, verb, outputs, baseline, candidates):
    terms = participants(source, verb)
    template = select(candidates, cross_pair=True)
    for k, ok in gates(terms, outputs).items():
        active = ok and template is not None
        yield dict(
            policy=k,
            terms=terms,
            active=active,
            dictionary=ok,
            consensus=template is not None,
            prediction=fill(template, terms) if active else baseline,
            baseline=baseline,
        )


def inputs(study):
    def prior(code, stem):
        f = study.base / code / (stem + ".jsonl")
        study.inputs[code + "-" + stem] = file_sha256(f)
        return read_jsonl(f)

    events = {r["id"]: r for r in prior("c5c", "b0-order")}
    variants = defaultdict(dict)
    for r in prior("c5e", "translations"):
        group = variants[r["system"], r["id"]]
        if r["order"] in group:
            raise ValueError("Repeated input variant")
        group[r["order"]] = (r["prediction"], r["capped"])
    candidates = defaultdict(list)
    for r in prior("c5i", "translations"):
        if r["mode"] == "canonical":
            candidates[r["system"], r["id"]].append((r["pair"], r["names"], r["prediction"], r["capped"]))
    if len(events) != 46 or len(candidates) != 135 or any(len(v) != 4 for v in candidates.values()):
        raise ValueError("Changed C5i assignments")
    return events, variants, candidates


def prepare(study):
    events, variants, candidates = inputs(study)
    raw = []
    for system in SYSTEMS:
        for i, event in events.items():
            supplied = variants[system, i]
            if supplied.keys() != set(ORDERS):
                raise ValueError("Expected six short outputs per event")
            order = event["observed"]
            for rec in choose(
                event["forms"][order],
                event["verb"],
                supplied.values(),
                supplied[order][0],
                candidates.get((system, i), []),
            ):
                raw.append(dict(id=i, system=system, **rec))
    return events, raw, masked(events, raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    study = Study(parser.parse_args().work_dir, "c5k")
    _, _, panel = prepare(study)
    path = study.base / "c5k-masked.jsonl"
    write_jsonl(path, masked_rows(panel))
    print(len(panel), "tasks in", path)


if __name__ == "__main__":
    main()
