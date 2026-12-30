"""Card 02, C5l. Obtain participant translations in isolation before reviewing sentences."""

import argparse
import gc
from pathlib import Path
import re

from ..config import DEFAULT_WORK_DIR, write_jsonl
from ..corpus import model_source
from .common import Study, ascii_text
from .inference import generate, prepare_nllb
from .render_names import inputs, surface_forms
from .restore_names import fill, select
from .role_panel import masked
from .roles import SYSTEMS
from .short_generation import masked_rows

POLICIES = ("original", "stripped", "either", "stable")
BLOCKED = set(
    "i he she it we you they me him her us them my his its our your their mine hers ours yours theirs am is are was were be been being have has had having do does did can could shall should will would may might must".split()
)
ARTICLES = {"a", "an", "the"}
WORDS = re.compile(r"[a-z]+(?:[-'’][a-z]+)*", re.I)


def clean(pred):
    if pred["capped"] or pred["unknown_tokens"] or pred["truncated"]:
        return ""
    tokens = pred["prediction"].strip().removesuffix(".").split()
    simple = [ascii_text(s).casefold() for s in tokens]
    if (
        not 1 <= len(simple) <= 3
        or len(set(simple)) != len(simple)
        or any(t in BLOCKED or not WORDS.fullmatch(t) for t in simple)
        or simple[-1] in ARTICLES
    ):
        return ""
    if simple[0] in ARTICLES:
        tokens[0] = simple[0]
    return " ".join(tokens)


def normalized(term):
    return ascii_text(term).casefold()


def pair_terms(options):
    raw, short = zip(*options, strict=True)
    yield "original", raw
    yield "stripped", short
    yield "either", [a or b for a, b in options]
    yield "stable", [a if normalized(a) == normalized(b) else "" for a, b in options]


def candidate(template, baseline, options):
    for policy, terms in pair_terms(options):
        allowed = all(terms) and len({normalized(t) for t in terms}) == 2
        active = allowed and template is not None
        yield dict(
            policy=policy,
            terms=terms,
            dictionary=allowed,
            consensus=template is not None,
            active=active,
            baseline=baseline,
            prediction=fill(template, terms) if active else baseline,
        )


def prepare(study):
    events, variants, candidates = inputs(study)
    forms = {}
    for i, r in events.items():
        words = surface_forms(r["forms"][r["observed"]], r["verb"])
        forms[i] = [(w, re.sub("[mḥ]$", "", w)) for w in words]
    sources = {x: model_source(x)[0] for row in forms.values() for pair in row for x in pair}
    unique = list(dict.fromkeys(sources.values()))
    study.params.update(
        checkpoint=384,
        systems=SYSTEMS,
        limit=16,
        batch=12,
        sampling="greedy",
        input="isolated participant original and stripped",
        policies=POLICIES,
    )
    raw = []
    decoded = []
    for system in SYSTEMS:
        model, tok = prepare_nllb(study, system)
        preds = generate(
            study, system, unique, model, tok, limit=study.params["limit"], batch_size=study.params["batch"]
        )
        del model, tok
        gc.collect()
        if any(not p["logits_checked"] or p["truncated"] for p in preds):
            raise ValueError("Incomplete isolated word translation")
        dictionary = {s: clean(v) for s, v in zip(unique, preds, strict=True)}
        decoded.extend(
            dict(system=system, source=s, usable=dictionary[s], **v)
            for s, v in zip(unique, preds, strict=True)
        )
        for i, event in events.items():
            first = variants[system, i][event["observed"]][0]
            template = select(candidates.get((system, i), []), cross_pair=True)
            options = [(dictionary[sources[a]], dictionary[sources[b]]) for a, b in forms[i]]
            for rec in candidate(template, first, options):
                raw.append(dict(id=i, system=system, **rec))
    study.rows("terms", decoded)
    return (events, raw, masked(events, raw)), decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    study = Study(parser.parse_args().work_dir, "c5l")
    (_, _, panel), decoded = prepare(study)
    path = study.base / "c5l-masked.jsonl"
    write_jsonl(path, masked_rows(panel))
    print(len(decoded), "word translations,", len(panel), "masked tasks in", path)


if __name__ == "__main__":
    main()
