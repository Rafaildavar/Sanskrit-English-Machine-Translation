"""Card 02, C5i. Order two surrogate forms by the single visible final m."""

import argparse
import gc
from pathlib import Path

from ..config import DEFAULT_WORK_DIR, file_sha256, read_jsonl, write_jsonl
from ..corpus import model_source
from .case_generation import NAMES, question
from .common import Study
from .frame_order import frames
from .inference import generate, prepare_nllb
from .role_panel import digest
from .roles import SYSTEMS
from .short_generation import masked_rows

PAIRS = {"original": NAMES, "additional": (("arjuna", "Arjuna"), ("bhīma", "Bhima"))}
MODES = ("observed", "canonical", "reverse")
FIELDS = (
    "prediction",
    "input_tokens",
    "truncated",
    "capped",
    "generated",
    "unknown_tokens",
    "logits_checked",
)


def substitute(words, verb, verb_index, pair):
    final = [word.endswith("m") for word in words]
    if len(final) != 2 or sum(final) != 1:
        return
    regular = {x[-2:] for x in words} == {"aḥ", "am"}
    for assignment, lexicon in enumerate((pair, pair[::-1])):
        forms = [word[0] + ("m" if mark else "ḥ") for word, mark in zip(lexicon, final, strict=True)]
        orig = forms.copy()
        orig.insert(verb_index, verb)
        head, tail = forms[final.index(False)], forms[final.index(True)]
        for mode, seq in zip(MODES, (orig, [head, tail, verb], [tail, head, verb]), strict=True):
            yield dict(
                mode=mode,
                assignment=assignment,
                names=[x[1] for x in lexicon],
                regular=regular,
                source_IAST=" ".join(seq),
            )


def tasks(rows):
    for r in rows:
        s, o, verb = r["sov"].split(" ", 2)
        order = r["observed"]
        words = [{"S": s, "O": o}[k] for k in order if k != "V"]
        for pair, names in PAIRS.items():
            for t in substitute(words, verb, order.index("V"), names):
                yield dict(id=r["id"], pair=pair, source=model_source(t["source_IAST"])[0], **t)


def generate_canonical(study):
    study.params.update(
        checkpoint=384,
        systems=SYSTEMS,
        batch=24,
        limit=64,
        sampling="greedy",
        orders=MODES,
        marker="unique terminal m",
        names=PAIRS,
        parent="c5h",
    )
    original = study.base / "c5h" / "translations.jsonl"
    study.inputs["c5h-translations"] = file_sha256(original)
    known = {}
    for t in read_jsonl(original):
        source = t["system"], t["source"]
        value = {k: t[k] for k in FIELDS}
        if known.setdefault(source, value) != value:
            raise ValueError("Inconsistent C5h output")
    rows = frames(study)
    events = {r["id"]: r for r in rows}
    jobs = list(tasks(rows))
    results = []
    for system in SYSTEMS:
        get_model, tok = prepare_nllb(study, system)
        new = list(dict.fromkeys(t["source"] for t in jobs if (system, t["source"]) not in known))
        predictions = generate(
            study, system, new, get_model, tok, limit=study.params["limit"], batch_size=study.params["batch"]
        )
        del get_model, tok
        gc.collect()
        fresh = dict(zip(new, predictions, strict=True))
        for job in jobs:
            key = system, job["source"]
            pred = known[key] if key in known else fresh[job["source"]]
            if pred["truncated"] or not pred["logits_checked"]:
                raise ValueError("Incomplete source")
            results.append(dict(system=system, **job, reused=key in known, **{k: pred[k] for k in FIELDS}))
    panel = {}
    for r in results:
        task = question(events[r["id"]], r)
        key = digest(task)
        if panel.setdefault(key, task) != task:
            raise ValueError("Conflicting prompt")
    return events, results, dict(sorted(panel.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    args = parser.parse_args()
    study = Study(args.work_dir, "c5i")
    _, out, panel = generate_canonical(study)
    target = study.base / "c5i-masked.jsonl"
    write_jsonl(target, masked_rows(panel))
    print(len(out), "results", len(panel), "unique prompts", target)


if __name__ == "__main__":
    main()
