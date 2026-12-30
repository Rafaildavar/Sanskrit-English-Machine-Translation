"""Card 02, C5h. Produce a masked set of translations before any scoring."""

import argparse
import gc
from pathlib import Path

from ..config import DEFAULT_WORK_DIR, write_jsonl
from ..corpus import model_source
from .common import Study
from .frame_order import frames
from .inference import generate, prepare_nllb
from .role_panel import digest, prompt
from .roles import SYSTEMS
from .short_generation import masked_rows

NAMES = (("rāma", "Rama"), ("kṛṣṇa", "Krishna"))


def replacements(words, verb, verb_index):
    """Use surface positions only. Neither roles nor any English reference is available."""
    if len(words) != 2 or verb_index not in (0, 1, 2):
        raise ValueError("Expected two participants and a verb")
    ending = [w.endswith("m") for w in words]
    if sum(ending) != 1:
        return
    regular = {x[-2:] for x in words} == {"aḥ", "am"}
    for assignment, names in enumerate((NAMES, NAMES[::-1])):
        for treatment in ("marked", "bare"):
            sa = [
                x[0] + (("m" if mark else "ḥ") if treatment == "marked" else "")
                for x, mark in zip(names, ending, strict=True)
            ]
            sa.insert(verb_index, verb)
            yield dict(
                assignment=assignment,
                treatment=treatment,
                regular=regular,
                source_IAST=" ".join(sa),
                names=[x[1] for x in names],
            )


def tasks(rows):
    for r in rows:
        s, o, verb = r["sov"].split(" ", 2)
        order = r["observed"]
        words = [{"S": s, "O": o}[k] for k in order if k != "V"]
        expected = list(words)
        expected.insert(order.index("V"), verb)
        if " ".join(expected) != r["forms"][order]:
            raise ValueError("Position mismatch")
        for t in replacements(words, verb, order.index("V")):
            yield dict(id=r["id"], source=model_source(t["source_IAST"])[0], **t)


def question(event, output):
    _, _, action, text = prompt(event, output["prediction"])
    return (*sorted(output["names"]), action, text)


def generate_cases(study):
    study.params.update(
        checkpoint=384,
        systems=SYSTEMS,
        batch=24,
        limit=64,
        sampling="greedy",
        order="observed",
        marker="unique terminal m",
        names=NAMES,
        approaches=("marked", "bare"),
    )
    rows = frames(study)
    events = {r["id"]: r for r in rows}
    jobs = list(tasks(rows))
    results = []
    for system in SYSTEMS:
        get_model, tok = prepare_nllb(study, system)
        predictions = generate(
            study,
            system,
            [j["source"] for j in jobs],
            get_model,
            tok,
            limit=study.params["limit"],
            batch_size=study.params["batch"],
        )
        del get_model, tok
        gc.collect()
        for job, pred in zip(jobs, predictions, strict=True):
            if pred["truncated"] or not pred["logits_checked"]:
                raise ValueError("Invalid prediction")
            results.append(dict(system=system, **job, **pred))
    panel = {}
    for t in results:
        task = question(events[t["id"]], t)
        key = digest(task)
        if panel.setdefault(key, task) != task:
            raise ValueError("Duplicate prompt key")
    return events, results, dict(sorted(panel.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    args = parser.parse_args()
    study = Study(args.work_dir, "c5h")
    _, out, panel = generate_cases(study)
    target = study.base / "c5h-masked.jsonl"
    write_jsonl(target, masked_rows(panel))
    print(len(out), "translations", len(panel), "unique prompts", target)


if __name__ == "__main__":
    main()
