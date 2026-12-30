"""Card 02, C5e. Translate all six orders for the 46 three-constituent C5c frames."""

import argparse
import gc
from pathlib import Path

from ..config import DEFAULT_WORK_DIR, write_jsonl
from ..corpus import model_source
from .common import Study
from .frame_order import ORDERS, frames
from .inference import generate, prepare_nllb
from .role_panel import masked
from .roles import SYSTEMS


def tasks(rows):
    for row in rows:
        for order in ORDERS:
            yield row["id"], order, model_source(row["forms"][order])[0]


def generate_short(study):
    study.params.update(
        checkpoint=384,
        systems=SYSTEMS,
        orders=ORDERS,
        batch=24,
        limit=64,
        sampling="greedy",
        sample="all C5c frames",
    )
    events = frames(study)
    inputs = list(tasks(events))
    output = []
    for system in SYSTEMS:
        get_model, tok = prepare_nllb(study, system)
        predictions = generate(
            study,
            system,
            [x[2] for x in inputs],
            get_model,
            tok,
            limit=study.params["limit"],
            batch_size=study.params["batch"],
        )
        del get_model, tok
        gc.collect()
        output.extend(
            dict(id=idx, order=order, system=system, source=source, **pred)
            for (idx, order, source), pred in zip(inputs, predictions, strict=True)
        )
    events = {e["id"]: e for e in events}
    return events, output, masked(events, output)


def masked_rows(panel):
    for key, (a, b, verb, text) in panel.items():
        yield dict(task_sha256=key, participant_a=a, participant_b=b, action=verb, output=text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    args = parser.parse_args()
    study = Study(args.work_dir, "c5e")
    _, output, panel = generate_short(study)
    target = study.base / "c5e-masked.jsonl"
    write_jsonl(target, masked_rows(panel))
    print(len(output), "outputs", len(panel), "masked tasks in", target)


if __name__ == "__main__":
    main()
