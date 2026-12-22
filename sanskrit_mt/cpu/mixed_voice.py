"""C5p. Marginalize English active/passive wordings at fixed Sanskrit inputs."""

import numpy as np

from ..config import file_sha256, read_jsonl
from .mixed_cases import assessment, groups, headline, scored, setup
from .roles import SYSTEMS


def parent(study, system, rows):
    path = study.base / "c5o" / (system + "-active.jsonl")
    study.inputs[path.name] = file_sha256(path)
    data = list(read_jsonl(path))
    for r, x in zip(rows, data, strict=True):
        if any(x[k] != v for k, v in r.items()) or x["scores"][0] - x["scores"][2] != x["margins"]["active"]:
            raise ValueError("Changed C5o event or score")
    return data


def combine(active, passive):
    a, n, b, m = active
    c, p, d, q = passive
    # The direction and voice are two different axes of the same four-way decision.
    log_a = float(np.logaddexp(a, b))
    log_p = float(np.logaddexp(c, d))
    mix = float(np.logaddexp(a, c) - np.logaddexp(b, d))
    margins = dict(
        active=a - b,
        passive=c - d,
        mixed=mix,
        balanced=((a - b) + (c - d)) / 2,
        dominant=c - d if log_p > log_a else a - b,
        per_token=(a / n - b / m + c / p - d / q) / 2,
    )
    return dict(
        margins=margins,
        passive_mass=float(np.exp(log_p - np.logaddexp(log_a, log_p))),
        active_length=(n + m) / 2,
        passive_length=(p + q) / 2,
    )


def run(study):
    rows = setup(study)
    study.params.update(score="logaddexp over voice within each direction", prior="C5o active", tie="miss")
    report = dict(systems={}, inputs=len(rows), scores=2 * len(rows) * len(SYSTEMS))
    for system in SYSTEMS:
        active = parent(study, system, rows)
        passive = scored(study, system, rows, passive=True)
        raw = [
            dict(**r, active=x["scores"], passive=passive[r["id"]], **combine(x["scores"], passive[r["id"]]))
            for r, x in zip(rows, active, strict=True)
        ]
        study.rows(system + "-voice", raw)
        agg = report["systems"][system] = assessment(raw, "mixed")
        for k, batch in groups(raw):
            agg[k]["voice"] = dict(
                passive_dominant=sum(r["passive_mass"] > 0.5 for r in batch),
                median_passive_mass=float(np.median([r["passive_mass"] for r in batch])),
                opposite=sum(r["margins"]["active"] * r["margins"]["passive"] < 0 for r in batch),
                active_tokens=float(np.mean([r["active_length"] for r in batch])),
                passive_tokens=float(np.mean([r["passive_length"] for r in batch])),
            )
        c = agg["early"]["comparison"]
        study.log(
            {system + "_early_" + m: agg["early"]["correct"][m] for m in ("active", "passive", "mixed")},
            f"{system.upper()}, ранний объект. Один актив даёт {c['before']} верных выборов из {c['n']}, "
            f"сумма по двум залогам даёт {c['after']}. Исправлено {c['gains']}, потеряно {c['losses']}.",
        )
    return headline(report)
