"""C4o. Combine explicit Sanskrit cues with two outside renderings on symmetric edits."""

import re
from collections import Counter

import numpy as np

from ..config import read_json
from .common import SEED
from .negation_guard import cases
from .paired import DRAWS, bounds, multiplicity, primary
from .reference_budget import CALIBRATION, percent, selection, source

MARKS = ("न", "नैव", "नहि")
METHODS = ("two", "joint", "english", "source")


def cue(text):
    return int(any(t in MARKS for t in re.findall(r"[\u0900-\u0963]+", text)))


def vote(sa, signals):
    """1 requests the negative variant, 0 positive, None defers to the metric."""
    if sa not in (0, 1) or signals not in (0, 1, 2):
        raise ValueError("Invalid cues")
    en = signals // 2 if signals != 1 else None
    return dict(two=None, joint=sa if sa == en else None, english=en, source=sa)


def evaluate(r, sa):
    choices = vote(sa, r["signals"])
    truth = int(r["direction"] == "delete")
    default = r["errors"]["two"]
    return {
        **r,
        "cue": sa,
        "joint_override": choices["joint"] is not None,
        "miss": {k: default if x is None else float(x != truth) for k, x in choices.items()},
    }


def summarize(data):
    results = {}
    for mode in ("delete", "insert"):
        batch = [r for r in data if r["direction"] == mode]
        losses = {k: np.array([r["miss"][k] for r in batch]) for k in METHODS}
        shift = losses["joint"] - losses["two"]
        results[mode] = dict(
            n=len(batch),
            verses=len({r["verse"] for r in batch}),
            candidates=len({(r["verse"], r["version"]) for r in batch}),
            forced=sum(r["joint_override"] for r in batch),
            fixed=float(np.maximum(-shift, 0).sum()),
            introduced=float(np.maximum(shift, 0).sum()),
            errors={k: float(v.sum()) for k, v in losses.items()},
            rates={k: float(v.mean()) for k, v in losses.items()},
            signals={
                f"{sa}_{n}": count
                for (sa, n), count in sorted(Counter((s["cue"], s["signals"]) for s in batch).items())
            },
        )
    results["balanced"] = {
        k: (results["delete"]["rates"][k] + results["insert"]["rates"][k]) / 2 for k in METHODS
    }
    return results


def bootstrap(data, key, draws=DRAWS):
    labels, idx = np.unique([r[key] for r in data], return_inverse=True)
    table = np.zeros((len(labels), 2, 3))
    for j, r in zip(idx, data, strict=True):
        table[j, int(r["direction"] == "insert")] += [
            1,
            r["miss"]["joint"] - r["miss"]["two"],
            r["miss"]["joint"] - r["miss"]["english"],
        ]
    rng = np.random.default_rng(SEED)
    values = (multiplicity(len(labels), draws, rng) @ table.reshape(len(labels), -1)).reshape(draws, 2, -1)
    values = values[(values[:, :, 0] > 0).all(1)]
    x = (values[:, :, 1:] / values[:, :, :1]).mean(1)
    total = table.sum(0)
    return dict(
        clusters=len(labels),
        requested=draws,
        delta=float((total[:, 1] / total[:, 0]).mean()),
        **bounds(x[:, 0]),
        vs_english=dict(delta=float((total[:, 2] / total[:, 0]).mean()), **bounds(x[:, 1])),
    )


def run(study):
    study.params.update(
        draws=DRAWS,
        forms=MARKS,
        cost="two references + Sanskrit",
        primary="macro error across C4j edits",
        rule="override if all three cues agree",
    )
    rows = source(study)
    matches, exclude = selection(rows)
    chosen = [
        rows[k]
        for i, j, _ in matches
        if not exclude[i] and rows[i]["chapter"] not in CALIBRATION
        for k in (i, j)
    ]
    original = {r["id"]: cue(r["text"]) for r in read_json(study.data("gita-verse.json"))}
    if len(chosen) != 408:
        raise ValueError("Expected C4j population")
    data = [evaluate(r, original[r["verse"]]) for r in cases(chosen)]
    study.rows("choices", data)
    report = summarize(data)
    report["paired"] = {k: bootstrap(data, k) for k in ("verse", "chapter")}
    report["source_verses"] = sum(original[i] for i in {r["verse"] for r in data})
    report["omit_chapter"] = {}
    for k in sorted({r["chapter"] for r in data}):
        reduced = summarize([r for r in data if r["chapter"] != k])["balanced"]
        report["omit_chapter"][str(k)] = reduced["joint"] - reduced["two"]
    x = report["balanced"]
    report["primary"] = primary(
        x["two"], x["joint"], report["paired"]["verse"], higher=False, unit="rate", scale=100
    )
    study.log(
        x,
        f"Средняя частота ошибок при вставке и удалении отрицания с двумя эталонами {percent(x['two'])}, "
        f"при согласии с санскритским признаком {percent(x['joint'])}, "
        f"при согласии только двух английских сигналов {percent(x['english'])}.",
    )
    return report
