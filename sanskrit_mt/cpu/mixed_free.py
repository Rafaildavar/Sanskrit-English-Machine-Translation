"""C5q. Decode the same mixed pairs without showing the English alternatives."""

from collections import Counter
import gc

from sacrebleu.metrics import CHRF

from .common import chrf
from .inference import generate, prepare_nllb
from .mixed_cases import EARLY, FORMS, groups, opposite, paired_summary, setup
from .mixed_voice import parent
from .paired import primary
from .roles import SYSTEMS, name_status
from .voice import parse


def natural_order(text, verb):
    """Use only the two visible case suffixes, never the English key."""
    words = text.split()
    if len(words) != 3 or words.count(verb) != 1:
        raise ValueError("Expected two forms and one verb")
    i, j = [k for k, w in enumerate(words) if w != verb]
    if words[i].endswith("m") and words[j].endswith("ḥ"):
        words[i], words[j] = words[j], words[i]
    if not (words[i].endswith("ḥ") and words[j].endswith("m")):
        raise ValueError("Ineligible endings")
    return " ".join(words)


def decode(study, system, rows):
    get_model, tok = prepare_nllb(study, system)
    generations = generate(
        study,
        system,
        [r["source"] for r in rows],
        get_model,
        tok,
        limit=study.params["limit"],
        batch_size=study.params["batch"],
    )
    del get_model, tok
    gc.collect()
    output = []
    metric = CHRF()
    for r, pred in zip(rows, generations, strict=True):
        if not pred["logits_checked"] or pred["truncated"]:
            raise ValueError("Missing or truncated inference")
        text = pred["prediction"]
        voice, label = parse(text, r, forms=FORMS)
        _, loose = parse(text, r, forms=FORMS, expanded=True)
        output.append(
            {
                **r,
                **pred,
                "voice": voice,
                "strict": label,
                "expanded": loose,
                "proxy": name_status(text, r["a"], r["b"]),
                "sentence": metric.sentence_score(text, [r["right"]]).score,
                "forced": r["margins"]["active"] > 0,
            }
        )
    return output


def stats(batch):
    n = len(batch)
    counts = Counter(x["strict"] for x in batch)
    return dict(
        n=n,
        strict={k: counts[k] for k in ("correct", "reversed", "unknown")},
        expanded=sum(r["expanded"] == "correct" for r in batch),
        passive_correct=sum(r["voice"] == "passive" and r["strict"] == "correct" for r in batch),
        active_correct=sum(r["voice"] == "active" and r["strict"] == "correct" for r in batch),
        missing=sum(r["proxy"] == "missing" for r in batch),
        forced=sum(x["forced"] for x in batch),
        forced_and_generated=sum(x["forced"] and x["strict"] == "correct" for x in batch),
        empty=sum(not r["prediction"].strip() for r in batch),
        capped=sum(r["capped"] for r in batch),
        unknown_tokens=sum(r["unknown_tokens"] > 0 for r in batch),
        sentence_chrf=sum(r["sentence"] for r in batch) / n,
        corpus_chrf=chrf([r["prediction"] for r in batch], [r["right"] for r in batch]),
    )


def comparison(early, late):
    for x, y in zip(early, late, strict=True):
        if (
            not x["early"]
            or y["early"]
            or x["right"] != y["right"]
            or natural_order(x["sa"], x["verb"]) != y["sa"]
        ):
            raise ValueError("Incorrect pairing of generated answers")
    y = [r["strict"] == "correct" for r in late]
    x = [r["strict"] == "correct" for r in early]
    return dict(
        **paired_summary(early, y, x),
        unchanged=sum(a["prediction"] == b["prediction"] for a, b in zip(early, late, strict=True)),
        transitions={
            f"{a}_to_{b}": n
            for (a, b), n in sorted(
                Counter((v["strict"], w["strict"]) for v, w in zip(early, late, strict=True)).items()
            )
        },
        voice_changes={
            f"{a}_to_{b}": n
            for (a, b), n in sorted(
                Counter(
                    (v["voice"], w["voice"])
                    for v, w in zip(early, late, strict=True)
                    if v["strict"] == w["strict"] == "correct"
                ).items()
            )
        },
    )


def breakdown(raw):
    table = {r["id"]: r for r in raw}
    result = {}
    for k, batch in groups(raw):
        record = result[k] = stats(batch)
        if all(r["early"] for r in batch):
            late = [table[opposite(r, exchange=False)] for r in batch]
            record["after"] = stats(late)
            if k in {"early", "fresh", *EARLY}:
                record["comparison"] = comparison(batch, late)
    return result


def run(study):
    inputs = setup(study, batch=24)
    study.params.update(
        limit=64,
        sampling="greedy",
        grammar="C5b strict with six fixed mixed verb forms",
        intervention="swap O and S when m precedes visarga, preserve verb position",
    )
    report = dict(systems={}, generations=len(inputs) * len(SYSTEMS))
    for system in SYSTEMS:
        rows = parent(study, system, inputs)
        raw = decode(study, system, rows)
        study.rows(system + "-free", raw)
        agg = report["systems"][system] = breakdown(raw)
        c = agg["early"]["comparison"]
        study.log(
            {
                system + "_early": c["before"],
                system + "_after": c["after"],
                system + "_unknown": agg["early"]["strict"]["unknown"],
                system + "_gains": c["gains"],
                system + "_losses": c["losses"],
            },
            f"{system.upper()}, {c['n']} самостоятельных переводов с ранним объектом. "
            f"Строго распознано правильных действий {c['before']} до перестановки и {c['after']} после. "
            f"Новых попаданий {c['gains']}, потеряно {c['losses']}.",
        )
    c = report["systems"]["e1"]["early"]["comparison"]
    report["primary"] = primary(
        c["before"] / c["n"], c["after"] / c["n"], c, higher=True, unit="rate", scale=100
    )
    return report
