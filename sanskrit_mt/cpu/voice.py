"""C5b. Check surface order and metric preferences on identifiable clauses in C5."""

from collections import Counter
import re

from ..config import file_sha256, read_jsonl
from .common import ascii_text
from .content import VERB_FORMS, lexical_metrics, probes
from .roles import HELD, SYSTEMS, VERBS, free_sample, name_status, templates

PARENT = "f71c8fa1def94b06954d141a444ed771"
SOURCE = "b76cf84737edf961adc43ba20e12729c9faa7b90ff194b578f4ad4ed4d697c87"
FINITE = dict(VERBS + HELD)
VARIANTS = {
    "student": "disciple",
    "doctor": "physician",
    "boy": "child",
    "teacher": "guru",
    "bhima": "bhim",
    "rama": "ram",
    "gopala": "gopal",
    "govinda": "govind",
    "shiva": "siva",
    "krishna": "krsna",
}


def parse(text, event, *, expanded=False, forms=None):
    """Only score an entire clause with the given participants and predicate."""
    text = " ".join(ascii_text(text).casefold().split()).removesuffix(".").rstrip()

    def noun(phrase):
        word = ascii_text(phrase).casefold().removeprefix("the ")
        choices = [word]
        if expanded and word in VARIANTS:
            choices.append(VARIANTS[word])
        title = "(?:lord )?" if expanded and not phrase.startswith("the ") else ""
        return "(?:(?:the|a|an) )?" + title + "(?:" + "|".join(map(re.escape, choices)) + ")"

    agent, patient = noun(event["a"]), noun(event["b"])
    if forms is None:
        finite, participle = FINITE[event["verb"]], VERB_FORMS[event["verb"]][1]
    else:
        finite, participle = forms[event["verb"]]
    passive = f"is {participle} by"
    for label, a, b in (("correct", agent, patient), ("reversed", patient, agent)):
        if re.fullmatch(f"{a} {finite} {b}", text):
            return "active", label
        if re.fullmatch(f"{b} {passive} {a}", text):
            return "passive", label
    return "unknown", "unknown"


def checked(rows):
    """Regenerate the sample and verify each input, reference, proxy and key."""
    pool = list(templates()) + list(templates(cross=True))
    expected = {(s, e["id"], order): e for e, order in free_sample(pool) for s in SYSTEMS}
    for r in rows:
        if r["kind"] == "natural" and r["order"] == "original":
            continue
        event = expected.pop((r["system"], r["id"], r["order"]), None)
        if (
            event is None
            or event["kind"] != r["kind"]
            or event[r["order"]] != r["source"]
            or event["right"] != r["reference"]
            or r["right"] != r["reference"]
            or r["proxy"] != name_status(r["prediction"], event["a"], event["b"])
        ):
            raise ValueError("Unexpected or duplicate C5 output")
        yield r, event
    if expected:
        raise ValueError("Missing C5 outputs")


def outcomes(rows):
    """Separate errors of the surface proxy from abstentions."""
    counts = Counter((r["voice"], r["direction"]) for r in rows)
    flagged = [r for r in rows if r["proxy"] == "reversed"]
    return {
        "n": len(rows),
        "unknown": counts["unknown", "unknown"],
        **{
            voice + "_" + direction: counts[voice, direction]
            for voice in ("active", "passive")
            for direction in ("correct", "reversed")
        },
        "surface_reversed": len(flagged),
        "flagged_passive_correct": sum(
            r["voice"] == "passive" and r["direction"] == "correct" for r in flagged
        ),
        "flagged_active_reversed": sum(
            r["voice"] == "active" and r["direction"] == "reversed" for r in flagged
        ),
        "flagged_unknown": sum(r["voice"] == "unknown" for r in flagged),
    }


def preference(metric, prediction, references, direction):
    """Compare with the expressed English direction, even when the translation is wrong."""
    gold = 0 if direction == "correct" else 1
    scores = [metric.sentence_score(prediction, [candidate]).score for candidate in references]
    diff = scores[gold] - scores[1 - gold]
    if abs(diff) <= 1e-10:
        return "tie"
    return "agree" if diff > 0 else "oppose"


def diagnostics(records):
    unique = {(r["id"], r["prediction"]): r for r in records}
    result = {}
    for voice, ref in (("active", "active"), ("passive", "active"), ("passive", "passive")):
        subset = [r for r in unique.values() if r["voice"] == voice]
        result[voice + "_vs_" + ref] = {
            "n": len(subset),
            "correct": sum(r["direction"] == "correct" for r in subset),
            **{
                name: {"agree": 0, "tie": 0, "oppose": 0, **Counter(r["metrics"][ref][name] for r in subset)}
                for name in ("chrf", "chrfpp", "bleu")
            },
        }
    return result


def run(study):
    path = study.base / "c5" / "translations.jsonl"
    if not path.exists():
        raise FileNotFoundError("Run C5 first in the same work directory")
    digest = study.inputs["c5-translations.jsonl"] = file_sha256(path)
    study.params.update(
        parent_run=PARENT if digest == SOURCE else "local C5",
        sample="free synthetic clauses only",
        variants=VARIANTS,
        deduplicate_on=["id", "prediction"],
    )
    pairs = list(checked(read_jsonl(path)))
    passive = {r["id"]: (r["correct"], r["reversed"]) for r in probes() if r["style"] == "passive"}
    metrics = lexical_metrics(sentence=True)
    summary = {}
    for mode in ("strict", "expanded"):
        records = []
        for r, event in pairs:
            voice, direction = parse(r["prediction"], event, expanded=mode == "expanded")
            scores = {}
            if voice != "unknown":
                references = {"active": (event["right"], event["wrong"])}
                if voice == "passive":
                    references["passive"] = passive[r["id"]]
                scores = {
                    ref: {
                        name: preference(m, r["prediction"], choices, direction)
                        for name, m in metrics.items()
                    }
                    for ref, choices in references.items()
                }
            records.append({**r, "voice": voice, "direction": direction, "metrics": scores})
        study.rows(mode, records)
        summary[mode] = {"preferences": diagnostics(records)}
        for s in SYSTEMS:
            result = summary[mode][s] = {
                order: outcomes([r for r in records if r["system"] == s and r["order"] == order])
                for order in ("sov", "osv")
            }
            x = result["osv"]
            study.metrics[f"{mode}_{s}_osv_flagged_passive"] = x["flagged_passive_correct"]
            if mode == "strict":
                study.notes.append(
                    f"{s.upper()}, объект первым. Из {x['surface_reversed']} переводов с обратным порядком "
                    f"имён подходят под правильную пассивную конструкцию {x['flagged_passive_correct']}. "
                    f"На всех {x['n']} переводах вне строгого шаблона остаётся {x['unknown']}."
                )
    return summary
