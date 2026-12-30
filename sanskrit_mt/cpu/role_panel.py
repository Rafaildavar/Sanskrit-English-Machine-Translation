"""Card 02, C5d. Score masked AI judgements separately from the human review files."""

from collections import Counter
import csv
from hashlib import sha256
import json
from statistics import mean

from sacrebleu.metrics import CHRF

from ..config import PROJECT, file_sha256, read_jsonl
from .common import paired_mean
from .roles import SYSTEMS, free_sample, name_status
from .voice import PARENT, SOURCE, parse

LABELS = PROJECT / "configs" / "cpu-role-ai.tsv"
CATEGORIES = ("preserved", "reversed", "missing", "unclear")


def prompt(event, prediction):
    a, b = event["a"], event["b"]
    prefix, suffix = a[0].upper() + a[1:] + " ", " " + b + "."
    right = event["right"]
    verb = right[len(prefix) : -len(suffix)]
    if not verb or a.casefold() == b.casefold() or prefix + verb + suffix != right:
        raise ValueError("Check role template")
    first, second = sorted([a, b], key=str.casefold)
    return (first, second, verb, prediction)


def digest(task):
    return sha256(json.dumps(task, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def masked(events, translations):
    tasks = {}
    for r in translations:
        task = prompt(events[r["id"]], r["prediction"])
        key = digest(task)
        if tasks.setdefault(key, task) != task:
            raise ValueError("Inconsistent masked prompt")
    return dict(sorted(tasks.items()))


def read_c5(base):
    events = {e["id"]: e for e in read_jsonl(base / "events.jsonl")}
    rows = list(read_jsonl(base / "translations.jsonl"))
    return events, rows


def direction(task, event, code):
    if code in ("M", "U"):
        return "missing" if code == "M" else "unclear"
    if code not in ("A", "B") or {event["a"], event["b"]} != set(task[:2]):
        raise ValueError("Bad participant or judgement")
    return "preserved" if event["a"] == task[0 if code == "A" else 1] else "reversed"


def ratings(tasks, path=LABELS):
    result = {}
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            key, code, borderline = row["task_sha256"], row["agent"], row["borderline"]
            if (
                key in result
                or key not in tasks
                or code not in {"A", "B", "M", "U"}
                or borderline not in {"0", "1"}
            ):
                raise ValueError("Check masked labels and C5 versions")
            if borderline == "1" and code not in {"A", "B"}:
                raise ValueError("Only identified directions can be reclassified")
            result[key] = (code, borderline == "1")
    if result.keys() != set(tasks):
        raise ValueError("Unrated C5 output. Use the original C5 artifacts or rate the new tasks separately")
    return result


def join(events, translations, answers):
    metric = CHRF()
    expected = {(s, e["id"], order) for e, order in free_sample(list(events.values())) for s in SYSTEMS}
    for r in translations:
        event = events[r["id"]]
        text = r["prediction"]
        who = (r["system"], r["id"], r["order"])
        if (
            who not in expected
            or event[r["order"]] != r["source"]
            or r["right"] != event["right"]
            or event.get("original_ref", event["right"]) != r["reference"]
            or r["proxy"] != name_status(text, event["a"], event["b"])
        ):
            raise ValueError("Unexpected C5 translation, prompt or proxy")
        expected.remove(who)
        task = prompt(event, text)
        key = digest(task)
        code, borderline = answers[key]
        label = direction(task, event, code)
        score = metric.sentence_score(text, [r["reference"]]).score
        reverse = None
        grammar = "unknown"
        if r["order"] != "original":
            reverse = metric.sentence_score(text, [event["wrong"]]).score
            grammar = parse(text, event)[1]
        yield dict(
            id=r["id"],
            system=r["system"],
            order=r["order"],
            label=label,
            strict="unclear" if borderline else label,
            group=event.get("work", event["pair"]),
            verb=task[2],
            score=score,
            reverse=reverse,
            grammar=grammar,
            proxy=r["proxy"],
            alias=r["proxy_alias"],
            task_sha256=key,
            forced=r["contrast_ok"],
            capped=r["capped"],
        )
    if expected:
        raise ValueError("Incomplete C5 translations")


def tally(rows, key="label"):
    counts = Counter(r[key] for r in rows)
    return {k: counts[k] for k in CATEGORIES}


def scores(rows):
    if not rows:
        return None
    return dict(
        n=len(rows),
        sentence_chrf=mean(r["score"] for r in rows),
        both=sum(r["proxy"] != "missing" for r in rows),
        forced=sum(r["forced"] for r in rows),
        capped=sum(r["capped"] for r in rows),
    )


def describe(rows):
    detail = {label: [r for r in rows if r["label"] == label] for label in CATEGORIES}
    result = dict(
        n=len(rows),
        groups=len(set(r["group"] for r in rows)),
        totals=scores(rows),
        counts=tally(rows),
        strict=tally(rows, "strict"),
        by_label={k: scores(v) for k, v in detail.items()},
        both=tally([r for r in rows if r["proxy"] != "missing"]),
        both_alias=tally([r for r in rows if r["alias"] != "missing"]),
        surface_reversed=tally([r for r in rows if r["proxy"] == "reversed"]),
        forced_correct=tally([r for r in rows if r["forced"]]),
        forced_wrong=tally([r for r in rows if not r["forced"]]),
    )
    if all(r["reverse"] is not None for r in rows):
        result["prefers_swapped_reference"] = tally([r for r in rows if r["reverse"] > r["score"]])
        result["prefers_true_reference"] = tally([r for r in rows if r["reverse"] < r["score"]])
        result["tied_references"] = tally([r for r in rows if r["reverse"] == r["score"]])
        result["by_action"] = {
            v: tally([r for r in rows if r["verb"] == v]) for v in sorted(set(r["verb"] for r in rows))
        }
    return result


def paired(a, b, key="label"):
    left = {r["id"]: r for r in a}
    right = {r["id"]: r for r in b}
    if left.keys() != right.keys() or len(left) != len(a) or len(right) != len(b):
        raise ValueError("A pair must cover the same event exactly once")
    groups = []
    diffs = []
    for i, x in left.items():
        y = right[i]
        if x["group"] != y["group"]:
            raise ValueError("Paired event group changed")
        groups.append(x["group"])
        diffs.append(int(x[key] == "preserved") - int(y[key] == "preserved"))
    return {**paired_mean(diffs, groups), "gains": diffs.count(1), "losses": diffs.count(-1)}


def run(study):
    base = study.base / "c5"
    for name in ("events.jsonl", "translations.jsonl"):
        study.inputs["c5-" + name] = file_sha256(base / name)
    study.inputs[LABELS.name] = file_sha256(LABELS)
    study.params.update(
        parent_run=PARENT if study.inputs["c5-translations.jsonl"] == SOURCE else "local C5",
        reviewer="AI only, masked direction and system, prior exposure to C5b",
        references="sentence chrF2, active template or full original",
        draws=2000,
        denominator="all responses, including missing and unclear",
    )
    events, raw = read_c5(base)
    tasks = masked(events, raw)
    answers = ratings(tasks)
    rows = list(join(events, raw, answers))
    study.rows("ratings", rows)
    study.rows(
        "masked",
        (
            {"task_sha256": key, "participant_a": a, "participant_b": b, "action": v, "output": t}
            for key, (a, b, v, t) in tasks.items()
        ),
    )
    orders = ("sov", "osv", "original")
    sets = {
        (s, k): [r for r in rows if r["system"] == s and r["order"] == k] for s in SYSTEMS for k in orders
    }
    templates = [r for r in rows if r["order"] != "original"]
    corpus = [r for r in rows if r["order"] == "original"]
    grammar = [r for r in templates if r["grammar"] != "unknown"]
    result = {
        "n": len(rows),
        "unique": len(tasks),
        "codes": dict(Counter(c for c, _ in answers.values())),
        "borderline": sum(b for _, b in answers.values()),
        "templates": describe(templates),
        "corpus": describe(corpus),
        "uncapped_corpus": describe([r for r in corpus if not r["capped"]]),
        "metric_examples": {
            name: {k: record[k] for k in ("id", "system", "order", "score", "reverse", "task_sha256")}
            for name, record in (
                (
                    "high_chrf_reversed",
                    max((r for r in templates if r["label"] == "reversed"), key=lambda r: r["score"]),
                ),
                (
                    "largest_passive_gap",
                    max(
                        (r for r in grammar if r["label"] == "preserved"),
                        key=lambda r: r["reverse"] - r["score"],
                    ),
                ),
            )
        },
        "grammar": dict(
            n=len(grammar),
            agree=sum(
                r["label"] == ("preserved" if r["grammar"] == "correct" else "reversed") for r in grammar
            ),
        ),
        "systems": {},
        "paired": {},
        "without_greets": {},
    }
    for s in SYSTEMS:
        details = result["systems"][s] = {k: describe(sets[s, k]) for k in orders}
        result["paired"][s + "_sov_minus_osv"] = {
            method: paired(sets[s, "sov"], sets[s, "osv"], method) for method in ("label", "strict")
        }
        no_greeting = [[r for r in sets[s, k] if r["verb"] != "greets"] for k in ("sov", "osv")]
        result["without_greets"][s] = paired(*no_greeting)
        for k in orders:
            study.metrics[f"{s}_{k}_preserved"] = details[k]["counts"]["preserved"] / details[k]["n"]
        study.notes.append(
            f"{s.upper()}, оценки ИИ с закрытым ключом. Направление сохранено на "
            f"{details['sov']['counts']['preserved']}/96 входов с субъектом в начале и "
            f"{details['osv']['counts']['preserved']}/96 с объектом в начале. "
            f"На полных строках удалось определить направление в "
            f"{sum(details['original']['counts'][k] for k in ('preserved', 'reversed'))}/46 случаях."
        )
    for x, y in (("e1", "b0"), ("e2", "b0"), ("e2", "e1")):
        result["paired"][x + "_minus_" + y] = {k: paired(sets[x, k], sets[y, k]) for k in orders}
    study.log(
        {"n": len(rows), "unique": len(tasks), "grammar_n": len(grammar)},
        f"Уникальных заданий для ИИ {len(tasks)}, после соединения с ключом {len(rows)} ответов. "
        "Пропуски и неопределённые ответы входят в знаменатель. Независимой оценки человека нет.",
    )
    return result
