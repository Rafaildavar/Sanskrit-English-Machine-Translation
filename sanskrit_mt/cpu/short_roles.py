"""Card 02, C5e. Direction in free translations with the same three components as C5c."""

from collections import Counter
import csv
from statistics import mean

from sacrebleu.metrics import CHRF

from ..config import PROJECT, file_sha256, read_jsonl
from .frame_order import ORDERS
from .role_panel import LABELS, digest, direction, paired, prompt, ratings, tally
from .roles import SYSTEMS, name_status
from .short_generation import generate_short, masked_rows

SHORT_LABELS = PROJECT / "configs" / "cpu-role-short-ai.tsv"


def check_overlap(tasks, answers, previous=LABELS):
    with previous.open(encoding="utf-8") as file:
        old = {
            r["task_sha256"]: (r["agent"], r["borderline"] == "1")
            for r in csv.DictReader(file, delimiter="\t")
        }
    shared = old.keys() & tasks.keys()
    if any(answers[k] != old[k] for k in shared):
        raise ValueError("An existing prompt cannot be re-rated after inspecting the key")
    return len(shared)


def attach(study, events, rows, answers):
    contrasts = {}
    for s in SYSTEMS:
        path = study.base / "c5c" / (s + "-order.jsonl")
        study.inputs["c5c-" + path.name] = file_sha256(path)
        for r in read_jsonl(path):
            event = events[r["id"]]
            if any(r[k] != event[k] for k in ("forms", "right", "wrong", "observed", "check", "work")):
                raise ValueError("C5c frame keys changed")
            for order in ORDERS:
                contrasts[s, r["id"], order] = r["margin"][order] > 0
    metric = CHRF()
    for r in rows:
        event = events[r["id"]]
        key = digest(prompt(event, r["prediction"]))
        code, sensitive = answers[key]
        label = direction(prompt(event, r["prediction"]), event, code)
        order = event["observed"]
        if r["truncated"] or not r["logits_checked"]:
            raise ValueError("An entire short prompt and checked logits were required")
        yield dict(
            id=r["id"],
            system=r["system"],
            order=r["order"],
            observed=order,
            front="S" + order.replace("S", ""),
            first=event["first"],
            group=event["work"],
            flag=event["check"],
            task_sha256=key,
            label=label,
            strict="unclear" if sensitive else label,
            capped=r["capped"],
            forced=contrasts.pop((r["system"], r["id"], r["order"])),
            both=name_status(r["prediction"], event["a"], event["b"]) != "missing",
            score=metric.sentence_score(r["prediction"], [event["right"]]).score,
        )
    if contrasts:
        raise ValueError("Incomplete contrast comparisons")


def counts(rows):
    return dict(
        n=len(rows),
        labels=tally(rows),
        strict=tally(rows, "strict"),
        forced=sum(x["forced"] for x in rows),
        both=sum(x["both"] for x in rows),
        capped=sum(x["capped"] for x in rows),
        mean_sentence_chrf=mean(x["score"] for x in rows),
    )


def policies(rows):
    groups = {
        key: [r for r in rows if r["order"] == r.get(key, key)] for key in ("observed", "front", "SOV", "OSV")
    }
    return {
        "conditions": {k: counts(v) for k, v in groups.items()},
        "front_minus_observed": paired(groups["front"], groups["observed"]),
        "strict_front_minus_observed": paired(groups["front"], groups["observed"], "strict"),
        "sov_minus_osv": paired(groups["SOV"], groups["OSV"]),
    }


def run(study):
    events, raw, tasks = generate_short(study)
    study.params.update(
        draws=2000,
        group="work",
        reviewer="AI only, masked prompts as in C5d",
        metric="share with explicitly preserved event among all rows",
    )
    study.inputs[SHORT_LABELS.name] = file_sha256(SHORT_LABELS)
    study.inputs[LABELS.name] = file_sha256(LABELS)
    answers = ratings(tasks, SHORT_LABELS)
    shared = check_overlap(tasks, answers)
    rows = list(attach(study, events, raw, answers))
    study.rows("ratings", rows)
    study.rows("translations", raw)
    study.rows("masked", masked_rows(tasks))
    result = dict(
        n=len(raw),
        unique=len(tasks),
        reused=shared,
        codes=dict(Counter(a for a, _ in answers.values())),
        borderline=sum(b for _, b in answers.values()),
        totals=counts(rows),
        forced_correct=tally([r for r in rows if r["forced"]]),
        both_terms=tally([r for r in rows if r["both"]]),
        uncapped=tally([r for r in rows if not r["capped"]]),
        by_event=[
            dict(
                index=int(k.split(":")[-1]),
                work=e["work"],
                observed=e["observed"],
                check=e["check"],
                **counts([r for r in rows if r["id"] == k]),
            )
            for k, e in events.items()
        ],
        systems={},
    )
    for s in SYSTEMS:
        data = [r for r in rows if r["system"] == s]
        result["systems"][s] = {
            "fixed": {k: counts([r for r in data if r["order"] == k]) for k in ORDERS},
            "all": policies(data),
            "unflagged": policies([r for r in data if r["flag"] == "ok"]),
            "without_k10": policies([r for r in data if r["group"] != "K10vimkn_u"]),
            "object_before_subject": policies([r for r in data if r["first"] == "O"]),
        }
        m = result["systems"][s]["all"]["conditions"]
        for k, r in m.items():
            study.metrics[f"{s}_{k.lower()}_preserved"] = r["labels"]["preserved"] / r["n"]
        study.notes.append(
            f"{s.upper()}, самостоятельные переводы 46 коротких фраз. По оценке ИИ в порядке упоминаний "
            f"событие сохранено в {m['observed']['labels']['preserved']} ответах, при переносе субъекта "
            f"в начало в {m['front']['labels']['preserved']}. "
            f"При фиксированном SOV таких ответов {m['SOV']['labels']['preserved']}, при OSV "
            f"{m['OSV']['labels']['preserved']}."
        )
    study.log(
        {"n": len(rows), "unique": len(tasks), "reused": shared},
        "Входы составлены из заранее известных форм. Оценка относится к краткому событию. "
        "Проверка специалиста по санскриту не проводилась.",
    )
    return result
