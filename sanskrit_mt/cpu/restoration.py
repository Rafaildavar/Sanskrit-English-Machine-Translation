"""Card 02, C5j. Audit restored text against baseline readings and a names-only control."""

from collections import Counter

from sacrebleu.metrics import CHRF

from ..config import PROJECT, file_sha256, read_jsonl
from .case_decoding import LABELS as NAME_LABELS
from .canonical_roles import LABELS as ORDER_LABELS
from .common import paired_mean
from .restore_names import RULES, lookup, prepare
from .role_panel import CATEGORIES, LABELS as FIRST_LABELS, digest, direction, prompt, ratings
from .roles import SYSTEMS
from .short_generation import masked_rows
from .short_roles import SHORT_LABELS, check_overlap

LABELS = PROJECT / "configs/cpu-role-restoration-ai.tsv"


def attach(study, events, rows, answers):
    path = study.base / "c5e" / "ratings.jsonl"
    study.inputs["c5e-ratings"] = file_sha256(path)
    old = {(r["system"], r["id"]): r for r in read_jsonl(path) if r["observed"] == r["order"]}
    metric = CHRF()
    for r in rows:
        event = events[r["id"]]
        base = old[r["system"], r["id"]]
        if digest(prompt(event, r["baseline"])) != base["task_sha256"]:
            raise ValueError("Mismatched C5e reference")
        question = prompt(event, r["prediction"])
        key = digest(question)
        code, flag = answers[key]
        label = direction(question, event, code)
        strict = "unclear" if flag else label
        if not r["active"] and strict != base["strict"]:
            raise ValueError("Fallback answer was re-rated")
        terms = r["terms"] if "terms" in r else lookup(event, events, exclude=r["policy"] == "other_events")
        plain = " ".join(terms) + "." if r["active"] else r["baseline"]
        yield dict(
            r,
            row=int(r["id"].split(":")[-1]),
            work=event["work"],
            verb=event["verb"],
            first=event["first"],
            check=event["check"],
            reference=event["right"],
            names=plain,
            task_sha256=key,
            baseline_strict=base["strict"],
            label=label,
            strict=strict,
            sentence=metric.sentence_score(r["prediction"], [event["right"]]).score,
            baseline_score=base["score"],
            names_score=metric.sentence_score(plain, [event["right"]]).score,
        )


def summarize(rows, *, detail=False):
    m = CHRF()
    h = [int(r["strict"] == "preserved") - int(r["baseline_strict"] == "preserved") for r in rows]

    def corpus(k):
        return m.corpus_score([x[k] for x in rows], [[x["reference"] for x in rows]]).score

    result = dict(
        n=len(rows),
        dictionary=sum(r["dictionary"] for r in rows),
        consensus=sum(r["consensus"] for r in rows),
        active=sum(r["active"] for r in rows),
        gains=h.count(1),
        losses=h.count(-1),
        **{
            field: {label: sum(r[field] == label for r in rows) for label in CATEGORIES}
            for field in ("strict", "label", "baseline_strict")
        },
        chrf2={k: corpus(k) for k in ("prediction", "baseline", "names")},
    )
    if detail:
        work = [r["work"] for r in rows]
        result["vs_base"] = paired_mean(h, work, 5000)
        result["by_verb"] = paired_mean(h, [r["verb"] for r in rows], 5000)
        for k in ("baseline_score", "names_score"):
            result["sentence_minus_" + k] = paired_mean([x["sentence"] - x[k] for x in rows], work, 5000)
    return result


def run(study):
    events, raw, panel = prepare(study)
    study.params.update(
        draws=5000,
        readout="masked AI, borderline to unclear",
        primary="e1 cross_pair",
        prior="c5i canonical",
        fallback="c5e observed",
        rules=RULES,
    )
    study.inputs[LABELS.name] = file_sha256(LABELS)
    answers = ratings(panel, LABELS)
    for path in (FIRST_LABELS, SHORT_LABELS, NAME_LABELS, ORDER_LABELS):
        study.inputs[path.name] = file_sha256(path)
        check_overlap(panel, answers, path)
    rows = list(attach(study, events, raw, answers))
    study.rows("ratings", rows)
    study.rows("masked", masked_rows(panel))
    report = dict(
        unique_prompts=len(panel), decisions=dict(Counter(x[0] for x in answers.values())), systems={}
    )
    for system in SYSTEMS:
        results = {}
        for rule in RULES:
            data = [r for r in rows if r["policy"] == rule and r["system"] == system]
            if len({r["id"] for r in data}) != 46:
                raise ValueError("Expected 46 events including fallback")
            results[rule] = {
                "all": summarize(data, detail=True),
                "object_first": summarize([r for r in data if r["first"] == "O"]),
                "unflagged": summarize([r for r in data if r["check"] == "ok"]),
                "without_k10": summarize([r for r in data if r["work"] != "K10vimkn_u"]),
                "events": [
                    {
                        k: r[k]
                        for k in (
                            "row",
                            "work",
                            "check",
                            "first",
                            "dictionary",
                            "consensus",
                            "active",
                            "baseline_strict",
                            "strict",
                            "sentence",
                            "baseline_score",
                            "names_score",
                        )
                    }
                    for r in data
                ],
            }
        report["systems"][system] = results
        core = results["cross_pair"]["all"]
        baseline = core["baseline_strict"]["preserved"]
        success = core["strict"]["preserved"]
        other = results["other_events"]["all"]
        study.log(
            {
                system + "_preserved": success,
                system + "_active": core["active"],
                system + "_other_events": other["strict"]["preserved"],
                system + "_short_chrf": core["chrf2"]["prediction"],
            },
            f"{system.upper()}, 46 коротких фраз. Строгий счёт ИИ при исходном порядке {baseline}, "
            f"после возврата имён из готового словаря {success} при {core['active']} заменах. "
            f"По словарю только из остальных событий замен {other['active']}, "
            f"сохранений направления {other['strict']['preserved']}.",
        )
    return report
