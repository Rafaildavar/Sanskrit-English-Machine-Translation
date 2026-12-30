"""Card 02, C5k. Assess role preservation without supplying English participants."""

from collections import Counter

from ..config import PROJECT, file_sha256, read_jsonl
from .common import ascii_text, paired_mean
from .render_names import POLICIES, prepare
from .restoration import (
    LABELS as RESTORED,
    FIRST_LABELS,
    SHORT_LABELS,
    NAME_LABELS,
    ORDER_LABELS,
    attach,
    check_overlap,
    lookup,
    masked_rows,
    ratings,
    summarize,
)
from .roles import SYSTEMS

LABELS = PROJECT / "configs/cpu-role-rendered-ai.tsv"
PRIOR = (FIRST_LABELS, SHORT_LABELS, NAME_LABELS, ORDER_LABELS, RESTORED)


def matches(guesses, key):
    """Match both terms in their source positions, including any English article."""
    return sum(
        ascii_text(a).casefold() == ascii_text(b).casefold() for a, b in zip(guesses, key, strict=True)
    )


def assess(study, prepared, policies, labels, prior, *, same_template=True):
    events, raw, panel = prepared
    for p in (*prior, labels):
        study.inputs[p.name] = file_sha256(p)
    answers = ratings(panel, labels)
    overlap = {p.name: check_overlap(panel, answers, p) for p in prior}
    control = study.base / "c5j" / "ratings.jsonl"
    study.inputs["c5j-ratings"] = file_sha256(control)
    supplied = {(r["system"], r["id"]): r for r in read_jsonl(control) if r["policy"] == "cross_pair"}
    rows = list(attach(study, events, raw, answers))
    for r in rows:
        other = supplied[r["system"], r["id"]]
        if (
            r["baseline"] != other["baseline"]
            or (same_template and r["consensus"] != other["active"])
            or r["baseline_strict"] != other["baseline_strict"]
        ):
            raise ValueError("Check fallback or cross-pair selection")
        r["with_terms"] = other["strict"]
        r["term_hits"] = matches(r["terms"], lookup(events[r["id"]], events, exclude=False))
    study.rows("ratings", rows)
    study.rows("masked", masked_rows(panel))
    report = dict(
        unique_prompts=len(panel),
        overlap=overlap,
        decisions=dict(Counter(x[0] for x in answers.values())),
        systems={},
    )
    for system in SYSTEMS:
        results = {}
        for policy in policies:
            data = [r for r in rows if r["system"] == system and r["policy"] == policy]
            if len(data) != len({r["id"] for r in data}) or len(data) != 46:
                raise ValueError("Expected 46 outputs per method and system")
            core = summarize(data, detail=True)
            core["terms_correct"] = {
                str(i): sum(r["term_hits"] == i and r["active"] for r in data) for i in range(3)
            }
            core["supplied_preserved"] = sum(r["with_terms"] == "preserved" for r in data)
            core["vs_supplied"] = paired_mean(
                [int(r["strict"] == "preserved") - int(r["with_terms"] == "preserved") for r in data],
                [r["work"] for r in data],
                5000,
            )
            results[policy] = dict(
                all=core,
                object_first=summarize([r for r in data if r["first"] == "O"]),
                unflagged=summarize([r for r in data if r["check"] == "ok"]),
                without_k10=summarize([r for r in data if r["work"] != "K10vimkn_u"]),
                events=[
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
                            "term_hits",
                            "strict",
                            "baseline_strict",
                            "with_terms",
                            "sentence",
                            "baseline_score",
                            "names_score",
                        )
                    }
                    for r in data
                ],
            )
        report["systems"][system] = results
    return report


def run(study):
    study.params.update(
        draws=5000,
        readout="masked AI, uncertain to unclear",
        primary="e1 attested",
        policies=POLICIES,
        prior="c5i canonical + uncapped c5e",
        fallback="c5e observed",
        terms="source-only",
    )
    result = assess(study, prepare(study), POLICIES, LABELS, PRIOR)
    for k, data in result["systems"].items():
        core = data["attested"]["all"]
        full = data["all"]["all"]
        success = core["strict"]["preserved"]
        total = full["strict"]["preserved"]
        study.log(
            {
                k + "_preserved": success,
                k + "_active": core["active"],
                k + "_all": total,
                k + "_short_chrf": core["chrf2"]["prediction"],
            },
            f"{k.upper()}, 46 фраз. Строгий счёт ИИ до подстановки {core['baseline_strict']['preserved']}, "
            f"при подтверждении обоих написаний {success} за {core['active']} замен, "
            f"без ограничения {total} за {full['active']} замен. С готовым словарём было {core['supplied_preserved']}.",
        )
    return result
