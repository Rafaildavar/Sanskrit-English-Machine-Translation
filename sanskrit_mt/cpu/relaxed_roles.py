"""Card 02, C5n. Quantify gains and losses from relaxing template agreement."""

from ..config import PROJECT, file_sha256, read_jsonl
from .common import paired_mean
from .relaxed_templates import POLICIES, prepare
from .rendered_roles import assess
from .term_roles import PRIOR, RENDERED, ISOLATED, LABELS as COUNTED

LABELS = PROJECT / "configs/cpu-role-relaxed-ai.tsv"


def run(study):
    study.params.update(
        draws=5000,
        readout="masked AI, uncertain to unclear",
        primary="e1 plurality",
        policies=POLICIES,
        ranking="frequency, length, generation order",
        prior="c5m dice",
        fallback="c5e observed",
    )
    events, raw, panel = prepare(study)
    result = assess(
        study,
        (events, raw, panel),
        POLICIES,
        LABELS,
        (*PRIOR, RENDERED, ISOLATED, COUNTED),
        same_template=False,
    )
    path = study.base / "c5m" / "ratings.jsonl"
    study.inputs["c5m-ratings"] = file_sha256(path)
    parent = {(r["system"], r["policy"], r["row"]): r["strict"] for r in read_jsonl(path)}
    for system, methods in result["systems"].items():
        for k, r in methods.items():
            previous = "other_works" if k == "other_works" else "dice"
            data = r["events"]
            diff = []
            for row in data:
                row["prior"] = row["with_terms"] if k == "supplied" else parent[system, previous, row["row"]]
                diff.append(int(row["strict"] == "preserved") - int(row["prior"] == "preserved"))
            r["vs_previous"] = paired_mean(diff, [s["work"] for s in data], 5000) | dict(
                gains=diff.count(1), losses=diff.count(-1)
            )
            r["exact_both"] = sum(s["term_hits"] == 2 for s in data)
            r["successful_exact"] = sum(
                s["active"] and s["term_hits"] == 2 and s["strict"] == "preserved" for s in data
            )
        a = methods["plurality"]["all"]
        b = methods["supported"]["all"]
        success = a["strict"]["preserved"]
        confirmed = b["strict"]["preserved"]
        supplied = methods["supplied"]["all"]["strict"]["preserved"]
        study.log(
            {
                system + "_preserved": success,
                system + "_active": a["active"],
                system + "_confirmed": confirmed,
                system + "_supplied": supplied,
                system + "_short_chrf": a["chrf2"]["prediction"],
            },
            f"{system.upper()}, 46 событий. При частотном словаре и ослабленном отборе фразы {a['active']} замен, "
            f"строгий счёт ИИ {success}, исходно {a['baseline_strict']['preserved']}. "
            f"С дополнительным подтверждением написаний {confirmed}, при доступе к словарю из ключа {supplied}.",
        )
    return result
