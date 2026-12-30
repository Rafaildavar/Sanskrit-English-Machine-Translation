"""Card 02, C5h. Join precommitted masked judgements to the two name assignments."""

from collections import Counter
from statistics import mean

from ..config import PROJECT, file_sha256, read_jsonl
from .case_generation import generate_cases, question
from .common import paired_mean
from .role_panel import CATEGORIES, digest, direction, ratings
from .roles import SYSTEMS
from .short_generation import masked_rows
from .short_roles import SHORT_LABELS, check_overlap

LABELS = PROJECT / "configs/cpu-role-substitution-ai.tsv"


def attach(event, output, answers):
    question_text = question(event, output)
    key = digest(question_text)
    code, borderline = answers[key]
    subject = event["observed"].replace("V", "").index("S")
    first, second = output["names"][subject], output["names"][1 - subject]
    label = direction(question_text, {"a": first, "b": second}, code)
    return dict(
        id=output["id"],
        system=output["system"],
        mode=output["treatment"],
        assignment=output["assignment"],
        regular=output["regular"],
        capped=output["capped"],
        task_sha256=key,
        label=label,
        strict="unclear" if borderline else label,
    )


def events_by_system(rows, original, events, system):
    entries = {}
    for r in rows:
        if r["system"] == system:
            key = (r["id"], r["mode"], r["assignment"])
            if key in entries:
                raise ValueError("Repeated substitution")
            entries[key] = r
    result = []
    for i, r in events.items():
        old = original[system, i]
        if old["observed"] != r["observed"] or old["group"] != r["work"]:
            raise ValueError("Changed baseline")
        tested = (i, "marked", 0) in entries
        item = dict(
            row=int(i.split(":")[-1]),
            work=r["work"],
            verb=r["verb"],
            order=r["observed"],
            first=r["first"],
            check=r["check"],
            baseline=[old],
            tested=tested,
        )
        for k in ("marked", "bare"):
            item[k] = [entries.pop((i, k, t)) for t in (0, 1)] if tested else [old, old]
        item["regular"] = tested and item["marked"][0]["regular"]
        result.append(item)
    if entries or len(result) != 46 or sum(r["tested"] for r in result) != 45:
        raise ValueError("Expected two assignments per treatment and 45 events")
    return result


def summarize(rows, *, detail=False):
    counts = {}
    for k in ("baseline", "marked", "bare"):
        items = [x for r in rows for x in r[k]]
        counts[k] = dict(
            n=len(items),
            capped=sum(r["capped"] for r in items),
            **{
                field: {label: sum(r[field] == label for r in items) for label in CATEGORIES}
                for field in ("strict", "label")
            },
        )
        if k != "baseline":
            counts[k]["preserved_assignments"] = [
                sum(sum(x["strict"] == "preserved" for x in r[k]) == n for r in rows) for n in (0, 1, 2)
            ]
            counts[k]["preserved_by_assignment"] = [
                sum(r[k][j]["strict"] == "preserved" for r in rows) for j in (0, 1)
            ]
    if detail:

        def score(r, k, label):
            return mean(float(x["strict"] == label) for x in r[k])

        paired = {}
        for other in ("baseline", "bare"):
            diff = [score(r, "marked", "preserved") - score(r, other, "preserved") for r in rows]
            net = [
                d - score(r, "marked", "reversed") + score(r, other, "reversed")
                for d, r in zip(diff, rows, strict=True)
            ]
            paired[other] = dict(
                gained=sum(d > 0 for d in diff),
                lost=sum(d < 0 for d in diff),
                work=paired_mean(diff, [r["work"] for r in rows], 5000),
                verb=paired_mean(diff, [r["verb"] for r in rows], 5000),
                net_work=paired_mean(net, [r["work"] for r in rows], 5000),
            )
        counts["versus"] = paired
    counts["events"] = len(rows)
    return counts


def run(study):
    events, raw, panel = generate_cases(study)
    study.params.update(
        draws=5000, readout="masked AI, borderline to unclear", primary="e1", baseline="c5e observed"
    )
    for path in (LABELS, SHORT_LABELS, PROJECT / "configs/cpu-role-ai.tsv"):
        study.inputs[path.name] = file_sha256(path)
    answers = ratings(panel, LABELS)
    shared = check_overlap(panel, answers) + check_overlap(panel, answers, SHORT_LABELS)
    path = study.base / "c5e" / "ratings.jsonl"
    study.inputs["c5e-" + path.name] = file_sha256(path)
    base = {(r["system"], r["id"]): r for r in read_jsonl(path) if r["order"] == r["observed"]}
    if len(base) != 138:
        raise ValueError("Missing C5e baseline")
    rows = [attach(events[t["id"]], t, answers) for t in raw]
    study.rows("translations", raw)
    study.rows("ratings", rows)
    study.rows("masked", masked_rows(panel))
    result = dict(
        n=len(raw),
        unique_prompts=len(panel),
        unique_inputs=len({t["source"] for t in raw}),
        decisions=dict(Counter(x[0] for x in answers.values())),
        borderline=sum(x[1] for x in answers.values()),
        shared=shared,
        systems={},
    )
    for system in SYSTEMS:
        all_rows = events_by_system(rows, base, events, system)
        tested = [r for r in all_rows if r["tested"]]
        summary = {
            "all": summarize(all_rows, detail=True),
            "tested": summarize(tested, detail=True),
            "regular": summarize([r for r in tested if r["regular"]]),
            "unflagged": summarize([r for r in tested if r["check"] == "ok"]),
            "object_before_subject": summarize([r for r in tested if r["first"] == "O"]),
            "no_k10": summarize([r for r in tested if r["work"] != "K10vimkn_u"]),
            "by_verb": {
                v: summarize([r for r in tested if r["verb"] == v])
                for v in sorted({r["verb"] for r in tested})
            },
        }
        summary["events"] = [
            dict(
                row=r["row"],
                work=r["work"],
                order=r["order"],
                regular=r["regular"],
                **{k: [x["strict"] for x in r[k]] for k in ("baseline", "marked", "bare")},
            )
            for r in tested
        ]
        result["systems"][system] = summary
        m = summary["tested"]["marked"]
        old = summary["tested"]["baseline"]
        study.log(
            {system + "_" + k: v / m["n"] for k, v in m["strict"].items()},
            f"{system.upper()}, 45 событий, два назначения имён. ИИ оценил {m['strict']['preserved']} "
            f"из 90 направлений как сохранённые и {m['strict']['reversed']} как обратные. "
            f"В обоих назначениях верны {m['preserved_assignments'][2]} событий. "
            f"В исходном варианте верны {old['strict']['preserved']} из 45.",
        )
    return result
