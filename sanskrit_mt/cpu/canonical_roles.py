"""Card 02, C5i. Read precommitted agent judgements under canonical and reversed order."""

from collections import Counter
import csv
from statistics import mean

from ..config import PROJECT, file_sha256, read_jsonl
from .canonical_generation import MODES, PAIRS, generate_canonical
from .case_decoding import LABELS as NAME_LABELS, attach
from .common import paired_mean
from .role_panel import CATEGORIES, LABELS as OLD_LABELS, ratings
from .roles import SYSTEMS
from .short_generation import masked_rows
from .short_roles import SHORT_LABELS, check_overlap

LABELS = PROJECT / "configs/cpu-role-canonical-ai.tsv"


def previous(study, panel, answers):
    known = set()
    for path in (OLD_LABELS, SHORT_LABELS, NAME_LABELS):
        study.inputs[path.name] = file_sha256(path)
        check_overlap(panel, answers, path)
        with path.open(encoding="utf-8") as file:
            known.update(row["task_sha256"] for row in csv.DictReader(file, delimiter="\t"))
    return len(known & panel.keys())


def join(study, events, outputs, answers):
    old = study.base / "c5h" / "ratings.jsonl"
    study.inputs["c5h-ratings"] = file_sha256(old)
    baseline = {(r["system"], r["id"], r["assignment"]): r for r in read_jsonl(old) if r["mode"] == "marked"}
    joined = []
    for r in outputs:
        label = attach(events[r["id"]], dict(r, treatment=r["mode"]), answers)
        if r["pair"] == "original" and r["mode"] == "observed":
            previous = baseline.pop((r["system"], r["id"], r["assignment"]))
            if not r["reused"] or any(previous[k] != label[k] for k in ("strict", "label", "task_sha256")):
                raise ValueError("A C5h output or label changed")
        joined.append(dict(label, pair=r["pair"]))
    if baseline:
        raise ValueError("Missing C5h rows")
    return joined


def merge(events, records):
    index = {(r["id"], r["pair"], r["assignment"], r["mode"]): r for r in records}
    if len(index) != len(records):
        raise ValueError("Duplicate translation")
    rows = []
    for i, r in events.items():
        s, o, _ = r["sov"].split(" ", 2)
        if s.endswith("m") == o.endswith("m"):
            continue
        row = dict(
            row=int(i.split(":")[-1]),
            work=r["work"],
            verb=r["verb"],
            order=r["observed"],
            first=r["first"],
            check=r["check"],
            regular={s[-2:], o[-2:]} == {"aḥ", "am"},
        )
        for mode in MODES:
            row[mode] = [index.pop((i, pair, j, mode)) for pair in PAIRS for j in (0, 1)]
        rows.append(row)
    if index or len(rows) != 45:
        raise ValueError("Expected 45 matched events per system")
    return rows


def summary(rows, pair=None, detail=False):
    items = {mode: [[t for t in r[mode] if not pair or t["pair"] == pair] for r in rows] for mode in MODES}
    width = 4 if not pair else 2
    result = dict(events=len(rows), assignments=width)
    for mode, sample in items.items():
        flat = [t for group in sample for t in group]
        counts = [sum(t["strict"] == "preserved" for t in group) for group in sample]
        result[mode] = dict(
            n=len(flat),
            **{
                field: {k: sum(t[field] == k for t in flat) for k in CATEGORIES}
                for field in ("strict", "label")
            },
            histogram=[counts.count(k) for k in range(width + 1)],
            capped=sum(t["capped"] for t in flat),
        )
    if detail:

        def score(mode, subtract=False):
            return [
                mean(
                    int(t["strict"] == "preserved") - int(subtract and t["strict"] == "reversed")
                    for t in batch
                )
                for batch in items[mode]
            ]

        result["comparisons"] = {}
        for other in ("observed", "reverse"):
            ordinary, net = (
                [x - y for x, y in zip(score("canonical", flag), score(other, flag), strict=True)]
                for flag in (False, True)
            )
            result["comparisons"][other] = dict(
                gain=sum(x > 0 for x in ordinary),
                loss=sum(x < 0 for x in ordinary),
                work=paired_mean(ordinary, [r["work"] for r in rows], 5000),
                verb=paired_mean(ordinary, [r["verb"] for r in rows], 5000),
                net_work=paired_mean(net, [r["work"] for r in rows], 5000),
            )
    return result


def run(study):
    events, raw, panel = generate_canonical(study)
    study.params.update(draws=5000, readout="masked AI, borderline to unclear", primary="e1, object first")
    study.inputs[LABELS.name] = file_sha256(LABELS)
    answers = ratings(panel, LABELS)
    shared = previous(study, panel, answers)
    ratings_list = join(study, events, raw, answers)
    study.rows("ratings", ratings_list)
    study.rows("masked", masked_rows(panel))
    study.rows("translations", raw)
    result = dict(
        n=len(raw),
        unique_prompts=len(panel),
        shared=shared,
        reused=sum(x["reused"] for x in raw),
        new_inputs=len({r["source"] for r in raw if not r["reused"]}),
        unique_inputs=len({r["source"] for r in raw}),
        decisions=dict(Counter(x[0] for x in answers.values())),
        borderline=sum(x[1] for x in answers.values()),
        systems={},
    )
    for system in SYSTEMS:
        rows = merge(events, [r for r in ratings_list if r["system"] == system])
        obj = [r for r in rows if r["first"] == "O"]
        report = dict(
            all=summary(rows, detail=True),
            object_first=summary(obj, detail=True),
            subject_first=summary([r for r in rows if r["first"] == "S"]),
            unflagged=summary([r for r in rows if r["check"] == "ok"]),
            unflagged_object=summary([r for r in obj if r["check"] == "ok"]),
            regular=summary([r for r in rows if r["regular"]]),
            no_k10=summary([r for r in rows if r["work"] != "K10vimkn_u"]),
            by_pair={k: dict(all=summary(rows, k), object_first=summary(obj, k)) for k in PAIRS},
            by_verb={
                v: summary([r for r in rows if r["verb"] == v]) for v in sorted({r["verb"] for r in rows})
            },
            events=[
                {k: v if k not in MODES else [x["strict"] for x in v] for k, v in r.items()} for r in rows
            ],
        )
        result["systems"][system] = report
        core = report["object_first"]
        study.log(
            {
                system + "_" + k + "_" + mode: v[mode]["strict"]["preserved"] / v[mode]["n"]
                for k, v in (("object", core), ("all", report["all"]))
                for mode in MODES
            },
            f"{system.upper()}, 11 исходных событий с ранним объектом, четыре назначения имён. "
            f"В строгой оценке ИИ из 44 вариантов сохранено {core['observed']['strict']['preserved']} "
            f"в исходном порядке, {core['canonical']['strict']['preserved']} после перестановки "
            f"и {core['reverse']['strict']['preserved']} в обратном порядке. "
            f"Все четыре назначения успешны в {core['canonical']['histogram'][-1]} случаях после перестановки.",
        )
    return result
