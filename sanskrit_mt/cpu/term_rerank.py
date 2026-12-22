"""C5r. Measure exact lexical recovery first, downstream role preservation second."""

from collections import Counter

from ..config import PROJECT, file_sha256, read_jsonl
from .common import ascii_text
from .isolated_roles import coverage, no_article
from .paired import binary, primary
from .relaxed_roles import LABELS as RELAXED, PRIOR, RENDERED, ISOLATED, COUNTED
from .rendered_roles import assess
from .restore_names import lookup
from .term_candidates import POLICIES, prepare

LABELS = PROJECT / "configs/cpu-role-rerank-ai.tsv"
PREVIOUS = (*PRIOR, RENDERED, ISOLATED, COUNTED, RELAXED)


def ceiling(events, table, forms, *, article=True):
    def normalize(s):
        return ascii_text(s).casefold() if article else no_article(s)

    ranks = []
    for i, r in events.items():
        wanted = lookup(r, events, exclude=False)
        row = []
        for source, target in zip(forms[i], wanted, strict=True):
            terms = [normalize(x["term"]) for x in table[source]]
            k = normalize(target)
            row.append(terms.index(k) + 1 if k in terms else 0)
        ranks.append(row)
    result = {}
    for depth in range(1, 6):
        result[str(depth)] = dict(
            terms=sum(0 < i <= depth for row in ranks for i in row),
            pairs=sum(all(0 < i <= depth for i in row) for row in ranks),
        )
    return result


def run(study):
    prepared, table, forms, meta = prepare(study)
    events, raw, _ = prepared
    result = assess(study, prepared, POLICIES, LABELS, PREVIOUS, same_template=False)
    result.update(
        training=meta,
        oracle=ceiling(events, table, forms),
        oracle_without_article=ceiling(events, table, forms, article=False),
    )
    path = study.base / "c5n" / "ratings.jsonl"
    study.inputs["c5n-ratings"] = file_sha256(path)
    old = {(r["system"], r["id"]): r for r in read_jsonl(path) if r["policy"] == "plurality"}
    for system, methods in result["systems"].items():
        base = methods["dice"]["events"]
        for k, r in methods.items():
            sample = [x for x in raw if x["system"] == system and x["policy"] == k]
            r["coverage"] = coverage(sample, events)
            if k == "dice":
                for x, y in zip(sample, base, strict=True):
                    prior = old[system, x["id"]]
                    if (
                        any(prior[j] != x[j] for j in ("prediction", "terms", "active"))
                        or y["strict"] != prior["strict"]
                    ):
                        raise ValueError("C5n baseline was not reproduced")
            rows = r["events"]
            if [x["row"] for x in rows] != [x["row"] for x in base]:
                raise ValueError("Role data not paired")
            work = [x["work"] for x in rows]
            verb = [events[x["id"]]["verb"] for x in sample]
            a, b = ([x["term_hits"] == 2 for x in block] for block in (rows, base))
            r["paired"] = {tag: binary(a, b, groups) for tag, groups in (("work", work), ("verb", verb))}
            r["downstream"] = binary(
                [x["strict"] == "preserved" for x in rows], [x["strict"] == "preserved" for x in base], work
            )
            r["changed_terms"] = sum(
                u != v for x in sample for u, v in zip(x["terms"], old[system, x["id"]]["terms"], strict=True)
            )
            r["moves"] = dict(
                Counter(f"{y['term_hits']}_to_{x['term_hits']}" for x, y in zip(rows, base, strict=True))
            )
        c = methods["contrast"]
        dice = methods["dice"]
        if dice["coverage"]["both"] != result["oracle"]["1"]["pairs"]:
            raise ValueError("Incorrect rank-one reference")
        study.log(
            {
                system + "_exact": c["coverage"]["exact"],
                system + "_both": c["coverage"]["both"],
                system + "_role": c["downstream"]["after"],
                system + "_direct": methods["direct"]["coverage"]["both"],
            },
            f"{system.upper()}, 46 событий. Оба обозначения совпали с ключом в {dice['coverage']['both']} случаях "
            f"при выборе по Дайсу и в {c['coverage']['both']} после вычитания оценки пустой подсказки. "
            f"Строгий счёт действия по оценке ИИ {c['downstream']['before']} → {c['downstream']['after']}.",
        )
    main = result["systems"]["e1"]["contrast"]["paired"]["work"]
    result["primary"] = primary(
        main["before"] / main["n"], main["after"] / main["n"], main, higher=True, unit="rate", scale=100
    )
    return result
