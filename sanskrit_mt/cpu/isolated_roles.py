"""Card 02, C5l. Coverage and role accuracy after translating the participants alone."""

import re
from ..config import PROJECT
from .isolated_generation import POLICIES, prepare, normalized
from .rendered_roles import PRIOR, LABELS as RENDERED, assess, matches
from .restore_names import lookup
from .roles import SYSTEMS

LABELS = PROJECT / "configs/cpu-role-isolated-ai.tsv"


def no_article(term):
    return re.sub(r"^(the|a|an) ", "", normalized(term))


def coverage(data, events):
    known = exact = loose = both = both_loose = 0
    for r in data:
        terms = r["terms"]
        key = lookup(events[r["id"]], events, exclude=False)
        known += sum(bool(w) for w in terms)
        hits = matches(terms, key)
        approx = matches(list(map(no_article, terms)), list(map(no_article, key)))
        exact += hits
        loose += approx
        both += int(hits == 2)
        both_loose += int(approx == 2)
    return dict(
        positions=len(data) * 2,
        usable=known,
        exact=exact,
        without_article=loose,
        both=both,
        both_without_article=both_loose,
    )


def run(study):
    prepared, decoded = prepare(study)
    study.params.update(
        draws=5000,
        readout="masked AI, uncertain to unclear",
        primary="e1 original",
        prior="c5i canonical + terms",
        fallback="c5e observed",
    )
    result = assess(study, prepared, POLICIES, LABELS, (*PRIOR, RENDERED))
    events, raw, _ = prepared
    result["generation"] = {}
    for system in SYSTEMS:
        t = [r for r in decoded if r["system"] == system]
        result["generation"][system] = dict(
            unique=len(t),
            usable=sum(bool(r["usable"]) for r in t),
            capped=sum(r["capped"] for r in t),
            unknown=sum(r["unknown_tokens"] > 0 for r in t),
            complete=sum(r["logits_checked"] and not r["truncated"] for r in t),
        )
        methods = result["systems"][system]
        for k, r in methods.items():
            r["coverage"] = coverage([x for x in raw if x["system"] == system and x["policy"] == k], events)
        a = methods["original"]
        core = a["all"]
        exact = a["coverage"]["exact"]
        kept = core["strict"]["preserved"]
        study.log(
            {
                system + "_preserved": kept,
                system + "_active": core["active"],
                system + "_exact": exact,
                system + "_short_chrf": core["chrf2"]["prediction"],
            },
            f"{system.upper()}, при раздельном переводе исходных форм совпало {exact} из 92 обозначений. "
            f"У 46 событий {core['active']} замен. Строгих сохранений роли по оценке ИИ {kept}, "
            f"исходно {core['baseline_strict']['preserved']}, при заданном словаре {core['supplied_preserved']}.",
        )
    return result
