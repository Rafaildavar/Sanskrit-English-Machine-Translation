"""C6n. Estimate automatic majority correction gains and damage without changing raw data."""

from collections import Counter

from .paired import DRAWS, binary, primary
from .review import MAIN, OTHERS
from .review_rotation import panel

LIMITS = (3, 4, 5)


def resolve(term, choices, threshold):
    """Missing text cannot cast a vote. An explicit empty alignment can win."""
    if threshold < 3 or len(choices) != 5:
        raise ValueError("A strict majority of five is required")
    counts = Counter(x for x in choices if x is not None)
    for proposal, n in counts.items():
        if n >= threshold:
            return proposal
    return term


def transition(r, threshold):
    a = r["term"]
    b = resolve(a, r["choices"].values(), threshold)
    target = r["target"]
    kind = ("offered" if a else "empty") + "_to_" + ("offered" if b else "empty")
    return dict(
        id=r["id"],
        work=r["work"],
        word=r["word"],
        conflict=r["conflict"],
        available=r["available"],
        before=a == target,
        after=b == target,
        category=kind,
        changed=b != a,
        disputed=target is None,
        correction=sorted(b),
        original=sorted(a),
    )


def counts(rows):
    a = sum(r["before"] for r in rows)
    b = sum(r["after"] for r in rows)
    diff = [int(r["after"]) - int(r["before"]) for r in rows if r["changed"]]
    if b - a != sum(diff):
        raise ValueError("A change of correctness without a change of proposal")
    return dict(
        n=len(rows),
        changed=len(diff),
        before=a,
        after=b,
        net=b - a,
        fixed=diff.count(1),
        damaged=diff.count(-1),
        still_wrong=diff.count(0),
        changed_no_majority=sum(r["changed"] and r["disputed"] for r in rows),
    )


def describe(data):
    changed = [x for x in data if x["changed"]]
    paired = binary([x["after"] for x in data], [x["before"] for x in data], [x["work"] for x in data])
    # Keep the estimand on the 959-word scale while resampling works of unequal length.
    scale = len(data)
    spread = dict(
        delta=paired["after"] - paired["before"],
        draws=paired["draws"],
        clusters=paired["clusters"],
        **{k: [v * scale for v in paired[k]] for k in ("ci95", "ci995")},
    )
    return dict(
        all=counts(data),
        paired=spread,
        by_type={
            k: counts([x for x in changed if x["category"] == k])
            for k in ("offered_to_empty", "empty_to_offered", "offered_to_offered")
        },
        overlaps=counts([x for x in data if x["conflict"]]),
        full_votes=counts([x for x in data if x["available"] == 5]),
        with_majority=counts([x for x in data if not x["disputed"]]),
        omitted={
            w: counts([x for x in data if x["work"] != w])["net"] for w in sorted({x["work"] for x in data})
        },
    )


def run(study):
    study.params.update(
        draws=DRAWS,
        primary=3,
        thresholds=LIMITS,
        main=MAIN,
        voters=OTHERS,
        metric="strict confirmations per 959 tokens",
        policy="replay only, empty votes allowed",
    )
    _, base = panel(study)
    result = {"thresholds": {}}
    for t in LIMITS:
        data = [transition(r, t) for r in base]
        result["thresholds"][str(t)] = describe(data)
        study.rows(f"edits-{t}", (r for r in data if r["changed"]))
    x = result["thresholds"]["3"]
    a = x["all"]
    result["primary"] = primary(a["before"], a["after"], x["paired"], higher=True, unit="count")
    study.log(
        {k: a[k] for k in ("changed", "fixed", "damaged", "net", "before", "after")},
        f"При пороге 3 из 5 заменили бы {a['changed']} соответствий из 959. "
        f"Исправлений {a['fixed']}, потеряно подтверждений {a['damaged']}, "
        f"остались без подтверждения после замены {a['still_wrong']}. "
        f"Итоговый счёт {a['before']} → {a['after']}.",
    )
    return result
