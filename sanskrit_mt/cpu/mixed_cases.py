"""C5o. Cross a name and a common noun with six verbs, two directions and six orders."""

from itertools import product
from collections import defaultdict

import numpy as np

from ..config import fingerprint
from ..corpus import model_source
from .frame_order import ORDERS, SWAP
from .paired import DRAWS, binary, bounds, multiplicity, primary
from .paired_scores import score
from .roles import NOUNS, SYSTEMS
from .common import SEED

FORMS = {
    "paśyati": ("sees", "seen"),
    "rakṣati": ("protects", "protected"),
    "jayati": ("defeats", "defeated"),
    "tyajati": ("abandons", "abandoned"),
    "nayati": ("leads", "led"),
    "tāḍayati": ("strikes", "struck"),
}
FRESH = tuple(FORMS)[2:]
EARLY = tuple(k for k in ORDERS if k.index("O") < k.index("S"))


def wording(a, b, verb, passive=False):
    finite, participle = FORMS[verb]
    s = f"{b} is {participle} by {a}." if passive else f"{a} {finite} {b}."
    return s[:1].upper() + s[1:]


def panel():
    for (x, a), (y, b), v in product(NOUNS["new_names"], NOUNS["new_common"], FORMS):
        if not (x.endswith("a") and y.endswith("a")):
            raise ValueError("Only masculine a-stems")
        group = f"{x}-{y}:{v}"
        for d, (s, o, first, last) in enumerate(((x, y, a, b), (y, x, b, a))):
            terms = dict(S=s + "ḥ", O=o + "m", V=v)
            for k in ORDERS:
                text = " ".join(terms[c] for c in k)
                source, script = model_source(text)
                if script != "iast":
                    raise ValueError("Check Devanagari conversion")
                yield dict(
                    id=f"{group}:{d}:{k}",
                    pair=f"{x}-{y}",
                    group=group,
                    name=x,
                    common=y,
                    verb=v,
                    direction=d,
                    order=k,
                    a=first,
                    b=last,
                    early=k in EARLY,
                    source=source,
                    sa=text,
                    right=wording(first, last, v),
                    wrong=wording(last, first, v),
                )


def opposite(r, *, exchange):
    d = 1 - r["direction"] if exchange else r["direction"]
    return f"{r['group']}:{d}:{r['order'].translate(SWAP)}"


def setup(study, batch=8):
    rows = list(panel())
    if len(rows) != 2592 or any(len({r[k] for r in rows}) != 2592 for k in ("source", "id")):
        raise ValueError("Incomplete panel or duplicated input")
    study.params.update(
        orders=ORDERS,
        verbs=FORMS,
        systems=SYSTEMS,
        checkpoint=384,
        draws=DRAWS,
        batch=batch,
        inputs_per_system=len(rows),
        primary_system="e1",
        primary_orders=EARLY,
    )
    study.inputs["mixed-panel"] = fingerprint(rows)
    return rows


def scored(study, system, rows, *, passive=False):
    queries = []
    for r in rows:
        a, b, v = r["a"], r["b"], r["verb"]
        queries.extend((r["source"], wording(x, y, v, passive)) for x, y in ((a, b), (b, a)))
    if len(set(queries)) != 2 * len(rows):
        raise ValueError("Unexpected duplicate contrast")
    table = score(study, system, queries)
    return {r["id"]: [*table[queries[2 * i]], *table[queries[2 * i + 1]]] for i, r in enumerate(rows)}


def margins(rows, values):
    def gap(idx, normalize=False):
        a, n, b, m = values[idx]
        return a / n - b / m if normalize else a - b

    for r in rows:
        same = opposite(r, exchange=False)
        reversed_id = opposite(r, exchange=True)
        a = gap(r["id"])
        # The exchanged input is keyed to the reverse event, so its margin must be added.
        yield {
            **r,
            "scores": values[r["id"]],
            "margins": dict(
                active=a,
                exchange=a + gap(reversed_id),
                average=(a + gap(same)) / 2,
                normalized=gap(r["id"], True),
                exchange_normalized=gap(r["id"], True) + gap(reversed_id, True),
            ),
        }


def crossed(rows, diffs, draws=DRAWS):
    """Resample the three crossed lists separately, after averaging over orders/directions."""
    keys = ("name", "common", "verb")
    idx = []
    shape = []
    for k in keys:
        labels, index = np.unique([r[k] for r in rows], return_inverse=True)
        shape.append(len(labels))
        idx.append(index)
    cells = np.zeros(shape)
    totals = np.zeros(shape)
    np.add.at(cells, tuple(idx), 1)
    np.add.at(totals, tuple(idx), diffs)
    if not np.all(cells == cells.flat[0]) or cells.flat[0] < 1:
        raise ValueError("Expected balanced cells for crossed resampling")
    rng = np.random.default_rng(SEED)
    mats = [multiplicity(n, draws, rng) / n for n in shape]
    values = np.einsum("ij,ik,il,jkl->i", *mats, totals / cells, optimize=True)
    return dict(shape=shape, n=len(rows), delta=float(np.mean(diffs)), **bounds(values))


def groups(rows):
    yield "all", rows
    yield "early", [r for r in rows if r["early"]]
    yield "late", [r for r in rows if not r["early"]]
    for k in ORDERS:
        yield k, [r for r in rows if r["order"] == k]
    for k in FORMS:
        yield k, [r for r in rows if r["early"] and r["verb"] == k]
    yield "fresh", [r for r in rows if r["early"] and r["verb"] in FRESH]
    yield "familiar", [r for r in rows if r["early"] and r["verb"] not in FRESH]
    for d, tag in enumerate(("name_agent", "name_patient")):
        yield tag, [r for r in rows if r["early"] and r["direction"] == d]


def paired_summary(rows, after, before):
    pairs = [r["pair"] for r in rows]
    values = binary(after, before, pairs)
    values["crossed"] = crossed(rows, np.array(after, int) - np.array(before, int))
    return values


def assessment(rows, proposed):
    result = {}
    methods = tuple(rows[0]["margins"])
    for k, batch in groups(rows):
        hits = {m: [r["margins"][m] > 0 for r in batch] for m in methods}
        item = result[k] = dict(
            n=len(batch),
            correct={m: int(sum(x)) for m, x in hits.items()},
            ties={m: sum(int(r["margins"][m] == 0) for r in batch) for m in methods},
        )
        if k in {"early", "late", "all", "fresh"}:
            item["comparison"] = paired_summary(batch, hits[proposed], hits["active"])
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["group"]].append(r)
    if len(blocks) != 216 or any(len(x) != 12 for x in blocks.values()):
        raise ValueError("Expected twelve decisions per lexical event")
    result["perfect"] = dict(
        n=len(blocks),
        correct={
            m: sum(all(r["margins"][m] > 0 for r in block) for block in blocks.values()) for m in methods
        },
    )
    return result


def headline(report):
    x = report["systems"]["e1"]["early"]
    z = x["comparison"]
    report["primary"] = primary(
        z["before"] / x["n"], z["after"] / x["n"], z, higher=True, unit="rate", scale=100
    )
    return report


def run(study):
    rows = setup(study)
    study.params.update(
        score="full active log probability, forced tag excluded, EOS included",
        intervention="exchange case endings at fixed stem positions",
        tie="miss",
    )
    result = dict(systems={}, inputs=len(rows), scores=2 * len(rows) * len(SYSTEMS))
    for system in SYSTEMS:
        raw = list(margins(rows, scored(study, system, rows)))
        study.rows(system + "-active", raw)
        agg = result["systems"][system] = assessment(raw, "exchange")
        c = agg["early"]["comparison"]
        study.log(
            {system + "_early_" + m: agg["early"]["correct"][m] for m in ("active", "exchange", "average")},
            f"{system.upper()}, объект раньше субъекта. Из {c['n']} решений верны {c['before']} до обмена "
            f"окончаниями и {c['after']} после. Исправлено {c['gains']}, потеряно {c['losses']}.",
        )
    return headline(result)
