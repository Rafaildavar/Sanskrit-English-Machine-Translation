"""Card 02, C5f. Subtract the same-candidate preference on an intervened source."""

from collections import defaultdict
from itertools import chain
import math

from ..config import PROJECT, file_sha256, read_json, read_jsonl
from .common import paired_mean
from .roles import SYSTEMS, templates

GRID = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5)
ORDERS = ("sov", "osv")
BLOCKS = {
    "initial": {"names", "common"},
    "unseen_both": {"new_names", "new_common"},
    "unseen_verbs": {"cross_names", "cross_common"},
    "unseen_nouns": {"cross_new_names", "cross_new_common"},
}


def parent(study, code, suffix):
    manifest = read_json(PROJECT / "history/cpu/manifest.json")[code]
    study.params["parent"] = code
    # A local regeneration can differ with library versions. Record the actual digests.
    path = study.base / code
    if file_sha256(path / "summary.json") == manifest["summary_sha256"]:
        study.params["matching_summary_run"] = manifest["run_id"]
    result = {}
    for model in SYSTEMS:
        file = path / (model + "-" + suffix + ".jsonl")
        study.inputs[code + "-" + file.name] = file_sha256(file)
        result[model] = list(read_jsonl(file))
    return result


def events(records):
    index = {}
    for row in records:
        if row["kind"] == "natural":
            continue
        if row["id"] in index:
            raise ValueError("Duplicate event")
        index[row["id"]] = row
    for template in chain(templates(), templates(cross=True)):
        row = index[template["id"]]
        if not template.items() <= row.items():
            raise ValueError("Changed source or candidate")
        key, direction = row["id"].rsplit(":", 1)
        reverse = index[key + ":" + str(1 - int(direction))]
        if row["right"] != reverse["wrong"] or row["wrong"] != reverse["right"]:
            raise ValueError("Expected the same alternatives with opposite keys")
        for order, bare, opposite, opposite_bare in (
            ("sov", "bare", "osv", "bare_osv"),
            ("osv", "bare_osv", "sov", "bare"),
        ):
            if row[bare] != reverse[opposite_bare]:
                raise ValueError("The order of noun stems must not change")
            yield {
                "id": row["id"],
                "pair": row["pair"],
                "group": key,
                "order": order,
                "verb": row["verb"],
                "kind": row["kind"],
                **{
                    name: controls(row[name], reverse[name], order, bare, opposite, opposite_bare)
                    for name in ("margin", "per_token")
                },
            }
    if len(index) != 720:
        raise ValueError("Expected exactly 720 directed events")


def controls(main, reverse, order, bare, opposite, opposite_bare):
    # Both original and intervened inputs must use the SAME orientation of the English pair.
    if not math.isclose(main[bare], -reverse[opposite_bare], abs_tol=1e-8):
        raise ValueError("Asymmetric stem control")
    return {
        "base": main[order],
        "bare": main[bare],
        "stripped": main[order] - main[bare],
        "exchange": main[order] + reverse[opposite],
        "average": main["average"],
    }


def paired_hits(after, before, groups):
    delta = [int(a) - int(b) for a, b in zip(after, before, strict=True)]
    return dict(paired_mean(delta, groups, 5000), gains=delta.count(1), losses=delta.count(-1))


def grid(rows):
    by_order = {k: [r["margin"] for r in rows if r["order"] == k] for k in ORDERS}
    return {
        weight: {k: sum(r["base"] > weight * r["bare"] for r in sample) for k, sample in by_order.items()}
        for weight in GRID
    }


def best_weight(scores):
    return max(scores, key=lambda w: (sum(scores[w].values()), -w))


def summarize(rows, weight, *, detail=False):
    for r in rows:
        for field in ("margin", "per_token"):
            z = r[field]
            z["tuned"] = z["base"] - weight * z["bare"]
    names = tuple(rows[0]["margin"])
    results = {}
    for order in ("all", *ORDERS):
        batch = [r for r in rows if order == "all" or r["order"] == order]
        hits = {k: [r["margin"][k] > 0 for r in batch] for k in names}
        results[order] = {
            "n": len(batch),
            "correct": {k: sum(v) for k, v in hits.items()},
            "ties": {k: sum(r["margin"][k] == 0 for r in batch) for k in names},
            "per_token": {k: sum(r["per_token"][k] > 0 for r in batch) for k in names},
        }
        if detail:
            results[order]["vs_base"] = {
                k: paired_hits(hits[k], hits["base"], [x["pair"] for x in batch])
                for k in ("stripped", "exchange", "tuned", "average")
            }
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    if any(len(block) != 4 or len({(x["id"], x["order"]) for x in block}) != 4 for block in groups.values()):
        raise ValueError("Incomplete quartet")
    perfect = {k: [all(r["margin"][k] > 0 for r in g) for g in groups.values()] for k in names}
    results["quartets"] = {"n": len(groups), "correct": {k: sum(v) for k, v in perfect.items()}}
    if detail:
        results["quartets"]["vs_base"] = {
            k: paired_hits(perfect[k], perfect["base"], [g[0]["pair"] for g in groups.values()])
            for k in ("stripped", "exchange", "tuned", "average")
        }
    return results


def run(study):
    study.params.update(
        weights=GRID,
        checkpoint=384,
        systems=SYSTEMS,
        draws=5000,
        tie="miss",
        fit="maximize total on initial only, smallest coefficient on ties",
    )
    result = {}
    for system, raw in parent(study, "c5", "contrast").items():
        rows = list(events(raw))
        blocks = {k: [r for r in rows if r["kind"] in v] for k, v in BLOCKS.items()}
        if sum(map(len, blocks.values())) != len(rows):
            raise ValueError("Missing or repeated block")
        scores = {k: grid(v) for k, v in blocks.items()}
        weight = best_weight(scores["initial"])
        total = summarize(rows, weight, detail=True)
        result[system] = {
            "all": total,
            "weight": weight,
            "grid": scores,
            "blocks": {k: summarize(v, weight, detail=k == "unseen_both") for k, v in blocks.items()},
            "verbs": {
                v: summarize([r for r in rows if r["verb"] == v], weight)
                for v in sorted({r["verb"] for r in rows})
            },
        }
        study.rows(system + "-controls", rows)
        h = total["osv"]["correct"]
        q = total["quartets"]["correct"]
        study.log(
            {
                f"{system}_{k}_{name}": total[k]["correct"][name] / total[k]["n"]
                for k in ("all", "sov", "osv", "quartets")
                for name in ("base", "stripped", "exchange", "tuned")
            },
            f"{system.upper()}, объект в начале. Верных выборов из 720 было {h['base']}, "
            f"стало {h['stripped']} при вычитании оценки основ и {h['exchange']} при обмене окончаниями. "
            f"Все четыре решения верны в {q['base']}, {q['stripped']} и {q['exchange']} группах из 360 соответственно.",
        )
    return result
