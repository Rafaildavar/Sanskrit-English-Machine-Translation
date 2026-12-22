"""Card 02, C5c. Keep the same three word groups in all six permutations."""

from collections import Counter
import csv
import gc
from importlib.metadata import version
from itertools import permutations

from ..config import PROJECT, file_sha256, fingerprint, read_json, write_json
from ..corpus import model_source
from .common import paired_mean
from .inference import prepare_nllb
from .roles import SYSTEMS, log_probabilities, natural

ANCHORS = PROJECT / "configs" / "cpu-role-order.tsv"
ORDERS = tuple("".join(p) for p in permutations("SOV"))
SWAP = str.maketrans("SO", "OS")


def validate(row, anchors):
    if row["id"].split(":")[-1] != anchors["index"]:
        raise ValueError("Wrong validation index")
    pos = {}
    for key in "sov":
        token = anchors["surface_" + key]
        start = int(anchors["pos_" + key])
        if start < 0 or not token or not row["original"].startswith(token, start):
            raise ValueError("Check Sanskrit anchors")
        pos[key.upper()] = start
    order = "".join(sorted(pos, key=pos.get))
    if len(set(pos.values())) != 3 or order != anchors["order"] or order.replace("V", "")[0] != row["first"]:
        raise ValueError("Inconsistent role positions")
    subject, obj, verb = row["sov"].split(" ", 2)
    words = dict(S=subject, O=obj, V=verb)
    if verb != row["verb"] or row["osv"] != f"{obj} {subject} {verb}":
        raise ValueError("Expected three components with a shared verb")
    return {
        **row,
        "observed": order,
        "check": anchors["check"],
        "forms": {k: " ".join(words[c] for c in k) for k in ORDERS},
    }


def frames(study):
    study.inputs[ANCHORS.name] = file_sha256(ANCHORS)
    with ANCHORS.open(encoding="utf-8") as file:
        return [
            validate(r, a) for r, a in zip(natural(study), csv.DictReader(file, delimiter="\t"), strict=True)
        ]


def variants(order, margins):
    front = "S" + order.replace("S", "")
    mirror = order.translate(SWAP)
    return {
        "observed": margins[order],
        "front": margins[front],
        "front_pair": (margins[front] + margins[front.translate(SWAP)]) / 2,
        "subject_before_object": margins[order if order.index("S") < order.index("O") else mirror],
        "mirror_pair": (margins[order] + margins[mirror]) / 2,
        **margins,
    }


def likelihoods(study, rows, model):
    get_model, tok = prepare_nllb(study, model)
    queries = [
        (model_source(r["forms"][order])[0], r[answer])
        for r in rows
        for order in ORDERS
        for answer in ("right", "wrong")
    ]
    packages = {name: version(name) for name in ("torch", "transformers", "peft")}
    root = study.base / "role-scores"
    root.mkdir(exist_ok=True)
    key = fingerprint(["order-v1", model, study.params, study.inputs, queries, packages])
    path = root / (key + ".json")
    if not path.exists():
        write_json(path, log_probabilities(get_model(), tok, queries, batch_size=study.params["batch"]))
    values = read_json(path)
    if len(queries) != len(values):
        raise ValueError("Contrast cache length mismatch")
    del get_model, tok
    gc.collect()
    it = iter(values)
    details = []
    for r in rows:
        margins, normalized, scores = {}, {}, {}
        for order in ORDERS:
            (good, n), (bad, m) = next(it), next(it)
            scores[order] = [good, n, bad, m]
            margins[order] = good - bad
            normalized[order] = good / n - bad / m
        details.append(
            {
                **r,
                "scores": scores,
                "margin": variants(r["observed"], margins),
                "normalized": variants(r["observed"], normalized),
            }
        )
    return details


def summarize(rows):
    if not rows:
        raise ValueError("No matching events")
    works = [x["work"] for x in rows]
    outcomes = {k: [int(x["margin"][k] > 0) for x in rows] for k in rows[0]["margin"]}
    result = {
        "n": len(rows),
        "works": len(set(works)),
        "hits": {k: sum(v) for k, v in outcomes.items()},
        "ties": {k: sum(r["margin"][k] == 0 for r in rows) for k in outcomes},
        "per_token": {k: sum(r["normalized"][k] > 0 for r in rows) for k in outcomes},
    }
    for a, b in (
        ("front", "observed"),
        ("front_pair", "front"),
        ("front_pair", "observed"),
        ("subject_before_object", "observed"),
        ("mirror_pair", "subject_before_object"),
    ):
        diff = [u - v for u, v in zip(outcomes[a], outcomes[b], strict=True)]
        result[a + "_minus_" + b] = {
            **paired_mean(diff, works),
            "gains": diff.count(1),
            "losses": diff.count(-1),
        }
    return result


def run(study):
    study.params.update(
        checkpoint=384,
        batch=8,
        systems=SYSTEMS,
        orders=ORDERS,
        score="log p from first English token to EOS",
        draws=2000,
    )
    rows = frames(study)
    summary = {
        "n": len(rows),
        "orders": dict(Counter(r["observed"] for r in rows)),
        "anchors": [
            {"row": r["id"].split(":")[-1], "work": r["work"], "order": r["observed"], "check": r["check"]}
            for r in rows
        ],
        "systems": {},
    }
    for model in SYSTEMS:
        print("Scoring", model, flush=True)
        detail = likelihoods(study, rows, model)
        study.rows(model + "-order", detail)
        sets = {
            "all": detail,
            "object_before_subject": [r for r in detail if r["first"] == "O"],
            "subject_moved": [r for r in detail if not r["observed"].startswith("S")],
            "without_k10": [r for r in detail if r["work"] != "K10vimkn_u"],
            "unflagged": [r for r in detail if r["check"] == "ok"],
            "unflagged_object_before_subject": [
                r for r in detail if r["check"] == "ok" and r["first"] == "O"
            ],
        }
        summary["systems"][model] = {k: summarize(sample) for k, sample in sets.items()}
        totals = summary["systems"][model]["all"]
        for k in ("observed", "front", "front_pair"):
            study.metrics[f"{model}_{k}"] = totals["hits"][k] / totals["n"]
        h = totals["hits"]
        study.notes.append(
            f"{model.upper()}, {len(rows)} событий с тремя компонентами. В исходной последовательности "
            f"{h['observed']} верных выборов, при переносе субъекта в начало {h['front']}, "
            f"при усреднении с обратным порядком участников {h['front_pair']}."
        )
    return summary
