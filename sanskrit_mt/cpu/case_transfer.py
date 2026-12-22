"""Card 02, C5g. Test the fixed case controls on short corpus events, including fallback."""

import gc
from importlib.metadata import version
from itertools import batched

from ..config import fingerprint, read_json, write_json
from ..corpus import model_source
from .case_controls import paired_hits, parent
from .frame_order import ORDERS, frames
from .inference import prepare_nllb
from .roles import SYSTEMS, log_probabilities


def edit(first, second, method):
    """Use only the two surface forms. Do not query their roles or the candidate key."""
    if method == "stripped":
        edited = tuple(x[:-1] if x.endswith(("ḥ", "m")) else x for x in (first, second))
        return edited if edited != (first, second) else None
    if method == "exchange":
        if {first[-2:], second[-2:]} != {"aḥ", "am"}:
            return None
        return first[:-1] + second[-1], second[:-1] + first[-1]
    raise ValueError(method)


def queries(row):
    x, y, v = row["sov"].split(" ", 2)
    for order in ORDERS:
        for method in ("stripped", "exchange"):
            changed = edit(x, y, method)
            if changed is None:
                continue
            words = {"S": changed[0], "O": changed[1], "V": v}
            source = " ".join(words[c] for c in order)
            yield (
                (row["id"], order, method),
                [(model_source(source)[0], row[side]) for side in ("right", "wrong")],
            )


def score_pairs(study, system, pairs, namespace):
    """Content-address each batch with the input order, model files and runtime."""
    get_model, tok = prepare_nllb(study, system)
    packages = {k: version(k) for k in ("torch", "transformers", "peft")}
    root = study.base / "role-scores"
    root.mkdir(exist_ok=True)
    unique = list(dict.fromkeys(pairs))
    results = {}
    for batch in batched(unique, 320):
        path = root / (
            fingerprint([namespace, system, study.params, study.inputs, batch, packages]) + ".json"
        )
        if not path.exists():
            write_json(path, log_probabilities(get_model(), tok, batch, batch_size=study.params["batch"]))
        results.update(zip(batch, read_json(path), strict=True))
        print(f"{system} scores {len(results)}/{len(unique)}", flush=True)
    get_model.cache_clear()
    del get_model, tok
    gc.collect()
    return results


def margins(scores):
    (a, n), (b, m) = scores
    return a - b, a / n - b / m


def measure(study, system, rows):
    pairs = dict(pair for r in rows for pair in queries(r))
    cache = score_pairs(study, system, [q for x in pairs.values() for q in x], "case-1")
    out = []
    for r in rows:
        result = {k: r[k] for k in ("id", "work", "check", "first", "observed")}
        scores = {}
        for order in ORDERS:
            original = r["scores"][order]
            base = margins((original[:2], original[2:]))
            if base != (r["margin"][order], r["normalized"][order]):
                raise ValueError("Parent likelihoods changed")
            row = {"base": base, "control": {}}
            for method in ("stripped", "exchange"):
                prompt = pairs.get((r["id"], order, method))
                result[method] = prompt is not None
                if prompt:
                    raw = [cache[q] for q in prompt]
                    if [x[1] for x in raw] != original[1::2]:
                        raise ValueError("Control must keep both English candidates")
                    row["control"][method] = raw
                    row[method] = [a - b for a, b in zip(base, margins(raw), strict=True)]
                else:
                    row[method] = base
            scores[order] = row
        out.append(dict(result, scores=scores))
    return out


def summarize(rows, choice="observed", *, detail=False):
    def order(r):
        if choice == "observed":
            return r["observed"]
        if choice == "front":
            return "S" + r["observed"].replace("S", "")
        return choice

    methods = ("base", "stripped", "exchange")
    scores = [r["scores"][order(r)] for r in rows]
    outcomes = {k: [s[k][0] > 0 for s in scores] for k in methods}
    result = dict(
        n=len(rows),
        eligible={k: sum(r[k] for r in rows) for k in methods[1:]},
        correct={k: sum(v) for k, v in outcomes.items()},
        ties={k: sum(s[k][0] == 0 for s in scores) for k in methods},
        per_token={k: sum(s[k][1] > 0 for s in scores) for k in methods},
    )
    if detail:
        result["vs_base"] = {
            k: paired_hits(outcomes[k], outcomes["base"], [x["work"] for x in rows]) for k in methods[1:]
        }
    return result


def run(study):
    study.params.update(
        checkpoint=384,
        systems=SYSTEMS,
        orders=ORDERS,
        batch=8,
        draws=5000,
        coefficient=1,
        exchange="only aḥ/am",
        fallback="unmodified original margin",
        tie="miss",
    )
    original = frames(study)
    result = {}
    for system, raw in parent(study, "c5c", "order").items():
        if len(raw) != 46 or any(any(a[k] != b[k] for k in a) for a, b in zip(original, raw, strict=True)):
            raise ValueError("Expected 46 intact C5c events")
        rows = measure(study, system, raw)
        study.rows(system + "-controls", rows)
        slices = {
            "all": rows,
            "object_first": [r for r in rows if r["first"] == "O"],
            "subject_first": [r for r in rows if r["first"] == "S"],
            "unflagged": [r for r in rows if r["check"] == "ok"],
            "unflagged_object_first": [r for r in rows if r["check"] == "ok" and r["first"] == "O"],
            "no_k10": [r for r in rows if r["work"] != "K10vimkn_u"],
            "eligible": [r for r in rows if r["exchange"]],
            "eligible_object_first": [r for r in rows if r["exchange"] and r["first"] == "O"],
        }
        by_order = {k: summarize(rows, k) for k in (*ORDERS, "front")}
        events = [
            {
                "row": int(r["id"].split(":")[-1]),
                "order": r["observed"],
                "work": r["work"],
                "eligible": r["exchange"],
                "check": r["check"],
                **{k: int(r["scores"][r["observed"]][k][0] > 0) for k in ("base", "stripped", "exchange")},
            }
            for r in rows
        ]
        result[system] = {
            "slices": {k: summarize(v, detail=True) for k, v in slices.items() if v},
            "orders": by_order,
            "events": events,
        }
        full = result[system]["slices"]["all"]
        h = full["correct"]
        study.log(
            {f"{system}_{k}": v / len(rows) for k, v in h.items()},
            f"{system.upper()}, наблюдаемый порядок. Из 46 правильных выборов было {h['base']}, "
            f"после вычитания оценки входа без окончаний {h['stripped']}, "
            f"после обмена окончаниями {h['exchange']}. "
            f"Обмен применим в {full['eligible']['exchange']} случаях, для остальных сохранён исходный выбор.",
        )
    return result
