"""C3f and C3g. Matched B0 and E2 pilots, then constrained generation on all validation IDs."""

import gc

import numpy as np
from sacrebleu.metrics import CHRF

from ..config import fingerprint
from .common import groups
from .inference import generate, prepare_nllb
from .postprocess import collapse, repetition
from .routing import components, paired_work_chrf, score, statistics
from .scripts import script_sample


def predictions(study, model, batch, get_model, tok, *, pilot):
    texts = [row["deva"] for row in batch]
    outputs = {}
    conditions = {"greedy": 0, "blocked": 3} if pilot else {"blocked": 3}
    for key, block in conditions.items():
        print(f"{model} {key} on {len(batch)} rows", flush=True)
        outputs[key] = generate(
            study, model, texts, get_model, tok, block=block, batch_size=study.params["batch"]
        )
    result = []
    for i, row in enumerate(batch):
        answers = {k: v[i] for k, v in outputs.items()}
        if len({a["input_tokens"] for a in answers.values()}) != 1 or not all(
            a["logits_checked"] for a in answers.values()
        ):
            raise ValueError("Check input length and numerical consistency")
        result.append(
            {"id": row["id"], "work": row["work"], "reference": row["en"], "source": texts[i], **answers}
        )
    return result


def summarize(records, archive=None):
    labels = [r["work"] for r in records]
    books = groups(labels)
    refs = [r["reference"] for r in records]
    texts = {"blocked": [r["blocked"]["prediction"] for r in records]}
    if all("greedy" in r for r in records):
        texts["greedy"] = [r["greedy"]["prediction"] for r in records]
        texts["greedy_collapse"] = list(map(collapse, texts["greedy"]))
    if archive is not None:
        texts["archive"] = [archive[r["id"]] for r in records]
    tables = {k: statistics(t, refs) for k, t in texts.items()}
    systems, deltas = {}, {}
    chrf = CHRF()

    def sentence(table):
        return np.array([chrf._compute_score_from_stats(row).score for row in table])

    blocked = sentence(tables["blocked"])
    for key, table in tables.items():
        data = {
            "chrf": score(table),
            "overlap": components(table),
            "work": {w: score(table[idx]) for w, idx in books.items()},
            "empty": sum(not t.strip() for t in texts[key]),
            "mean_repetition": float(np.mean(list(map(repetition, texts[key])))),
        }
        if key in ("greedy", "blocked"):
            unique = {r["source"]: r[key] for r in records}
            data.update(
                capped=sum(r[key]["capped"] for r in records),
                generated_tokens=sum(r[key]["generated"] for r in records),
                decode_seconds_unique_inputs=sum(a["batch_seconds_per_row"] for a in unique.values()),
            )
        if key != "blocked":
            diff = blocked - sentence(table)
            deltas[key] = {
                **paired_work_chrf(table, tables["blocked"], labels),
                "wins": int(np.sum(diff > 1e-10)),
                "losses": int(np.sum(diff < -1e-10)),
                "equal_predictions": sum(a == b for a, b in zip(texts["blocked"], texts[key], strict=True)),
            }
        systems[key] = data
    return {
        "n": len(records),
        "ids": fingerprint([r["id"] for r in records]),
        "unique_inputs": len({r["source"] for r in records}),
        "truncated": sum(r["blocked"]["truncated"] for r in records),
        "systems": systems,
        "blocked_minus": deltas,
    }


def run(study):
    model = {"c3f": "b0", "c3g": "e2"}[study.code]
    study.params.update(
        checkpoint="base" if model == "b0" else "e2-0384",
        batch=24,
        max_new_tokens=256,
        no_repeat_ngram_size=3,
        pilot_per_work=30,
        remainder="blocked only",
        draws=2000,
    )
    pilot = list(script_sample(study))
    chosen = {r["id"] for r in pilot}
    remainder = [r for r in study.validation if r["id"] not in chosen]
    if len(chosen) != 360 or len(remainder) != 5227:
        raise ValueError("Unexpected C1 sample")
    archive = None
    if model == "e2":
        archive = {r["id"]: t for r, t in zip(study.validation, study.predictions("e2"), strict=True)}
    get_model, tok = prepare_nllb(study, model)
    first = predictions(study, model, pilot, get_model, tok, pilot=True)
    study.rows("pilot", first)
    report = {"pilot": summarize(first, archive)}
    print("Blocked minus collapse", report["pilot"]["blocked_minus"]["greedy_collapse"]["delta"], flush=True)
    rest = predictions(study, model, remainder, get_model, tok, pilot=False)
    study.rows("remainder", rest)
    del get_model, tok
    gc.collect()
    by_id = {r["id"]: r for r in first + rest}
    complete = [by_id[r["id"]] for r in study.validation]
    study.rows(
        "validation-predictions",
        ({"id": r["id"], "prediction": r["blocked"]["prediction"]} for r in complete),
    )
    report.update(remainder=summarize(rest, archive), all=summarize(complete, archive))
    for subset, result in report.items():
        for key, x in result["systems"].items():
            study.metrics[subset + "_" + key + "_chrf"] = x["chrf"]
    main = report["pilot"]["blocked_minus"]["greedy_collapse"]
    full = report["all"]["systems"]["blocked"]
    study.notes.append(
        f"{model.upper()}, 360 строк. Запрет повторных троек против обычной генерации со свёрткой "
        f"{main['delta']:+.4f} chrF2. На всём validation с запретом получили {full['chrf']:.4f} chrF2. "
        f"Без EOS осталось {full['capped']} ответов из {len(complete)}. "
        "Обычная генерация на этой машине ограничена пилотом."
    )
    return report
