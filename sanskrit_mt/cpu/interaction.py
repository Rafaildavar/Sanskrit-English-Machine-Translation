"""C1d. Complete a paired script × trigram blocking × unknown suppression experiment."""

import gc

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

from ..config import file_sha256, fingerprint, read_json, read_jsonl
from .common import SEED, SOURCES, groups, interval
from .inference import generate, prepare_nllb
from .orders import corpus_scores
from .postprocess import repetition
from .routing import score, statistics
from .scripts import script_sample

SCRIPT = {"deva": "deva", "iast": "sa"}
CONDITIONS = ("greedy", "suppress", "block", "both")
SHARED = (
    "device",
    "seed",
    "data",
    "checkpoint",
    "batch",
    "max_new_tokens",
    "no_repeat_ngram_size",
    "model",
    "dtype",
    "threads",
    "e1_run",
)


def inputs(study, rows):
    """Reuse only paired controls from the two validated parent studies."""
    results = {}
    common = dict(study.inputs)
    for code, name, script in (("c1c", "paired-outputs", "iast"), ("c3d", "pilot", "deva")):
        path = study.base / code / (name + ".jsonl")
        manifest = path.with_name("measurement.json")
        if not path.exists() or not manifest.exists():
            raise FileNotFoundError(f"Run {code} first in the same work directory")
        data = read_json(manifest)
        params = data["params"]
        if (
            any(params[k] != study.params[k] for k in SHARED)
            or any(data["inputs"][k] != v for k, v in common.items())
            or data["sources_sha256"] != file_sha256(SOURCES)
            or (code == "c1c" and params["unknown_id"] != study.params["unknown_id"])
        ):
            raise ValueError(f"{code}: model, data or decoding settings do not match")
        study.inputs[code + "/" + path.name] = file_sha256(path)
        records = list(read_jsonl(path))
        for r, parent in zip(rows, records, strict=True):
            target = (r["id"], r["work"], r[SCRIPT[script]], r["en"])
            if tuple(parent[k] for k in ("id", "work", "source", "reference")) != target:
                raise ValueError(f"{code}: mismatched inputs")
        results[script] = {
            "greedy": [r["greedy"] for r in records],
            "block": [r["block" if code == "c1c" else "blocked"] for r in records],
        }
        if code == "c1c":
            results[script]["suppress"] = [r["suppress"] for r in records]
    return results


def complete(study, rows):
    get_model, tok = prepare_nllb(study, "e1")
    study.params["unknown_id"] = tok.unk_token_id
    outputs = inputs(study, rows)
    for script, key in SCRIPT.items():
        texts = [r[key] for r in rows]
        lengths = [len(seq) for seq in tok(texts, verbose=False).input_ids]
        for condition in CONDITIONS:
            if condition not in outputs[script]:
                print(f"{script} {condition}", flush=True)
                outputs[script][condition] = generate(
                    study,
                    "e1",
                    texts,
                    get_model,
                    tok,
                    batch_size=study.params["batch"],
                    block=study.params["no_repeat_ngram_size"] if condition == "both" else 0,
                    suppress_unk=True,
                )
            for n, result in zip(lengths, outputs[script][condition], strict=True):
                if result["input_tokens"] != n or not result["logits_checked"] or result["truncated"]:
                    raise ValueError("Check input token counts or raw logits")
                if condition in ("suppress", "both") and result["unknown_tokens"]:
                    raise ValueError("Suppression failed")
    del get_model, tok
    gc.collect()
    return outputs


def summarize(rows, outputs):
    """Use one work resample for all eight corpus statistics and their contrasts."""
    works = groups([r["work"] for r in rows])
    refs = [r["en"] for r in rows]
    sample = np.random.default_rng(SEED).integers(len(works), size=(2000, len(works)))
    cells, estimates = {}, {}
    for script in SCRIPT:
        for condition in CONDITIONS:
            key = script + "_" + condition
            results = outputs[script][condition]
            texts = [r["prediction"] for r in results]
            table = statistics(texts, refs)
            by_work = np.stack([table[ids].sum(axis=0) for ids in works.values()])
            estimates[key] = corpus_scores(by_work[sample].sum(axis=1))
            cells[key] = {
                "chrf": score(table),
                "chrfpp": float(CHRF(word_order=2).corpus_score(texts, [refs]).score),
                "bleu": float(BLEU().corpus_score(texts, [refs]).score),
                "capped": sum(x["capped"] for x in results),
                "empty": sum(not t.strip() for t in texts),
                "has_unknown": sum(x["unknown_tokens"] > 0 for x in results),
                "mean_repetition": float(np.mean([repetition(text) for text in texts])),
                "work": dict(zip(works, corpus_scores(by_work).tolist(), strict=True)),
            }

    def contrast(*terms):
        value = sum(sign * cells[key]["chrf"] for sign, key in terms)
        dist = sum(sign * estimates[key] for sign, key in terms)
        book = {w: sum(sign * cells[key]["work"][w] for sign, key in terms) for w in works}
        return {
            "delta": value,
            "ci95": interval(dist),
            "work": book,
            "positive": sum(v > 1e-10 for v in book.values()),
            "negative": sum(v < -1e-10 for v in book.values()),
            **{metric: sum(sign * cells[k][metric] for sign, k in terms) for metric in ("chrfpp", "bleu")},
        }

    def gap(condition):
        return [(1, "deva_" + condition), (-1, "iast_" + condition)]

    def difference(script, a, b):
        return [(1, script + "_" + a), (-1, script + "_" + b)]

    def invert(terms):
        return [(-sign, key) for sign, key in terms]

    interactions = {
        "gap_shrinkage": contrast(*gap("greedy"), *invert(gap("block"))),
        "extra_suppression_iast_minus_deva": contrast(
            *difference("iast", "both", "block"), *invert(difference("deva", "both", "block"))
        ),
    }
    for script in SCRIPT:
        for a, b in (("block", "greedy"), ("both", "block"), ("suppress", "greedy")):
            interactions[f"{script}_{a}_minus_{b}"] = contrast(*difference(script, a, b))
    return {
        "n": len(rows),
        "ids": fingerprint([r["id"] for r in rows]),
        "cells": cells,
        "gaps": {key: contrast(*gap(key)) for key in CONDITIONS},
        "effects": interactions,
    }


def run(study):
    study.params.update(
        checkpoint="e1-0384",
        batch=24,
        max_new_tokens=256,
        no_repeat_ngram_size=3,
        draws=2000,
        scripts=list(SCRIPT),
        conditions=CONDITIONS,
        reuse={"c1c": ["iast_greedy", "iast_block", "iast_suppress"], "c3d": ["deva_greedy", "deva_block"]},
    )
    rows = list(script_sample(study))
    outputs = complete(study, rows)
    report = summarize(rows, outputs)
    study.rows(
        "additional",
        (
            {
                "id": row["id"],
                "work": row["work"],
                "iast_both": outputs["iast"]["both"][i],
                "deva_suppress": outputs["deva"]["suppress"][i],
                "deva_both": outputs["deva"]["both"][i],
            }
            for i, row in enumerate(rows)
        ),
    )
    for k, result in report["cells"].items():
        study.metrics[k + "_chrf"] = result["chrf"]
    gaps = report["gaps"]
    study.metrics["gap_shrinkage"] = report["effects"]["gap_shrinkage"]["delta"]
    study.notes.append(
        f"На {len(rows)} ID разрыв между деванагари и IAST составил {gaps['greedy']['delta']:+.4f} chrF2 "
        f"при обычном greedy, {gaps['block']['delta']:+.4f} при запрете повторных троек "
        f"и {gaps['both']['delta']:+.4f} при двух ограничениях."
    )
    return report
