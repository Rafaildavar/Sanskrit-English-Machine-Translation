"""C1. Matched script and segmentation interventions at inference time."""

from collections import Counter, defaultdict
import random
import gc

import numpy as np
from sacrebleu.metrics import CHRF
from scipy.stats import spearmanr

from ..corpus import model_source, normalize
from ..experiments.scores import paired_chrf
from ..config import fingerprint, read_json, write_json
from .common import SEED, ascii_text, chrf, gita, groups, mitra_items
from .inference import checked_decode, generate, prepare_nllb
from .postprocess import collapse, repetition
from .routing import paired_work_chrf, statistics


def script_sample(study):
    rng = random.Random(SEED)
    by_work = defaultdict(list)
    for row in study.validation:
        if row["script"] == "iast":
            by_work[row["work"]].append(row)
    for work in sorted(by_work):
        for row in rng.sample(by_work[work], 30):
            yield row


def samples(study):
    for row in script_sample(study):
        yield "script", row, {"deva": row["deva"], "iast": row["sa"], "ascii": ascii_text(row["sa"])}
    for row in gita(study):
        yield "gita", row, {"joined": row["continuous"], "split": row["deva"]}
    for x in mitra_items(study):
        if not x["eligible"]:
            continue
        segmented = " ".join(tok["unsandhied"].rstrip("-") for tok in x["tokens"])
        row = {"id": x["corpus_id"], "work": x["file"], "en": normalize(x["english"])}
        yield "mitra", row, {"raw": model_source(x["sanskrit"])[0], "split": model_source(segmented)[0]}


def precision_check(study, get_model, tokenizer, records):
    """Re-decode a stratified diagnostic sample at two arithmetic precisions."""
    import torch
    from ..nllb import generation_kwargs

    unique = {}
    for rows in records.values():
        for row in rows:
            for result in row["outputs"].values():
                unique[result["source"]] = result
    strata = defaultdict(list)
    for text, answer in unique.items():
        key = "empty" if not answer["prediction"].strip() else "limit" if answer["capped"] else "ordinary"
        strata[key].append(text)
    rng = random.Random(SEED)
    samples = {k: rng.sample(v, min(8, len(v))) for k, v in sorted(strata.items())}
    kwargs = generation_kwargs(study.config, tokenizer) | {"max_new_tokens": 256}
    signature = fingerprint([1, samples, study.params, study.inputs, torch.__version__, kwargs])
    out = study.base / ("precision-" + signature[:16] + ".json")
    if not out.exists():
        model = get_model()
        results = {k: {} for k in samples}
        for precision in ("float16", "float32"):
            if precision == "float32":
                # Cast the same merged weights. Only the arithmetic changes.
                model.float()
            with torch.inference_mode():
                for key, texts in samples.items():
                    x = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
                    seq = checked_decode(model, x, kwargs)
                    predictions = tokenizer.batch_decode(seq, skip_special_tokens=True)
                    results[key][precision] = [
                        {"prediction": hyp, "top_ids": Counter(ids[2:].tolist()).most_common(3)}
                        for hyp, ids in zip(predictions, seq, strict=True)
                    ]
                    print(f"Precision {precision} {key} {len(texts)}", flush=True)
        write_json(out, results)
    answers = read_json(out)
    study.rows(
        "numerics",
        (
            {"source": t, "group": k, **{prec: items[i] for prec, items in answers[k].items()}}
            for k, texts in samples.items()
            for i, t in enumerate(texts)
        ),
    )
    output = {}
    specials = set(tokenizer.all_special_ids) - {tokenizer.pad_token_id}
    for k, texts in samples.items():
        fp16, fp32 = ([x["prediction"] for x in answers[k][prec]] for prec in ("float16", "float32"))
        output[k] = {
            "n": len(texts),
            "pool": len(strata[k]),
            "same_as_main": sum(x == unique[t]["prediction"] for t, x in zip(texts, fp16, strict=True)),
            "same_across_precision": sum(x == y for x, y in zip(fp16, fp32, strict=True)),
            "empty_fp16": sum(not x.strip() for x in fp16),
            "empty_fp32": sum(not x.strip() for x in fp32),
            "finite_logits": True,
        }
        if k == "empty":
            # Only publish special-token names, never pieces of translations.
            for precision, rows in answers[k].items():
                output[k][precision + "_special_loops"] = dict(
                    Counter(
                        tokenizer.convert_ids_to_tokens(token)
                        for item in rows
                        for token, count in item["top_ids"]
                        if token in specials and count >= 128 and not item["prediction"].strip()
                    )
                )
    return output


def length_effect(rows, before, after):
    """Relate paired changes in source token counts to changes in sentence chrF2."""
    metric = CHRF()
    pairs = [(r["outputs"][before], r["outputs"][after]) for r in rows]
    tokens = np.array([b["input_tokens"] - a["input_tokens"] for a, b in pairs])
    delta = np.array(
        [
            metric.sentence_score(b["prediction"], [r["en"]]).score
            - metric.sentence_score(a["prediction"], [r["en"]]).score
            for r, (a, b) in zip(rows, pairs, strict=True)
        ]
    )

    def correlation(a, b):
        return float(spearmanr(a, b).statistic) if np.ptp(a) > 0 and np.ptp(b) > 0 else None

    result = {
        "shorter": int((tokens < 0).sum()),
        "longer": int((tokens > 0).sum()),
        "same_length": int((tokens == 0).sum()),
        "mean_token_delta": float(tokens.mean()),
        "spearman": correlation(tokens, delta),
    }
    if len(set(r["work"] for r in rows)) > 1:
        centered = tokens.astype(float)
        for indices in groups([r["work"] for r in rows]).values():
            centered[indices] -= centered[indices].mean()
            delta[indices] -= delta[indices].mean()
        result["spearman_after_work_demeaning"] = correlation(centered, delta)
    return result


def run(study):
    datasets = list(samples(study))
    study.params.update({"checkpoint": "e1-0384", "batch": 8, "max_new_tokens": 256, "per_file": 30})
    get_model, tokenizer = prepare_nllb(study, "e1")
    inputs = [text for _, _, variants in datasets for text in variants.values()]
    answers = iter(generate(study, "e1", inputs, get_model, tokenizer))
    records = defaultdict(list)
    for name, row, variants in datasets:
        records[name].append(
            {
                "id": row["id"],
                "work": row["work"],
                "en": row["en"],
                "outputs": {k: {"source": v, **next(answers)} for k, v in variants.items()},
            }
        )
    out = {"precision": precision_check(study, get_model, tokenizer, records)}
    del get_model, tokenizer
    gc.collect()
    study.params.update({"draws": 2000, "precision_check": "8 per available stratum, upcast merged weights"})
    archive = study.predictions("e1")
    original_by_id = {r["id"]: archive[i] for i, r in enumerate(study.validation)}
    for name, rows in records.items():
        study.rows(name, rows)
        refs = [row["en"] for row in rows]
        grouped = groups([r["work"] for r in rows])
        baseline = None
        stats = {"n": len(rows), "ids": fingerprint([r["id"] for r in rows]), "systems": {}}
        usable = [
            i
            for i, r in enumerate(rows)
            if all(
                v["prediction"].strip() and not v["truncated"] and not v["capped"]
                for v in r["outputs"].values()
            )
        ]
        stats["joint_uncapped_n"] = len(usable)
        first = next(iter(rows[0]["outputs"]))
        labels = [r["work"] for r in rows]
        for key in rows[0]["outputs"]:
            results = [r["outputs"][key] for r in rows]
            hyps = [r["prediction"] for r in results]
            system = {
                "chrf": chrf(hyps, refs),
                "chrf_after_collapse": chrf([collapse(h) for h in hyps], refs),
                "joint_uncapped_chrf": chrf([hyps[i] for i in usable], [refs[i] for i in usable])
                if usable
                else None,
                "empty": sum(not h.strip() for h in hyps),
                "mean_repetition": sum(map(repetition, hyps)) / len(rows),
                "capped": sum(x["capped"] for x in results),
                "truncated": sum(x["truncated"] for x in results),
                "avg_input_tokens": sum(x["input_tokens"] for x in results) / len(rows),
                "avg_generated": sum(x["generated"] for x in results) / len(rows),
                "work": {
                    w: chrf([hyps[i] for i in idx], [refs[i] for i in idx]) for w, idx in grouped.items()
                },
            }
            if baseline is not None:
                system["paired"] = paired_chrf(baseline, hyps, refs)
                system["paired_work"] = paired_work_chrf(
                    statistics(baseline, refs), statistics(hyps, refs), labels
                )
                system["length_effect"] = length_effect(rows, first, key)
                system["changed"] = sum(a != b for a, b in zip(baseline, hyps, strict=True))
                changed = [
                    i
                    for i, r in enumerate(rows)
                    if r["outputs"][first]["source"] != r["outputs"][key]["source"]
                ]
                system["sources_changed"] = len(changed)
                if 0 < len(changed) < len(rows):
                    system["changed_sources_only"] = paired_chrf(
                        *([seq[i] for i in changed] for seq in (baseline, hyps, refs))
                    )
            else:
                baseline = hyps
                if name == "script":
                    archived = [original_by_id[r["id"]] for r in rows]
                    stats["kaggle_control"] = {
                        "same_sentences": sum(x == y for x, y in zip(archived, hyps, strict=True)),
                        "paired": paired_chrf(archived, hyps, refs),
                        "paired_work": paired_work_chrf(
                            statistics(archived, refs), statistics(hyps, refs), labels
                        ),
                    }
            stats["systems"][key] = system
            study.metrics[f"{name}_{key}_chrf"] = system["chrf"]
        if name == "script":
            roman, plain = ([r["outputs"][k]["prediction"] for r in rows] for k in ("iast", "ascii"))
            stats["ascii_minus_iast"] = {
                "paired": paired_chrf(roman, plain, refs),
                "paired_work": paired_work_chrf(statistics(roman, refs), statistics(plain, refs), labels),
                "length_effect": length_effect(rows, "iast", "ascii"),
            }
        out[name] = stats
        line = ", ".join(f"{key} {s['chrf']:.4f}" for key, s in stats["systems"].items())
        study.notes.append(f"{name}, {len(rows)} строк. Corpus chrF2 — {line}.")
    return out
