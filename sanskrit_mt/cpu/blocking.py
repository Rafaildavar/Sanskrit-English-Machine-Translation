"""C3d. Compare unmodified and trigram-blocked decoding with identical CPU batches."""

import gc
import re

import numpy as np
from sacrebleu.metrics import CHRF, BLEU

from ..config import fingerprint
from .common import groups
from .inference import generate, prepare_nllb
from .postprocess import collapse, repetition
from .routing import components, paired_work_chrf, score, statistics
from .scripts import script_sample

NEGATIVE = re.compile(
    r"\b(?:not|no|never|neither|nor|nothing|cannot|without|nobody|none|nowhere)\b|n['’]t\b", re.I
)


def paired_outputs(study, rows, get_model, tok, archive):
    texts = [r["deva"] for r in rows]
    batch = study.params["batch"]
    print(f"Greedy on {len(rows)} rows", flush=True)
    a = generate(study, "e1", texts, get_model, tok, batch_size=batch)
    print(f"Trigram blocking on {len(rows)} rows", flush=True)
    b = generate(study, "e1", texts, get_model, tok, block=3, batch_size=batch)
    records = []
    for row, left, right in zip(rows, a, b, strict=True):
        if left["input_tokens"] != right["input_tokens"] or not all(
            o["logits_checked"] for o in (left, right)
        ):
            raise ValueError("Check batch pairing or floating-point diagnostics")
        records.append(
            {
                "id": row["id"],
                "work": row["work"],
                "reference": row["en"],
                "source": row["deva"],
                "greedy": left,
                "blocked": right,
                "archived": archive[row["i"]],
            }
        )
    return records


def metrics(records):
    refs = [r["reference"] for r in records]
    labels = [r["work"] for r in records]
    by_work = groups(labels)
    repeated = np.array([bool(t.strip()) and repetition(t) > 0 for t in refs])
    negative = np.array([bool(NEGATIVE.search(t)) for t in refs])
    raw = {k: [r[k]["prediction"] for r in records] for k in ("greedy", "blocked")}
    systems = {
        **raw,
        "archive": [r["archived"] for r in records],
        **{k + "_collapse": list(map(collapse, h)) for k, h in raw.items()},
    }
    tables = {k: statistics(h, refs) for k, h in systems.items()}
    out = {
        "n": len(records),
        "ids": fingerprint([r["id"] for r in records]),
        "unique_inputs": len({r["source"] for r in records}),
        "reference_word_trigram_repeats": int(repeated.sum()),
        "reference_negatives": int(negative.sum()),
        "truncated": sum(r["greedy"]["truncated"] for r in records),
        "same_as_archive": sum(a == b for a, b in zip(raw["greedy"], systems["archive"], strict=True)),
        "systems": {},
    }
    base = tables["greedy_collapse"]
    metric = CHRF()
    baseline = np.array([metric._compute_score_from_stats(x).score for x in base])
    for key, texts in systems.items():
        table = tables[key]
        diff = np.array([metric._compute_score_from_stats(x).score for x in table]) - baseline
        neg = np.array([bool(NEGATIVE.search(h)) for h in texts])
        stats = {
            "chrf": score(table),
            "overlap": components(table),
            "chrfpp": float(CHRF(word_order=2).corpus_score(texts, [refs]).score),
            "bleu": float(BLEU().corpus_score(texts, [refs]).score),
            "mean_repetition": float(np.mean(list(map(repetition, texts)))),
            "empty": sum(not h.strip() for h in texts),
            "vs_collapse": paired_work_chrf(base, table, labels),
            "vs_greedy": paired_work_chrf(tables["greedy"], table, labels),
            "wins_vs_collapse": int((diff > 1e-10).sum()),
            "losses_vs_collapse": int((diff < -1e-10).sum()),
            "negatives_when_reference_negative": int((neg & negative).sum()),
            "negatives_when_reference_positive_or_other": int((neg & ~negative).sum()),
            "work": {book: score(table[idx]) for book, idx in by_work.items()},
            "chrf_repeated_refs": score(table[repeated]) if repeated.any() else None,
            "chrf_other_refs": score(table[~repeated]) if (~repeated).any() else None,
        }
        if key in raw:
            answers = [r[key] for r in records]
            per_input = {r["source"]: r[key] for r in records}
            stats.update(
                capped=sum(x["capped"] for x in answers),
                generated_tokens=sum(x["generated"] for x in answers),
                median_tokens=float(np.median([x["generated"] for x in answers])),
                decode_seconds_unique_inputs=sum(x["batch_seconds_per_row"] for x in per_input.values()),
            )
        out["systems"][key] = stats
    return out


def run(study):
    study.params.update(
        {
            "checkpoint": "e1-0384",
            "batch": 24,
            "max_new_tokens": 256,
            "no_repeat_ngram_size": 3,
            "draws": 2000,
            "pilot_per_work": 30,
            "extend_if": "pilot blocked minus greedy_collapse > 0",
        }
    )
    archive = study.predictions("e1")
    pilot = list(script_sample(study))
    chosen = {r["id"] for r in pilot}
    remainder = [r for r in study.validation if r["id"] not in chosen]
    if len(chosen) != 360 or len(remainder) != 5227:
        raise ValueError("Unexpected C1 sample")
    get_model, tok = prepare_nllb(study, "e1")
    records = paired_outputs(study, pilot, get_model, tok, archive)
    study.rows("pilot", records)
    summary = {"pilot": metrics(records)}
    gain = summary["pilot"]["systems"]["blocked"]["vs_collapse"]["delta"]
    print(f"Pilot difference {gain:+.4f}", flush=True)
    if gain > 0:
        rest = paired_outputs(study, remainder, get_model, tok, archive)
        study.rows("remainder", rest)
        summary["remainder"] = metrics(rest)
        by_id = {r["id"]: r for r in records + rest}
        ordered = [by_id[r["id"]] for r in study.validation]
        summary["all"] = metrics(ordered)
        study.rows(
            "validation-predictions",
            ({"id": r["id"], "prediction": r["blocked"]["prediction"]} for r in ordered),
        )
    del get_model, tok
    gc.collect()
    for subset, data in summary.items():
        for key, stats in data["systems"].items():
            study.metrics[f"{subset}_{key}_chrf"] = stats["chrf"]
        blocked = data["systems"]["blocked"]
        c = data["systems"]["greedy_collapse"]
        study.notes.append(
            f"{subset}, {data['n']} строк. Greedy со свёрткой дал {c['chrf']:.4f}, "
            f"запрет повторных троек — {blocked['chrf']:.4f} chrF2. "
            f"Разница {blocked['vs_collapse']['delta']:+.4f}."
        )
    return summary
