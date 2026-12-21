"""C1. Matched script and segmentation interventions at inference time."""

from collections import defaultdict
import random

from ..corpus import model_source, normalize
from ..experiments.scores import paired_chrf
from ..config import fingerprint
from .common import SEED, ascii_text, chrf, gita, groups, mitra_items
from .inference import generate, load_nllb


def samples(study):
    rng = random.Random(SEED)
    by_work = defaultdict(list)
    for row in study.validation:
        if row["script"] == "iast":
            by_work[row["work"]].append(row)
    for work in sorted(by_work):
        for row in rng.sample(by_work[work], 30):
            yield "script", row, {"deva": row["deva"], "iast": row["sa"], "ascii": ascii_text(row["sa"])}
    for row in gita(study):
        yield "gita", row, {"joined": row["continuous"], "split": row["deva"]}
    for x in mitra_items(study):
        if not x["eligible"]:
            continue
        segmented = " ".join(tok["unsandhied"].rstrip("-") for tok in x["tokens"])
        row = {"id": x["corpus_id"], "work": x["file"], "en": normalize(x["english"])}
        yield "mitra", row, {"raw": model_source(x["sanskrit"])[0], "split": model_source(segmented)[0]}


def run(study):
    datasets = list(samples(study))
    study.params.update({"checkpoint": "e1-0384", "batch": 8, "max_new_tokens": 256, "per_file": 30})
    model, tokenizer = load_nllb(study, "e1")
    inputs = [text for _, _, variants in datasets for text in variants.values()]
    answers = iter(generate(study, "e1", inputs, model, tokenizer))
    del model, tokenizer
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
    out = {}
    for name, rows in records.items():
        study.rows(name, rows)
        refs = [row["en"] for row in rows]
        grouped = groups([r["work"] for r in rows])
        baseline = None
        stats = {"n": len(rows), "ids": fingerprint([r["id"] for r in rows]), "systems": {}}
        for key in rows[0]["outputs"]:
            results = [r["outputs"][key] for r in rows]
            hyps = [r["prediction"] for r in results]
            system = {
                "chrf": chrf(hyps, refs),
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
                system["changed"] = sum(a != b for a, b in zip(baseline, hyps, strict=True))
            else:
                baseline = hyps
            stats["systems"][key] = system
            study.metrics[f"{name}_{key}_chrf"] = system["chrf"]
        out[name] = stats
        line = ", ".join(f"{key} {s['chrf']:.4f}" for key, s in stats["systems"].items())
        study.notes.append(f"{name}, {len(rows)} строк. Corpus chrF2 — {line}.")
    return out
