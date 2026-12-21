"""C4d. Match B0, E1, E2 and the held-out cascade, then check lexical and content signals."""

from itertools import chain

import numpy as np
from sacrebleu.metrics import CHRF

from ..config import file_sha256, read_json, read_jsonl
from .annotations import PANELS
from .common import SEED, SOURCES, gita, groups, interval
from .content import compare, embeddings
from .ensemble import review_sheet
from .entities import key_text
from .orders import ORDER, corpus_scores
from .postprocess import collapse
from .routing import paired_work_chrf, score, statistics
from .scripts import script_sample

PAIRS = (
    ("e1_blocked", "cpu_collapse"),
    ("e1_blocked", "cpu_greedy"),
    ("e1_blocked", "ordered"),
    ("e1_blocked", "b0_blocked"),
    ("e2_blocked", "e1_blocked"),
    ("e1_blocked", "e1"),
    ("ordered", "e1"),
)


def artifact(study, code, name):
    """Check that the parent used the same locked corpus and validation IDs."""
    path = study.base / code / (name + ".jsonl")
    if not path.is_file():
        raise FileNotFoundError(f"Run {code} first in the same work directory")
    record = read_json(path.with_name("measurement.json"))
    if record["sources_sha256"] != file_sha256(SOURCES) or any(
        record["inputs"][k] != study.inputs[k] for k in ("corpus", "links_validation", "validation_ids")
    ):
        raise ValueError(f"{code}: corpus or input versions differ")
    study.inputs[code + "/" + path.name] = file_sha256(path)
    return list(read_jsonl(path))


def check_pairs(records, rows):
    for a, b in zip(records, rows, strict=True):
        if (a["id"], a["source"], a["reference"], a["work"]) != (b["id"], b["deva"], b["en"], b["work"]):
            raise ValueError("ID, source, reference or work does not match")


def assigned(study, rows):
    choices = artifact(study, "c3e", "choices")
    files = [study.predictions(s, step) for s, step in ORDER]
    selected = []
    for i, (row, item) in enumerate(zip(rows, choices, strict=True)):
        if (item["id"], item["work"]) != (row["id"], row["work"]) or not 0 <= item["joint"] < len(files):
            raise ValueError("Invalid held-out choice")
        selected.append(collapse(files[item["joint"]][i]))
    return {"e1": files[0], "ordered": selected}


def mentions(study, rows):
    entities = artifact(study, "c6b", "validation-entities")
    names = []
    for row, item in zip(rows, entities, strict=True):
        if item["id"] != row["id"] or any(
            row["en"][m["start"] : m["end"]] != m["text"] for m in item["mentions"]
        ):
            raise ValueError("Mismatched English entity span")
        names.append(
            sorted({key_text(m["text"], True) for m in item["mentions"] if m["type"] == "PER"} - {""})
        )
    return names


def pilot_effect(systems, rows):
    """Bootstrap the difference of improvements on the very same 360 input IDs."""
    refs = [r["en"] for r in rows]
    labels = [r["work"] for r in rows]
    works = groups(labels)
    draws = np.random.default_rng(SEED).integers(len(works), size=(2000, len(works)))
    gains, samples = {}, {}
    for model, records in systems.items():
        check_pairs(records, rows)
        values, estimates = [], []
        for hyps in (
            [collapse(r["greedy"]["prediction"]) for r in records],
            [r["blocked"]["prediction"] for r in records],
        ):
            stats = statistics(hyps, refs)
            grouped = np.stack([stats[idx].sum(0) for idx in works.values()])
            values.append(score(stats))
            estimates.append(corpus_scores(grouped[draws].sum(1)))
        gains[model] = values[1] - values[0]
        samples[model] = estimates[1] - estimates[0]
    return {
        "n": len(rows),
        "gains": gains,
        **{
            a + "_minus_" + b: {"delta": gains[a] - gains[b], "ci95": interval(samples[a] - samples[b])}
            for a, b in (("e1", "b0"), ("e2", "e1"))
        },
    }


def generation(study, rows):
    pilot = list(script_sample(study))
    ids = {r["id"] for r in pilot}
    remainder = [r for r in rows if r["id"] not in ids]
    trials, systems = {}, {}
    for model, code in (("b0", "c3f"), ("e1", "c3d"), ("e2", "c3g")):
        settings = read_json(study.base / code / "measurement.json")["params"]
        expected = {
            "checkpoint": "base" if model == "b0" else model + "-0384",
            "device": "cpu",
            "batch": 24,
            "no_repeat_ngram_size": 3,
            "model": study.config["model"],
            "dtype": "float16",
            "max_new_tokens": 256,
        }
        if any(settings[k] != value for k, value in expected.items()):
            raise ValueError(f"{code}: incompatible generation conditions")
        first = trials[model] = artifact(study, code, "pilot")
        rest = artifact(study, code, "remainder")
        check_pairs(first, pilot)
        check_pairs(rest, remainder)
        all_rows = {r["id"]: r for r in first + rest}
        systems[model + "_blocked"] = [all_rows[r["id"]]["blocked"]["prediction"] for r in rows]
        if model == "e1":
            systems["cpu_greedy"] = [all_rows[r["id"]]["greedy"]["prediction"] for r in rows]
            systems["cpu_collapse"] = list(map(collapse, systems["cpu_greedy"]))
    return systems, pilot_effect(trials, pilot)


def matched(texts, refs, labels, pairs, *, wins=False):
    """Compare chrF2 on identical subsets using the indicated resampling unit."""
    keys = sorted({name for pair in pairs for name in pair})
    tables = {k: statistics(texts[k], refs) for k in keys}
    deltas = {}
    metric = CHRF()
    for a, b in pairs:
        delta = paired_work_chrf(tables[b], tables[a], labels)
        if wins:
            diff = np.array(
                [
                    metric._compute_score_from_stats(left).score
                    - metric._compute_score_from_stats(right).score
                    for left, right in zip(tables[a], tables[b], strict=True)
                ]
            )
            delta.update(wins=int((diff > 1e-10).sum()), losses=int((diff < -1e-10).sum()))
        deltas[a + "_minus_" + b] = delta
    return {"n": len(refs), "chrf": {k: score(t) for k, t in tables.items()}, "deltas": deltas}


def controls(study, texts, rows):
    overlap = artifact(study, "c8", "overlaps")
    if any(rows[x["validation"]]["work"] != x["val_work"] for x in overlap):
        raise ValueError("Unexpected overlap IDs")
    remove = {x["validation"] for x in overlap if x["sim"] >= 0.8}
    if len(remove) != 192:
        raise ValueError("Unexpected number of C8 exclusions")
    subset = [r for r in rows if r["i"] not in remove]

    def extract(entries):
        return {k: [values[r["i"]] for r in entries] for k, values in texts.items()}

    restricted = matched(extract(subset), [r["en"] for r in subset], [r["work"] for r in subset], PAIRS)
    readings = gita(study)
    alternatives = extract(readings)
    verses = [r["id"] for r in readings]
    pairs = (("e1_blocked", "cpu_collapse"), ("e1_blocked", "ordered"))
    gita_results = {
        version: matched(alternatives, [r["versions"][version] for r in readings], verses, pairs)
        for version in readings[0]["versions"]
    }
    return {"without_overlap": restricted, "gita": gita_results}


def run(study):
    study.params.update(
        threads=2,
        draws=2000,
        ner="C6b, English reference mentions",
        pairs=PAIRS,
        cosine="uncentered, query prefix on both sides, blank answers included",
        cutoff=0.8,
        ordered="C3e joint out-of-work index",
        pilot="C1 sample",
    )
    rows = study.validation
    works = np.array([r["work"] for r in rows])
    refs = [r["en"] for r in rows]
    names = mentions(study, rows)
    translations = assigned(study, rows)
    generated, effects = generation(study, rows)
    translations.update(generated)
    vectors, counts = embeddings(study, chain(refs, *translations.values()))
    report, signals = compare(translations, refs, names, works, vectors, pairs=PAIRS)
    report["embedding_inputs"] = counts
    report["pilot"] = effects
    report["full"] = matched(translations, refs, works, PAIRS, wins=True)
    for k, item in report["full"]["deltas"].items():
        if abs(report["comparisons"][k]["chrf"]["delta"] - item["delta"]) > 1e-9:
            raise ValueError("Score mismatch between matched and full comparison")
    report.update(controls(study, translations, rows))
    panel = {k: v for k, v in translations.items() if k in PANELS["c4d"]}
    report["blind"] = review_sheet(study, rows, groups(works.tolist()), panel)
    study.rows("signals", ({"id": r["id"], **info} for r, info in zip(rows, signals, strict=True)))
    for k, v in report["systems"].items():
        for metric in ("chrf", "chrfpp", "bleu"):
            study.metrics[k + "_" + metric] = v[metric]
    for k in ("e1_blocked_minus_ordered", "e1_blocked_minus_b0_blocked", "e2_blocked_minus_e1_blocked"):
        result = report["comparisons"][k]
        study.notes.append(
            f"{k}, {len(rows)} строк. Разница chrF2 {result['chrf']['delta']:+.4f}, "
            f"chrF++ {result['chrfpp']['delta']:+.4f}, BLEU {result['bleu']['delta']:+.4f}, "
            f"косинус E5 {result['e5']['delta']:+.5f}."
        )
    return report
