"""C5. Case/order contrasts, natural event probes and independent greedy generation."""

from collections import Counter
import csv
import gc
from itertools import batched, combinations
import random
import re

import numpy as np

from ..config import PROJECT, file_sha256, fingerprint, read_json, write_json
from ..corpus import model_source
from .common import SEED, ascii_text, chrf, groups, paired_mean
from .inference import generate, load_nllb

FRAMES = PROJECT / "configs" / "cpu-role-frames.tsv"
NOUNS = {
    "names": [
        ("rāma", "Rama"),
        ("kṛṣṇa", "Krishna"),
        ("arjuna", "Arjuna"),
        ("bhīma", "Bhima"),
        ("śiva", "Shiva"),
        ("nala", "Nala"),
    ],
    "common": [
        ("guru", "the teacher"),
        ("bhikṣu", "the monk"),
        ("kavi", "the poet"),
        ("śiṣya", "the student"),
        ("muni", "the sage"),
        ("bāla", "the boy"),
    ],
    "new_names": [
        ("gopāla", "Gopala"),
        ("mādhava", "Madhava"),
        ("rāghava", "Raghava"),
        ("govinda", "Govinda"),
        ("karṇa", "Karna"),
        ("rudra", "Rudra"),
    ],
    "new_common": [
        ("vaidya", "the doctor"),
        ("nṛpa", "the king"),
        ("putra", "the son"),
        ("sevaka", "the servant"),
        ("nara", "the man"),
        ("dūta", "the messenger"),
    ],
}
VERBS = [("paśyati", "sees"), ("rakṣati", "protects"), ("smarati", "remembers"), ("vandate", "greets")]
HELD = [("pṛcchati", "asks"), ("anugacchati", "follows")]
SYSTEMS = ("b0", "e1", "e2")


def event(identifier, kind, pair, agent, patient, verb, a, b, v, **extra):
    def english(first, last):
        return f"{first[0].upper() + first[1:]} {v} {last}."

    return {
        "id": identifier,
        "kind": kind,
        "pair": pair,
        "verb": verb,
        "a": a,
        "b": b,
        "sov": f"{agent} {patient} {verb}",
        "osv": f"{patient} {agent} {verb}",
        "right": english(a, b),
        "wrong": english(b, a),
        **extra,
    }


def templates():
    for kind, nouns in NOUNS.items():
        for (x, a), (y, b) in combinations(nouns, 2):
            pair = f"{kind}:{x}-{y}"
            for verb, v in HELD if kind.startswith("new") else VERBS:
                for i, (s, o, first, last) in enumerate([(x, y, a, b), (y, x, b, a)]):
                    yield event(
                        f"{pair}:{verb}:{i}",
                        kind,
                        pair,
                        s + "ḥ",
                        o + "m",
                        verb,
                        first,
                        last,
                        v,
                        bare=f"{s} {o} {verb}",
                        bare_osv=f"{o} {s} {verb}",
                    )


def natural(study):
    study.inputs[FRAMES.name] = file_sha256(FRAMES)
    with FRAMES.open(encoding="utf-8") as file:
        for record in csv.DictReader(file, delimiter="\t"):
            row = study.validation[int(record["index"])]
            yield event(
                row["id"],
                "natural",
                row["id"],
                record["agent"],
                record["patient"],
                record["verb"],
                record["agent_en"],
                record["patient_en"],
                record["verb_en"],
                original=row["sa"],
                work=row["work"],
                first=record["first"],
            )


def test_set(study):
    rows = list(templates()) + list(natural(study))
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate event")
    return rows


def log_probabilities(model, tok, pairs, batch_size=8):
    """Sum teacher-forced log probabilities from first English token to EOS."""
    import torch

    out = []
    with torch.inference_mode():
        for batch in batched(pairs, batch_size):
            src, tgt = zip(*batch, strict=True)
            x = tok(list(src), padding=True, return_tensors="pt", truncation=False)
            y = tok(text_target=list(tgt), padding=True, return_tensors="pt")
            if (
                x.input_ids.shape[1] > 256
                or not y.input_ids[:, 0].eq(tok.convert_tokens_to_ids("eng_Latn")).all()
            ):
                raise ValueError("Check sequence length and language tag")
            decoder = y.input_ids.roll(1, dims=1)
            decoder[:, 0] = model.config.decoder_start_token_id
            logits = model(**x, decoder_input_ids=decoder, use_cache=False).logits
            keep = y.attention_mask.bool()
            keep[:, 0] = False  # the language tag is forced for both English alternatives
            scores = torch.zeros_like(y.input_ids, dtype=torch.float32)
            for i in range(1, scores.size(1)):
                step = logits[:, i].float()
                scores[:, i] = step.gather(1, y.input_ids[:, i : i + 1]).squeeze(1) - step.logsumexp(1)
            totals = scores.masked_fill(~keep, 0).sum(1)
            if not torch.isfinite(totals).all():
                raise FloatingPointError("Non-finite sequence probabilities")
            out.extend(zip(totals.tolist(), keep.sum(1).tolist(), strict=True))
            del logits
    return out


def likelihoods(rows, model, tok, study, system):
    """Evaluate every orientation. The stem-only control retains the original S–O order."""
    queries = []
    for r in rows:
        for order in ("sov", "osv", "bare", "bare_osv", "original"):
            if order in r:
                src = model_source(r[order])[0]
                queries.extend((src, r[k]) for k in ("right", "wrong"))
    identity = [2, system, queries, study.params, study.inputs]
    root = study.base / "role-scores"
    root.mkdir(exist_ok=True)
    path = root / (fingerprint(identity) + ".json")
    if not path.exists():
        values = []
        for batch in batched(queries, 320):
            values.extend(log_probabilities(model, tok, batch))
            print(f"{system} scores {len(values)}/{len(queries)}", flush=True)
        write_json(path, values)
    seq = iter(read_json(path))
    scored = []
    for row in rows:
        margins, normalized, details = {}, {}, {}
        for order in ("sov", "osv", "bare", "bare_osv", "original"):
            if order not in row:
                continue
            (a, m), (b, n) = next(seq), next(seq)
            margins[order] = a - b
            normalized[order] = a / m - b / n
            details[order] = [a, m, b, n]
        for table in (margins, normalized):
            table["average"] = (table["sov"] + table["osv"]) / 2
        scored.append({**row, "margin": margins, "per_token": normalized, "log_probs": details})
    return scored


def accuracy(rows):
    data = {}
    for kind, indices in groups([r["kind"] for r in rows]).items():
        sample = [rows[i] for i in indices]
        count = len(indices)
        stats = {"n": count}
        for order in sample[0]["margin"]:
            margins = np.array([r["margin"][order] for r in sample])
            stats[order] = {
                "correct": int((margins > 0).sum()),
                "ties": int((margins == 0).sum()),
                "median_margin": float(np.median(margins)),
                "per_token_correct": sum(r["per_token"][order] > 0 for r in sample),
            }
        labels = [r["pair"] for r in sample]

        def hits(r, k):
            return int(r["margin"][k] > 0)

        stats["both"] = sum(hits(r, "sov") * hits(r, "osv") for r in sample)
        stats["average_minus_sov"] = paired_mean(
            [hits(r, "average") - hits(r, "sov") for r in sample], labels
        )
        stats["sov_minus_osv"] = paired_mean([hits(r, "sov") - hits(r, "osv") for r in sample], labels)
        if kind == "natural":
            for key, sub in {
                "without_k10": [r for r in sample if r["work"] != "K10vimkn_u"],
                "object_first": [r for r in sample if r["first"] == "O"],
            }.items():
                stats[key] = {
                    "n": len(sub),
                    **{k: sum(hits(r, k) for r in sub) for k in ("original", "sov", "osv")},
                }
        else:
            # Holding the same noun sequence fixed, change the cases and thus reverse the event.
            pairs = groups([(r["pair"], r["verb"]) for r in sample])
            stats["both_directions_both_orders"] = sum(
                all(hits(sample[i], k) for i in idx for k in ("sov", "osv")) for idx in pairs.values()
            )
            stats["pairs_with_verb"] = len(pairs)
        data[kind] = stats
    return data


def free_sample(rows):
    """Preselect both orders of 12 events per template stratum, plus all natural originals."""
    rng = random.Random(SEED)
    for kind in NOUNS:
        for row in rng.sample([r for r in rows if r["kind"] == kind], 12):
            for order in ("sov", "osv"):
                yield row, order
    for row in rows:
        if row["kind"] == "natural":
            yield row, "original"


def name_status(text, a, b):
    """Conservative surface-order proxy. Repeated mentions cannot establish direction."""
    text = ascii_text(text.casefold())

    def find(name):
        anchor = ascii_text(name.casefold()).removeprefix("the ")
        return list(re.finditer(r"\b" + re.escape(anchor) + r"\b", text))

    first, last = find(a), find(b)
    if not first or not last:
        return "missing"
    if len(first) != 1 or len(last) != 1:
        return "repeated"
    return "in_order" if first[0].start() < last[0].start() else "reversed"


def free_generation(study, system, model, tok, scored):
    tasks = list(free_sample(scored))
    texts = [model_source(r[k])[0] for r, k in tasks]
    predictions = generate(study, system, texts, model, tok, limit=64)
    results, details = {}, []
    for (r, k), pred in zip(tasks, predictions, strict=True):
        text = pred["prediction"]
        details.append(
            {
                "id": r["id"],
                "system": system,
                "kind": r["kind"],
                "order": k,
                "source": r[k],
                "right": r["right"],
                "contrast_ok": r["margin"][k] > 0,
                "proxy": name_status(text, r["a"], r["b"]),
                **pred,
            }
        )
    for key, indices in groups([d["order"] for d in details]).items():
        sample = [details[i] for i in indices]
        results[key] = {
            "n": len(indices),
            **dict(Counter(d["proxy"] for d in sample)),
            "capped": sum(d["capped"] for d in sample),
            "contrast_correct": sum(d["contrast_ok"] for d in sample),
            "correct_but_missing": sum(d["contrast_ok"] and d["proxy"] == "missing" for d in sample),
        }
        if key != "original":
            results[key]["chrf"] = chrf([d["prediction"] for d in sample], [d["right"] for d in sample])
    return results, details


def blinded(study, generations):
    variants = {}
    for d in generations:
        key = (d["id"], d["order"], d["prediction"])
        variants.setdefault(key, []).append(d["system"])
    keys = list(variants)
    random.Random(SEED).shuffle(keys)
    source = {(r["id"], r["order"]): r["source"] for r in generations}
    study.rows(
        "blind",
        (
            {"task": i, "source": source[row, order], "translation": pred, "label": "", "reviewer": ""}
            for i, (row, order, pred) in enumerate(keys)
        ),
    )
    study.rows(
        "key",
        ({"task": i, "id": key[0], "order": key[1], "systems": variants[key]} for i, key in enumerate(keys)),
    )
    return len(keys)


def run(study):
    study.params.update(
        {
            "systems": SYSTEMS,
            "batch": 8,
            "free_limit": 64,
            "score": "sum log p excluding language tag, including EOS",
            "checkpoint": 384,
        }
    )
    rows = test_set(study)
    study.rows("events", rows)
    summary, generations, comparison = {}, [], {}
    for system in SYSTEMS:
        model, tok = load_nllb(study, system)
        scored = likelihoods(rows, model, tok, study, system)
        study.rows(system + "-contrast", scored)
        acc = accuracy(scored)
        free, details = free_generation(study, system, model, tok, scored)
        generations.extend(details)
        summary[system] = {"forced": acc, "free": free}
        synthetic = [r for r in scored if r["kind"] != "natural"]
        comparison[system] = np.array([int(r["margin"]["osv"] > 0) for r in synthetic])
        for kind, stats in acc.items():
            study.metrics[f"{system}_{kind}_osv"] = stats["osv"]["correct"] / stats["n"]
        study.notes.append(
            f"{system.upper()} при объекте в начале. Имена — {acc['names']['osv']['correct']}/120, "
            f"нарицательные — {acc['common']['osv']['correct']}/120. "
            f"На полных исходниках — {acc['natural']['original']['correct']}/{acc['natural']['n']}."
        )
        del model, tok
        gc.collect()
    labels = [r["pair"] for r in rows if r["kind"] != "natural"]
    summary["paired_osv"] = {
        a + "_minus_" + b: paired_mean(comparison[a] - comparison[b], labels)
        for a, b in (("e1", "b0"), ("e2", "b0"), ("e2", "e1"))
    }
    study.rows("translations", generations)
    summary["blind_tasks"] = blinded(study, generations)
    return summary
