"""C1c. Does suppressing the unknown output token rescue IAST translations?"""

import gc
import re

import numpy as np
from sacrebleu.metrics import CHRF

from ..config import fingerprint
from .common import chrf, groups
from .inference import generate, prepare_nllb
from .postprocess import collapse, repetition
from .routing import paired_work_chrf, score, statistics
from .scripts import script_sample


def analyze(rows, predictions):
    refs = [row["en"] for row in rows]
    labels = [row["work"] for row in rows]
    works = groups(labels)
    metric = CHRF()
    raw = {k: [r["prediction"] for r in results] for k, results in predictions.items()}
    tables = {k: statistics(hyps, refs) for k, hyps in raw.items()}
    base = tables["greedy"]
    empty = np.array([not s.strip() for s in raw["greedy"]])
    prior = np.array([metric._compute_score_from_stats(x).score for x in base])
    out = {}
    for key, candidates in predictions.items():
        hyps, table = raw[key], tables[key]
        diff = np.array([metric._compute_score_from_stats(x).score for x in table]) - prior
        unknown = np.array([item["unknown_tokens"] for item in candidates])
        if key == "suppress" and unknown.any():
            raise ValueError("The decoder emitted a suppressed token")
        changes = {w: score(table[idx]) - score(base[idx]) for w, idx in works.items()}
        sentence = {
            "chrf": score(table),
            "chrf_collapse": chrf(list(map(collapse, hyps)), refs),
            "work_delta": changes,
            "vs_greedy": paired_work_chrf(base, table, labels),
            "wins": int((diff > 1e-10).sum()),
            "losses": int((diff < -1e-10).sum()),
            "changed": sum(a != b for a, b in zip(raw["greedy"], hyps, strict=True)),
            "mean_unknown": float(unknown.mean()),
            "has_unknown": int((unknown > 0).sum()),
            "unknown_loop": int((unknown >= 128).sum()),
            "empty": sum(not t.strip() for t in hyps),
            "latin_letters": sum(bool(re.search("[a-z]", t, re.I)) for t in hyps),
            "capped": sum(item["capped"] for item in candidates),
            "truncated": sum(item["truncated"] for item in candidates),
            "mean_repetition": float(np.mean([repetition(t) for t in hyps])),
        }
        for label, mask in (("greedy_empty", empty), ("greedy_nonempty", ~empty)):
            indices = np.flatnonzero(mask)
            sentence[label] = {
                "n": len(indices),
                "chrf": score(table[indices]) if len(indices) else None,
                "empty": sum(not hyps[i].strip() for i in indices),
                "unknown_loop": int((unknown[indices] >= 128).sum()),
                "capped": sum(candidates[i]["capped"] for i in indices),
                "latin_letters": sum(bool(re.search("[a-z]", hyps[i], re.I)) for i in indices),
            }
        out[key] = sentence
    return out


def run(study):
    study.params.update(
        {
            "checkpoint": "e1-0384",
            "script": "iast",
            "batch": 24,
            "max_new_tokens": 256,
            "draws": 2000,
            "no_repeat_ngram_size": 3,
            "loop_min_unknown": 128,
        }
    )
    rows = list(script_sample(study))
    texts = [row["sa"] for row in rows]
    get_model, tok = prepare_nllb(study, "e1")
    study.params["unknown_id"] = tok.unk_token_id
    inputs = tok(texts, verbose=False).input_ids
    word_ids = tok(texts, verbose=False, add_special_tokens=False).input_ids
    counts = [ids.count(tok.unk_token_id) for ids in word_ids]
    systems = {}
    for key, option in (("greedy", {}), ("suppress", {"suppress_unk": True}), ("block", {"block": 3})):
        print(f"IAST {key}", flush=True)
        systems[key] = generate(
            study, "e1", texts, get_model, tok, batch_size=study.params["batch"], **option
        )
        if any(
            len(ids) != out["input_tokens"] or not out["logits_checked"]
            for ids, out in zip(inputs, systems[key], strict=True)
        ):
            raise ValueError("Check IAST pairing and numeric diagnostics")
    del get_model, tok
    gc.collect()
    study.rows(
        "paired-outputs",
        (
            {
                "id": row["id"],
                "work": row["work"],
                "source": texts[i],
                "reference": row["en"],
                "unknown_in_source": counts[i],
                **{key: out[i] for key, out in systems.items()},
            }
            for i, row in enumerate(rows)
        ),
    )
    results = analyze(rows, systems)
    for k, data in results.items():
        study.metrics[k + "_chrf"] = data["chrf"]
        study.metrics[k + "_empty"] = data["empty"]
        study.notes.append(
            f"{k}, {len(rows)} строк IAST. Пустых ответов {data['empty']}, без EOS {data['capped']}. "
            f"Corpus chrF2 {data['chrf']:.4f}, изменение против обычной генерации {data['vs_greedy']['delta']:+.4f}."
        )
    return {
        "n": len(rows),
        "ids": fingerprint([r["id"] for r in rows]),
        "input_unknown_tokens": sum(counts),
        "input_unknown_rows": sum(x > 0 for x in counts),
        "input_unknown_and_blank_greedy": sum(
            n > 0 and not output["prediction"].strip()
            for n, output in zip(counts, systems["greedy"], strict=True)
        ),
        "systems": results,
    }
