"""C7b. Ablate the lexical content or formatting of the same training rows."""

import regex

from .common import gita
from .genres import grouped_delta, labels_for, predict, reservoir, topics


def ablations(text):
    """Keep only sequences of letters and marks, or only separators and token counts."""
    return {
        "letters": " ".join(regex.findall(r"[\p{L}\p{M}]+", text)),
        "layout": regex.sub(r"\p{N}", "#", regex.sub(r"[\p{L}\p{M}]+", "x", text)),
    }


def run(study):
    study.params.update(
        {
            "cap_per_work": 150,
            "folds": 5,
            "max_features": 18000,
            "min_df": 3,
            "ngrams": "3-5",
            "C": 4,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "tolerance": 1e-5,
            "draws": 2000,
            "lda_topics": 10,
            "excluded_chapter": 8,
        }
    )
    rows, _ = reservoir(study)
    result = {}
    for target in ("period", "genre", "translator"):
        side = "en" if target == "translator" else "sa"
        sample = [{**r, **ablations(r[side])} for r in labels_for(rows, target)]
        summary = {
            "n": len(sample),
            "works": len({r["work"] for r in sample}),
            "side": side,
            "labels": sorted({r[target] for r in sample}),
        }
        print(f"Classifying {target}, {len(sample)}", flush=True)
        metrics, predictions, fold = predict(sample, target, True, [side, "letters", "layout"])
        summary["grouped"] = metrics
        by_row = [
            {
                "id": r["id"],
                "work": r["work"],
                "fold": int(fold[i]),
                "label": r[target],
                "predictions": {k: v[i] for k, v in predictions.items()},
            }
            for i, r in enumerate(sample)
        ]
        study.rows(target, by_row)
        for channel in (side, "letters", "layout"):
            study.metrics[f"{target}_{channel}_f1"] = metrics[channel]["macro_f1"]
        summary["vs_original_ci95"] = {}
        for channel in ("letters", "layout"):
            # Compare input conditions, holding folds and every test ID fixed.
            contrast = [
                {
                    "label": r["label"],
                    "work": r["work"],
                    "random": {"pred": r["predictions"][side]},
                    "grouped": {"pred": r["predictions"][channel]},
                }
                for r in by_row
            ]
            summary["vs_original_ci95"][channel] = grouped_delta(contrast, "pred")
        result[target] = summary
        study.notes.append(
            f"{target}, macro-F1 на отложенных произведениях. Исходный текст "
            f"{metrics[side]['macro_f1']:.3f}, буквы и границы слов "
            f"{metrics['letters']['macro_f1']:.3f}, только оформление {metrics['layout']['macro_f1']:.3f}."
        )
    t = topics(rows, [r for r in gita(study) if r["chapter"] != 8])
    result["topics_without_chapter_8"] = {
        k: t[k]
        for k in (
            "pairs",
            "same_verse",
            "same_version",
            "flip_rate",
            "flip_ci95",
            "js_delta",
            "gita_readings",
            "gita_empty",
        )
    }
    study.metrics["topic_switch_rate"] = t["flip_rate"]
    return result
