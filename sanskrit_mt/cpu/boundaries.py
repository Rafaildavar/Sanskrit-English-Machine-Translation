"""C1b. Change only spaces in aligned Sanskrit readings, with count-matched random controls."""

from collections import Counter
from difflib import SequenceMatcher
import gc
import random

import numpy as np
import regex

from ..config import fingerprint
from ..experiments.scores import paired_chrf
from .common import SEED, chrf, gita, groups
from .inference import generate, prepare_nllb
from .postprocess import collapse
from .routing import paired_work_chrf, score, statistics


def parts(text):
    """Coordinates count Unicode code points in the unspaced reading."""
    words = text.split()
    surface = "".join(words)
    ends, n = set(), 0
    for word in words[:-1]:
        n += len(word)
        ends.add(n)
    edges = {m.end() for m in regex.finditer(r"\X", surface)} - {len(surface)}
    return surface, ends, edges


def aligned_boundaries(left, right, radius=3):
    """Require a unique matched context on both sides of each visible graph boundary."""
    a, breaks_a, edges_a = parts(left)
    b, breaks_b, edges_b = parts(right)
    matched = []
    for i, j, n in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(radius, n - radius + 1):
            if i + k in breaks_a or j + k not in breaks_b or i + k not in edges_a or j + k not in edges_b:
                continue
            context = a[i + k - radius : i + k + radius]
            if a.find(context) == a.rfind(context) and b.find(context) == b.rfind(context):
                matched.append((i + k, j + k))
    return matched


def place(text, breaks):
    return "".join((" " if i in breaks else "") + letter for i, letter in enumerate(text))


def changes(left, right, rng):
    match = aligned_boundaries(left, right)
    if not match:
        return None, "no_alignment"
    a, ba, ea = parts(left)
    b, bb, eb = parts(right)
    add = {i for i, j in match}
    remove = {j for i, j in match}
    pool_a = sorted(ea - ba - add)
    pool_b = sorted((bb & eb) - remove)
    if min(len(pool_a), len(pool_b)) < len(match):
        return None, "few_controls"
    random_a = set(rng.sample(pool_a, len(match)))
    random_b = set(rng.sample(pool_b, len(match)))
    readings = {
        "joined": left,
        "insert": place(a, ba | add),
        "insert_random": place(a, ba | random_a),
        "split": right,
        "remove": place(b, bb - remove),
        "remove_random": place(b, bb - random_b),
    }
    for key, reference, number in (("insert", a, len(ba) + len(match)), ("remove", b, len(bb) - len(match))):
        for suffix in ("", "_random"):
            text, breaks, _ = parts(readings[key + suffix])
            if text != reference or len(breaks) != number:
                raise ValueError(f"{key} changed spelling or boundary count")
    return {"readings": readings, "positions": match}, None


def cohort(rows):
    rng = random.Random(SEED)
    excluded = Counter()
    selected = []
    for row in rows:
        edit, reason = changes(row["continuous"], row["deva"], rng)
        if reason:
            excluded[reason] += 1
        else:
            selected.append(
                {
                    "id": row["id"],
                    "chapter": row["chapter"],
                    "verse": row["verse"],
                    "versions": row["versions"],
                    **edit,
                }
            )
    return selected, dict(excluded)


def results(rows):
    versions = {k: [r["versions"][k] for r in rows] for k in rows[0]["versions"]}
    refs = versions["M"]
    chapters = [r["chapter"] for r in rows]
    predictions, systems = {}, {}
    for key in rows[0]["outputs"]:
        records = [r["outputs"][key] for r in rows]
        texts = [x["prediction"] for x in records]
        predictions[key] = texts
        systems[key] = {
            "chrf": chrf(texts, refs),
            "chrf_collapse": chrf(list(map(collapse, texts)), refs),
            "capped": sum(x["capped"] for x in records),
            "truncated": sum(x["truncated"] for x in records),
            "empty": sum(not t.strip() for t in texts),
            "mean_tokens": float(np.mean([x["input_tokens"] for x in records])),
            "other_refs": {k: chrf(texts, v) for k, v in versions.items() if k != "M"},
        }
    comparisons = {}
    for variant, base in (
        ("insert", "joined"),
        ("insert", "insert_random"),
        ("remove", "split"),
        ("remove", "remove_random"),
    ):
        a, b = predictions[base], predictions[variant]
        before, after = statistics(a, refs), statistics(b, refs)
        comparisons[variant + "_minus_" + base] = {
            "verse": paired_chrf(a, b, refs),
            "chapter": paired_work_chrf(before, after, chapters),
            "unchanged": sum(x == y for x, y in zip(a, b, strict=True)),
            "by_chapter": {
                str(chapter): score(after[idx]) - score(before[idx])
                for chapter, idx in groups(chapters).items()
            },
        }
    return {
        "n": len(rows),
        "ids": fingerprint([r["id"] for r in rows]),
        "by_chapter": dict(Counter(chapters)),
        "boundaries": sum(len(r["positions"]) for r in rows),
        "systems": systems,
        "comparisons": comparisons,
    }


def run(study):
    study.params.update(
        {
            "checkpoint": "e1-0384",
            "batch": 24,
            "max_new_tokens": 256,
            "unique_context_radius": 3,
            "random_control_per_verse": 1,
            "draws": 2000,
            "regex_version": regex.__version__,
        }
    )
    complete = gita(study)
    identical = sum(parts(r["continuous"])[0] == parts(r["deva"])[0] for r in complete)
    selected, excluded = cohort(complete)
    texts = [text for r in selected for text in r["readings"].values()]
    get_model, tok = prepare_nllb(study, "e1")
    answers = iter(generate(study, "e1", texts, get_model, tok, batch_size=study.params["batch"]))
    del get_model, tok
    gc.collect()
    for r in selected:
        r["outputs"] = {key: next(answers) for key in r["readings"]}
    study.rows("paired-boundaries", selected)
    report = results(selected)
    report.update(
        total=len(complete), excluded=excluded, identical_unspaced=identical, unique_inputs=len(set(texts))
    )
    for k, result in report["systems"].items():
        study.metrics[k + "_chrf"] = result["chrf"]
    study.notes.append(
        f"Из {len(complete)} стихов осталось {len(selected)}, у них {report['boundaries']} переносимых "
        f"границ. Вставка дала {report['comparisons']['insert_minus_joined']['verse']['delta']:+.4f} "
        f"chrF2, удаление во втором чтении {report['comparisons']['remove_minus_split']['verse']['delta']:+.4f}."
    )
    return report
