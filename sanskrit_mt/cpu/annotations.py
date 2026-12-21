"""Collect blind C3b, C4d, C5 or C8 labels locally and score complete reviewer panels."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ..config import DEFAULT_CONFIG, file_sha256, load_config, read_jsonl
from .common import paired_mean
from .content import lexical_metrics

PANELS = {
    "c3b": {"e1", "e2", "repeat_2", "repeat_8", "weighted_8"},
    "c4d": {"e1", "ordered", "b0_blocked", "e1_blocked", "e2_blocked"},
}
PROMPTS = {
    **{code: "Сохранение смысла от 0 до 4, ? если оценка невозможна" for code in PANELS},
    "c5": "1 роли сохранены, 2 перепутаны, 3 участник пропущен, ? неоднозначно",
    "c8": "1 согласованная пара, 2 другая строка, 3 обрыв, 4 посторонний текст, 5 иное нарушение, ? неясно",
}
CHOICES = {
    **{code: {str(i): i for i in range(5)} for code in PANELS},
    "c5": {"1": "preserved", "2": "reversed", "3": "missing"},
    "c8": {"1": "ok", "2": "mismatch", "3": "cut", "4": "noise", "5": "other"},
}


def slot(code, row):
    keys = ("task", "option") if code in PANELS else ("task",)
    if any(type(row.get(k)) is not int or row[k] < 0 for k in keys):
        raise ValueError("Invalid task or option")
    return tuple(row[k] for k in keys)


def indexed(code, rows):
    items = {}
    for row in rows:
        key = slot(code, row)
        if key in items:
            raise ValueError(f"Duplicate task {key}")
        items[key] = row
    if not items:
        raise ValueError("Empty file")
    return items


def assignment(code, blank, response, reviewer):
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Use a nonempty reviewer code")
    choice = CHOICES[code]
    if response not in choice and response != "?":
        raise ValueError("Invalid rating")
    row = {**blank, "reviewer": reviewer}
    if code in PANELS:
        row.update(adequacy_0_4=choice.get(response), uncertain=response == "?")
    else:
        row.update(label=choice.get(response, "unclear"))
    return row


def decode(code, blank, filled):
    """Check all immutable fields and exact JSON label types, including 0 versus false."""
    for choice in (*CHOICES[code], "?"):
        valid = assignment(code, blank, choice, filled.get("reviewer"))
        if json.dumps(valid, sort_keys=True) == json.dumps(filled, sort_keys=True):
            return CHOICES[code].get(choice)
    raise ValueError(f"Changed prompt or invalid response at {slot(code, blank)}")


def collect(code, blank, out, reviewer):
    """Resume one local reviewer file without opening a system key."""
    if not reviewer.strip():
        raise ValueError("Use a nonempty reviewer code")
    done = {}
    if out.exists() and out.stat().st_size:
        done = indexed(code, read_jsonl(out))
        for key, row in done.items():
            if key not in blank or row.get("reviewer") != reviewer:
                raise ValueError("File is from a different panel or reviewer")
            decode(code, blank[key], row)
    with out.open("a", encoding="utf-8") as file:
        for i, (key, row) in enumerate(blank.items(), 1):
            if key in done:
                continue
            print(f"\n{i} / {len(blank)}")
            for name in ("sanskrit", "source", "sa", "reference", "en", "translation"):
                if name in row:
                    print(f"{name} · {row[name] or '∅'}")
            while True:
                answer = input(PROMPTS[code] + ", q для паузы\n> ").strip()
                if answer == "q":
                    return
                if answer in CHOICES[code] or answer == "?":
                    break
            print(
                json.dumps(assignment(code, row, answer, reviewer), ensure_ascii=False), file=file, flush=True
            )


def check_blank(code, blank):
    schema = {
        **{
            k: {"option", "sanskrit", "reference", "translation", "adequacy_0_4", "uncertain"} for k in PANELS
        },
        "c5": {"source", "translation", "label"},
        "c8": {"sa", "en", "label"},
    }[code] | {"task", "reviewer"}
    field = "adequacy_0_4" if code in PANELS else "label"
    expected = None if code in PANELS else ""
    for row in blank.values():
        if (
            set(row) != schema
            or row["reviewer"] != ""
            or row[field] != expected
            or (code in PANELS and row["uncertain"] is not False)
        ):
            raise ValueError("Expected an unlabelled blind sheet")


def validate(code, blank, keys):
    check_blank(code, blank)
    if blank.keys() != keys.keys():
        raise ValueError("Blank and key tasks differ")
    seen, units = set(), defaultdict(set)
    for k, row in keys.items():
        if code == "c8":
            if type(row["top100"]) is not bool or type(row["flagged"]) is not bool or row["id"] in seen:
                raise ValueError("Invalid audit key")
            seen.add(row["id"])
            continue
        unit = (row["id"], row.get("order"))
        systems = row["systems"]
        if not systems or len(set(systems)) != len(systems) or units[unit].intersection(systems):
            raise ValueError("Duplicate or missing candidate in a task")
        units[unit].update(systems)
    if code == "c8":
        if len(seen) != 200 or sum(row["top100"] for row in keys.values()) != 100:
            raise ValueError("Expected 100 audit records in each stratum")
    else:
        expected = PANELS.get(code, {"b0", "e1", "e2"})
        if any(systems != expected for systems in units.values()):
            raise ValueError("Every source must have all the systems")
        if code in PANELS:
            prompts = {
                (row["task"], keys[k]["id"], row["sanskrit"], row["reference"]) for k, row in blank.items()
            }
            if len(prompts) != len(units) or len({p[0] for p in prompts}) != len(units):
                raise ValueError("Options must share one source and reference")


def reviewer_panel(code, blank, files):
    panel = {}
    for records in files:
        entries = indexed(code, records)
        reviewers = {r["reviewer"] for r in entries.values()}
        if len(reviewers) != 1 or blank.keys() != entries.keys():
            raise ValueError("One complete file per reviewer is required")
        reviewer = reviewers.pop()
        if reviewer in panel:
            raise ValueError("Duplicate reviewer")
        panel[reviewer] = {k: decode(code, blank[k], entries[k]) for k in blank}
    if not panel:
        raise ValueError("Missing reviews")
    return list(panel.values())


def ratings(blank, keys, votes):
    """Use one score per distinct option, keep systems paired on fully judged tasks."""
    by_task = defaultdict(list)
    for k in blank:
        by_task[k[0]].append(k)
    full = [task for task in by_task.values() if all(None not in votes[k] for k in task)]
    report = {"tasks": len(by_task), "fully_rated_tasks": len(full)}
    if not full:
        return report
    means = {k: float(np.mean(votes[k])) for task in full for k in task}
    systems = defaultdict(list)
    for task in full:
        for k in task:
            for system in keys[k]["systems"]:
                systems[system].append(means[k])
    report["means"] = {name: float(np.mean(values)) for name, values in systems.items()}
    report["vs_e1"] = {
        name: paired_mean(np.array(values) - systems["e1"])
        for name, values in systems.items()
        if name != "e1"
    }
    report["metrics"] = {}
    for name, metric in lexical_metrics(sentence=True).items():
        scores = {
            k: metric.sentence_score(blank[k]["translation"], [blank[k]["reference"]]).score for k in means
        }
        pairwise, results = [], Counter()
        for task in full:
            decisions = []
            for i, j in combinations(task, 2):
                if means[i] == means[j]:
                    results["human_tie"] += 1
                    continue
                sign = (means[i] - means[j]) * (scores[i] - scores[j])
                decisions.append(0.5 if abs(sign) < 1e-10 else float(sign > 0))
                results[{0: "wrong", 0.5: "metric_tie", 1: "right"}[decisions[-1]]] += 1
            if decisions:
                pairwise.append(float(np.mean(decisions)))
        rho = None
        if len(set(means.values())) > 1 and len(set(scores.values())) > 1:
            rho = float(spearmanr(list(means.values()), list(scores.values())).statistic)
        report["metrics"][name] = {
            "unique_options": len(means),
            "spearman": rho,
            "pairs": dict(results),
            "informative_tasks": len(pairwise),
            "macro_pair_accuracy": float(np.mean(pairwise)) if pairwise else None,
        }
    return report


def majority(votes):
    valid = Counter(v for v in votes if v is not None)
    if valid:
        first, count = valid.most_common(1)[0]
        if count > len(votes) / 2:
            return first
    return "unresolved"


def role_counts(keys, votes):
    counts = defaultdict(Counter)
    for k, r in keys.items():
        outcome = majority(votes[k])
        for system in r["systems"]:
            counts[(r["order"], system)][outcome] += 1
    result = {}
    for (order, system), counter in counts.items():
        n = counter.total()
        result.setdefault(order, {})[system] = {
            "n": n,
            "counts": dict(counter),
            "preserved_bounds": [
                counter["preserved"] / n,
                (counter["preserved"] + counter["unresolved"]) / n,
            ],
        }
    return result


def noise_estimate(keys, votes):
    population = load_config(DEFAULT_CONFIG)["data"]["expected_rows"]["validation"]
    counts = {"high": Counter(), "remaining": Counter()}
    estimates = np.zeros(2)
    for k, row in keys.items():
        binary = [None if v is None else "ok" if v == "ok" else "bad" for v in votes[k]]
        counts["high" if row["top100"] else "remaining"][majority(binary)] += 1
    for name, counter in counts.items():
        n = counter.total()
        weight = (100 if name == "high" else population - 100) / population
        estimates += weight * np.array([counter["bad"], counter["bad"] + counter["unresolved"]]) / n
    return {
        "population": population,
        "strata": {k: dict(v) for k, v in counts.items()},
        "weighted_bad_bounds": estimates.tolist(),
    }


def score(code, blank, keys, panel):
    votes = {k: [rater[k] for rater in panel] for k in blank}
    shared = [
        a == b
        for ratings_for_item in votes.values()
        for a, b in combinations(ratings_for_item, 2)
        if a is not None and b is not None
    ]
    if code in PANELS:
        result = ratings(blank, keys, votes)
    elif code == "c5":
        result = role_counts(keys, votes)
    else:
        result = noise_estimate(keys, votes)
    return {
        "study": code,
        "reviewers": len(panel),
        "items": len(blank),
        "uncertain_responses": sum(r.count(None) for r in votes.values()),
        "shared_decisions": len(shared),
        "exact_agreement": float(np.mean(shared)) if shared else None,
        "result": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fill", "check", "score"))
    parser.add_argument("study", choices=list(PROMPTS))
    parser.add_argument("--blank", type=Path, required=True)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--reviewer")
    parser.add_argument("--labels", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    code = args.study
    blank = indexed(code, read_jsonl(args.blank))
    if args.action == "fill":
        if not args.output or not args.reviewer or args.key or args.labels:
            parser.error("Use --reviewer and --output without a key or label file")
        check_blank(code, blank)
        collect(code, blank, args.output, args.reviewer)
        return
    if not args.key:
        parser.error("Provide --key")
    keys = indexed(code, read_jsonl(args.key))
    validate(code, blank, keys)
    if args.action == "check":
        print(f"{code}: {len(blank)} blind tasks matched to key")
        return
    if not args.labels or not args.output:
        parser.error("Provide --labels and a new --output path")
    panel = reviewer_panel(code, blank, (read_jsonl(p) for p in args.labels))
    result = score(code, blank, keys, panel)
    result["inputs"] = {
        "blank": file_sha256(args.blank),
        "key": file_sha256(args.key),
        "labels": [file_sha256(p) for p in args.labels],
    }
    with args.output.open("x", encoding="utf-8") as out:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), file=out)


if __name__ == "__main__":
    main()
