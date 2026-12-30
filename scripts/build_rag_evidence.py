"""Rebuild text-free evidence for the report from the two public Qwen studies.

Run from the root with python -m scripts.build_rag_evidence. Only small Git blobs
are read. No LFS arrays, inference calls, API credentials or weights are needed.
"""

from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

from report.evidence import verify_rag as audit
from scripts.sonar_api.prepare import reconstruct

REV = "7b2febddd41ade81069072229c07b1bc215b8f40"
ROOT = Path(__file__).resolve().parents[1]
JULIA = "julia_results/data/"
HISTORY = "history/sonar-qwen4/"
PROVENANCE = {"source_revision": REV, "sha256": {}}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def content(path):
    data = git("show", f"{REV}:{path}")
    PROVENANCE["sha256"][path] = hashlib.sha256(data).hexdigest()
    return data.decode("utf-8-sig")


def parse(path):
    return list(csv.DictReader(io.StringIO(content(path))))


def extract(pattern):
    (path,) = [f for f in FILES if re.search(pattern + "$", f)]
    return parse(path)


def save(name, rows):
    rows = list(rows)
    with (audit.DATA / name).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def p0_corpus(condition, k, rows, baseline):
    available = [
        r for r in rows if r["status"] == "ok" and r["qwen_translation"].strip()
    ]
    unique = {}
    for r in available:
        key = r["sentence_id"]
        assert r["source_text"] == baseline[key]["source_text"]
        assert r["reference_translation"] == baseline[key]["target_text"]
        assert r["model_id"] == "Qwen/Qwen3-4B" and r["prompt_version"] == "P0"
        assert int(r["max_new_tokens"]) == 256
        if key in unique:
            assert condition == "T01" and all(
                r[f] == unique[key][f] for f in ("qwen_translation", "BLEURT")
            )
        unique[key] = r
    required = {"T11": 63, "S1_religious": 18, "S4b": 18}.get(condition, 100)
    if condition == "T10" and k == 30:
        required = 98
    assert len(unique) == required, (condition, k, len(unique))
    hyps = [r["qwen_translation"] for r in unique.values()]
    refs = [[r["reference_translation"] for r in unique.values()]]
    bleurt = [float(r["BLEURT"]) for r in unique.values() if r.get("BLEURT")]
    assert len(bleurt) in (0, len(unique))
    result = dict(
        condition=condition,
        k=k,
        scored=len(unique),
        bleurt=float(np.mean(bleurt)) if bleurt else "",
        bleurt_sum=sum(bleurt) if bleurt else "",
    )
    for m, label, abbr in [
        (BLEU(tokenize="13a"), "bleu", "bleu"),
        (CHRF(), "chrf", "char"),
    ]:
        result[label] = m.corpus_score(hyps, refs).score
        stats = np.sum(m._extract_corpus_statistics(hyps, refs), axis=0)
        result.update({f"{abbr}_{i}": int(v) for i, v in enumerate(stats)})
    return result


def build_p0():
    baseline = {
        r["sentence_id"]: r for r in extract(r"/evaluation/baseline_eval_100.csv")
    }
    assert len(baseline) == 100 and {r["split"] for r in baseline.values()} == {"test"}
    none = extract("/T01_scores_with_bleurt.csv")
    assert Counter(r["sentence_id"] for r in none) == {sid: 2 for sid in baseline}
    systems = [p0_corpus("T01", 0, none, baseline)]
    for k in (5, 10, 20, 30):
        systems.append(
            p0_corpus("T10", k, extract(f"/T10_k{k}_scores_with_bleurt.csv"), baseline)
        )
    for k in (5, 10):
        for label, pat in [
            ("T11", f"T11_RAG_genre_runs/.*/T11_k{k:02}_raw_outputs.csv"),
            ("T12", f"/T12_k{k:02}_scores_with_bleurt.csv"),
            ("T14", f"T14_RAG_historical_period_runs/.*/T14_k{k:02}_raw_outputs.csv"),
            ("E4", f"/E4_k{k:02}_translations.csv"),
            ("S1", f"SanskritGemma_SourceToSource_.*/SG256_k{k:02}_raw_outputs.csv"),
            ("S2", f"/S2_SG256_k{k:02}_raw_outputs.csv"),
            ("S3", f"/S3_SG256_k{k:02}_raw_outputs.csv"),
            ("S4a", f"/S4a_SG256_k{k:02}_raw_outputs.csv"),
        ]:
            group = extract(pat)
            assert {r["sentence_id"] for r in group} == set(baseline)
            systems.append(p0_corpus(label, k, group, baseline))
            if label == "S1" and k == 5:
                religious = [r for r in group if r["genre"] == "Religious"]
    systems.append(p0_corpus("S1_religious", 5, religious, baseline))
    other = extract("/S4b_SG256_k05_raw_outputs.csv")
    assert {r["sentence_id"] for r in other} == {r["sentence_id"] for r in religious}
    systems.append(p0_corpus("S4b", 5, other, baseline))
    save("p0-corpus.csv", systems)
    mlp = extract("/known_label_test_metrics.csv")
    save("classifier.csv", mlp)
    diagnostic = extract("/20261221T193118663284Z/religious_diversity_summary.csv")
    similarity = {
        r["metric"]: float(r["value"])
        for r in diagnostic
        if r["metric"]
        in (
            "religious_documents",
            "sampled_sentences",
            "within_document",
            "between_documents",
        )
    }
    estimates = extract("/fixed100_classifier_predictions.csv")
    assert len(estimates) == 100 and {r["sentence_id"] for r in estimates} == set(
        baseline
    )
    PROVENANCE["p0"] = dict(
        religious_similarity=similarity,
        raw_baseline_rows=len(none),
        unique_ids=len(baseline),
        genres=dict(Counter(r["genre"] for r in baseline.values())),
        works=len({r["document_id"] for r in baseline.values()}),
        accepted_unknown=sum(
            r["genre"] == "Unknown" and r["classifier_accepted_at_0.80"] == "True"
            for r in estimates
        ),
        accepted_religious=sum(
            r["genre"] == "Religious"
            and r["religious_alternative_accepted_at_0.80"] == "True"
            for r in estimates
        ),
    )
    return baseline


def normalize(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFC", text).casefold()
        if c.isalnum() or unicodedata.combining(c)
    )


def build_p3(p0):
    comparison = parse(HISTORY + "paired_scores.csv")
    subset = {r["sentence_id"] for r in comparison}
    assert len(comparison) == len(subset) == 300
    conditions = {}
    for experiment in ("E0", "E1", "E2", "E1S"):
        records = extract("/" + experiment + "_scores_per_sentence.csv")
        for k in (5, 10):
            data = [r for r in records if int(r["k"]) == k]
            values = {r["sentence_id"]: r for r in data}
            assert len(values) == len(data) and subset <= set(values)
            if experiment == "E0":
                if k == 10:
                    assert values.keys() == conditions["E0"].keys()
                    assert all(
                        row[field] == conditions["E0"][key][field]
                        for key, row in values.items()
                        for field in row
                        if field != "k"
                    )
                    continue
                conditions["E0"] = values
            else:
                assert set(values) == subset
                conditions[f"{experiment}_{k}"] = values
    e0 = conditions["E0"]
    PROVENANCE["p3"] = dict(
        available_baseline_ids=len(e0),
        all_e0_bleurt=np.mean([float(r["BLEURT"]) for r in e0.values()]),
        all_e0_chrf=np.mean([float(r["chrF"]) for r in e0.values()]),
    )
    filename = JULIA + "artifacts/Sonar/E1S_results/E1S_k10_V0.jsonl"
    fixed = map(json.loads, content(filename).splitlines())
    chrf = CHRF()
    table = []
    for q, r in zip(comparison, fixed, strict=True):
        sid = q["sentence_id"]
        assert (
            r["sentence_id"] == sid
            and q["prompt_sha256"] == reconstruct(r)["prompt_sha256"]
        )
        top = int(q["n_examples"])
        assert q["work_id"] == r["work_id"] and q["genre"] == r["genre"]
        demos = r["retrieved_examples"][:top]
        ref = r["reference_translation"]
        literal = any(ref.strip().lower() in d["target"].lower() for d in demos)
        normalized = any(normalize(ref) in normalize(d["target"]) for d in demos)
        assert int(literal) == int(q["reference_in_demo"])
        assert int(q["same_work_demo"]) == int(
            r["work_id"] in r["retrieved_document_ids"][:top]
        )
        if sid in p0:
            assert (
                p0[sid]["source_text"] == r["source_text"]
                and p0[sid]["target_text"] == ref
            )
        record = dict(
            sentence_id=sid,
            genre=r["genre"],
            work=r["work_id"],
            in_p0=int(sid in p0),
            examples=top,
            same_work=q["same_work_demo"],
            literal=int(literal),
            normalized=int(normalized),
            commentary=q["qwen4_commentary"],
        )
        for label, values in conditions.items():
            val = values[sid]
            for field in ("source_text", "reference_translation", "genre", "work_id"):
                assert r[field] == val[field]
            assert val["status"] == "ok"
            assert (
                abs(
                    float(val["chrF"])
                    - chrf.sentence_score(val["final_output"], [ref]).score
                )
                < 1e-8
            )
            record[label + "_bleurt"] = val["BLEURT"]
            record[label + "_chrf"] = val["chrF"]
            record[label + "_retries"] = int(val["flags_before_retry"] != "[]")
            record[label + "_flags"] = int(val["flags_after_retry"] != "[]")
            record[label + "_at_limit"] = int(val["truncated"] == "True")
        for m in ("chrf", "bleurt"):
            assert abs(float(q["qwen3_" + m]) - float(record["E1S_10_" + m])) < 1e-9
            record["Q4_" + m] = q["qwen4_" + m]
        record.update(
            Q4_flags=q["qwen4_flagged"],
            Q4_retries=q["qwen4_retried"],
            Q4_at_limit=q["qwen4_at_limit"],
        )
        table.append(record)
    save("p3-paired.csv", table)
    save("p3-means.csv", audit.summarize(table))
    save("p3-contrasts.csv", audit.comparisons(table))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    FILES = (
        git("ls-tree", "-r", "--name-only", "-z", REV, JULIA)
        .decode()
        .strip("\0")
        .split("\0")
    )
    audit.DATA.mkdir(exist_ok=True)
    build_p3(build_p0())
    (audit.DATA / "provenance.json").write_text(
        json.dumps(PROVENANCE, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    audit.main()
