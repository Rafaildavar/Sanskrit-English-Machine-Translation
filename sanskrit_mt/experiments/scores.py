"""Corpus and work-level measurement for the sequential Colab experiments."""

from collections import defaultdict
from statistics import mean

import numpy as np
from sacrebleu.metrics import CHRF

from ..config import fingerprint, read_jsonl
from ..corpus import normalize
from ..metrics import corpus_chrf


def split_links(path, identifiers):
    """Read unique work links and identify the author's Itihāsa document."""
    links = {}
    seen = set()
    for record in read_jsonl(path):
        identifier = record["id"]
        if identifier not in identifiers:
            continue
        if identifier in seen:
            raise ValueError(f"Duplicate metadata ID {identifier}")
        seen.add(identifier)
        docs = {source["file"] for source in record["sources"]}
        if work := record["work_id"]:
            links[identifier] = work
        elif len(docs) == 1 and "/itihasa-" in next(iter(docs)):
            links[identifier] = "itihasa"
    return links


def translation_scores(rows, predictions, corpus, links_path, benchmark):
    """Measure corpus chrF2 and separately report linked-work coverage."""
    identifiers = [corpus.id(row) for row in rows]
    if identifiers != [row["id"] for row in predictions]:
        raise ValueError("Prediction IDs differ from the pinned split order")
    refs = [normalize(row["english"]) for row in rows]
    hyps = [row["prediction"] for row in predictions]
    links = split_links(links_path, set(identifiers))
    groups = defaultdict(list)
    for position, identifier in enumerate(identifiers):
        if identifier in links:
            groups[links[identifier]].append(position)
    documents, references = [], []
    slices = {}
    diagnostic = set(benchmark["slices"]) | {"GE07bhg", "GSP27yogva"}
    for work_id, positions in sorted(groups.items()):
        selected, gold = ([items[i] for i in positions] for items in (hyps, refs))
        documents.append(" ".join(selected))
        references.append(" ".join(gold))
        if work_id in diagnostic:
            slices[work_id] = corpus_chrf(selected, gold)
    metric = CHRF(char_order=6, word_order=0, beta=2)
    scores = [metric.sentence_score(hyp, [ref]).score for hyp, ref in zip(documents, references, strict=True)]
    names = ("input_changed", "segmentation_fallback", "overlength_fallback", "term_spans", "glosses", "source_truncated")
    diagnostics = {name: sum(row.get(name, 0) for row in predictions) for name in names}
    diagnostics["gloss_coverage"] = diagnostics["glosses"] / diagnostics["term_spans"] if diagnostics["term_spans"] else None
    return {
        "corpus": corpus_chrf(hyps, refs), "ids_sha256": fingerprint(identifiers),
        "document_chrf": {
            "chrf": mean(scores) if scores else None, "aggregation": "mean chrF2 of concatenated linked works",
            "documents": len(scores), "linked_segments": len(links), "unlinked_segments": len(rows) - len(links),
            "paper_equivalence": "unverified",
        },
        "slices": slices,
        "work_coverage": {key: len(value) for key, value in groups.items()},
        "diagnostics": diagnostics,
    }


def paired_chrf(control, treatment, references, *, draws=2000):
    """Compute a paired segment bootstrap interval for a corpus chrF2 delta."""
    if len(control) != len(treatment) or len(treatment) != len(references) or not references:
        raise ValueError("Paired chrF2 requires three aligned nonempty lists")
    metric = CHRF(char_order=6, word_order=0, beta=2)
    baseline = np.asarray(metric._extract_corpus_statistics(control, [references]))
    variant = np.asarray(metric._extract_corpus_statistics(treatment, [references]))
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(draws):
        sample = rng.integers(len(references), size=len(references))
        base_score = metric._compute_score_from_stats(baseline[sample].sum(axis=0)).score
        variant_score = metric._compute_score_from_stats(variant[sample].sum(axis=0)).score
        deltas.append(variant_score - base_score)
    control_score = metric._compute_score_from_stats(baseline.sum(axis=0)).score
    treatment_score = metric._compute_score_from_stats(variant.sum(axis=0)).score
    return {
        "control_chrf": control_score, "treatment_chrf": treatment_score, "delta": treatment_score - control_score,
        "ci95": np.quantile(deltas, [0.025, 0.975]).tolist(), "n": len(references),
        "bootstrap_unit": "segment", "replicates": draws, "seed": 42,
    }
