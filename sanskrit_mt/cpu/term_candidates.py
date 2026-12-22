"""C5r. Construct shortlists on train, score the words, then mask novel role tasks."""

import argparse
from collections import Counter
from pathlib import Path
import re

from ..config import DEFAULT_WORK_DIR, file_sha256, fingerprint, read_jsonl, write_jsonl
from ..corpus import model_source
from .common import Study
from .paired import DRAWS
from .paired_scores import score
from .relaxed_templates import eligible, vote
from .render_names import inputs, surface_forms
from .restore_names import fill
from .role_panel import masked
from .roles import SYSTEMS
from .short_generation import masked_rows
from .term_counts import Associations, english, root, tokens

POLICIES = ("dice", "direct", "contrast")
NULL = "।"


def shortlist(model, k, minimum=3, limit=5):
    """Use exactly the original Dice order and capitalization conventions."""
    candidates = []
    for w, n in model.both[k].items():
        if n < minimum:
            continue
        dice = 2 * n / (model.sa[k] + model.en[w])
        term = w.capitalize() if model.capital[w] * 2 >= model.en[w] else "the " + w
        candidates.append((dice, n, w, term))
    return [
        dict(term=term, score=dice, joint=n)
        for dice, n, w, term in sorted(candidates, key=lambda x: (-x[0], -x[1], x[2]))[:limit]
    ]


def learn(study, events, forms):
    avoid = {tuple(tokens(text.casefold())) for r in events.values() for text in r["forms"].values()}
    pool = sorted({w for ws in forms.values() for w in ws})
    wanted = {root(w) for w in pool}
    counts = Associations()
    skipped = 0
    for r in study.corpus.rows("train"):
        if r["split"] != "train":
            raise ValueError("Non-training example")
        if not r["eligible_train"]:
            continue
        sa = tuple(tokens(r["sanskrit"].casefold()))
        if sa in avoid:
            skipped += 1
            continue
        keys = {root(w) for w in sa} & wanted
        counts.update(keys, *english(r["english"]))
    if counts.n + skipped != 390579:
        raise ValueError("Changed eligible train rows")
    prior = study.base / "c5m" / "words.jsonl"
    study.inputs["c5m-words"] = file_sha256(prior)
    control = {r["source"]: r["term"] for r in read_jsonl(prior) if r["policy"] == "dice"}
    table = {w: shortlist(counts, root(w)) for w in pool}
    if {w: options[0]["term"] if options else "" for w, options in table.items()} != control:
        raise ValueError("C5m Dice ranking changed")
    meta = dict(
        train=counts.n,
        excluded=skipped,
        forms=len(pool),
        roots=len(wanted),
        lengths=dict(sorted(Counter(map(len, table.values())).items())),
    )
    study.inputs["shortlist"] = fingerprint(table)
    return table, meta


def source_word(w):
    return model_source(re.sub("[mḥ]$", "", w))[0]


def queries(table):
    return list(
        dict.fromkeys(
            (src, item["term"])
            for w, options in table.items()
            for item in options
            for src in (source_word(w), NULL)
        )
    )


def rerank(table, scores):
    for w, options in table.items():
        terms = []
        for i, item in enumerate(options):
            a, n = scores[source_word(w), item["term"]]
            b, m = scores[NULL, item["term"]]
            if n != m:
                raise ValueError("The same target must have the same token count")
            terms.append(dict(**item, dice=-i, direct=a, contrast=a - b, null=b, tokens=m))
        best = {k: max(terms, key=lambda c: c[k])["term"] if terms else "" for k in POLICIES}
        yield dict(source=w, options=terms, selected=best)


def prepare(study):
    study.params.update(
        draws=DRAWS,
        systems=SYSTEMS,
        checkpoint=384,
        batch=8,
        policies=POLICIES,
        top=5,
        minimum=3,
        null=NULL,
        primary="e1 both terms vs dice",
        rank="log probability difference of exact target, include EOS",
        role_evaluation="masked AI, secondary",
    )
    events, variants, choices = inputs(study)
    forms = {
        i: [s.casefold() for s in surface_forms(r["forms"][r["observed"]], r["verb"])]
        for i, r in events.items()
    }
    table, meta = learn(study, events, forms)
    requests = queries(table)
    meta.update(queries_per_system=len(requests), unique_targets=sum(src == NULL for src, t in requests))
    study.rows("shortlist", (dict(source=w, options=options) for w, options in table.items()))
    raw = []
    for system in SYSTEMS:
        values = score(study, system, requests)
        ranked = list(rerank(table, values))
        study.rows(system + "-scores", ranked)
        selected = {x["source"]: x["selected"] for x in ranked}
        for i, event in events.items():
            first = variants[system, i][event["observed"]][0]
            template, frequency = vote(choices.get((system, i), []))
            for k in POLICIES:
                terms = [selected[w][k] for w in forms[i]]
                active = eligible(terms, frequency, "plurality", False)
                raw.append(
                    dict(
                        id=i,
                        system=system,
                        policy=k,
                        terms=terms,
                        dictionary=eligible(terms, 1, "plurality", False),
                        active=active,
                        consensus=frequency >= 1,
                        occurrences=frequency,
                        baseline=first,
                        prediction=fill(template, terms) if active else first,
                    )
                )
    return (events, raw, masked(events, raw)), table, forms, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    study = Study(parser.parse_args().work_dir, "c5r")
    (_, _, tasks), _, _, meta = prepare(study)
    dest = study.base / "c5r-masked.jsonl"
    write_jsonl(dest, masked_rows(tasks))
    print(meta, len(tasks), "masked tasks in", dest)


if __name__ == "__main__":
    main()
