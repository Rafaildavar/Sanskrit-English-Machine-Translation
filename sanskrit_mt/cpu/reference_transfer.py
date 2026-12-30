"""Card 01, C4g. Reference budgets for two actual validation predictions."""

from itertools import permutations

import numpy as np
from sacrebleu.metrics import CHRF

from ..config import PROJECT, file_sha256, read_json
from .common import SEED, gita, interval
from .duplicate_refs import max_similarity
from .reference_budget import costs, paired_change, paired_cost, percent, policy
from .references import VERSIONS

STEPS = (128, 256, 384, 512)


def allocate(values, fraction):
    """Inclusion probability with a uniform draw within the boundary tie."""
    x = np.abs(np.asarray(values, float))
    if not len(x) or not np.isfinite(x).all() or not 0 <= fraction <= 1:
        raise ValueError("Invalid budget or scores")
    amount = len(x) * fraction
    cutoff = np.sort(x)[max(0, int(np.ceil(amount)) - 1)]
    below = x < cutoff
    weight = (amount - below.sum()) / (x == cutoff).sum()
    return below.astype(float) + weight * (x == cutoff)


def decisions(verses):
    for r in verses:
        if r["identical"]:
            continue
        scores = r["gaps"]
        for a, b in permutations(VERSIONS, 2):
            held = [scores[k] for k in VERSIONS if k not in (a, b)]
            yield dict(
                i=r["i"],
                chapter=r["chapter"],
                first=a,
                second=b,
                initial=scores[a],
                double=(scores[a] + scores[b]) / 2,
                target=sum(held) / 3,
                unanimous=all(x > 0 for x in held) or all(x < 0 for x in held),
            )


def error(gap, target):
    # Exclude zero-target cases before calling. A tied observed score counts half.
    if np.any(target == 0):
        raise ValueError("No direction in the held panel")
    return (np.sign(gap) != np.sign(target)).astype(float) - 0.5 * (gap == 0)


def rerank(labels, full, ok, one, two, fraction=0.25, draws=5000):
    """Refill the quota before excluding target ties in every cluster sample."""
    keys, g = np.unique(labels, return_inverse=True)
    levels, priority = np.unique(np.abs(full), return_inverse=True)
    delta = two - one
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(draws):
        copies = np.bincount(rng.integers(len(keys), size=len(keys)), minlength=len(keys))
        weight = copies[g]
        quota = fraction * weight.sum()
        counts = np.bincount(priority, weights=weight, minlength=len(levels))
        before = counts.cumsum() - counts
        prob = np.clip((quota - before) / np.maximum(1, counts), 0, 1)
        w = weight[ok]
        if not w.sum():
            raise ValueError("Unscorable draw")
        shift = np.dot(w * delta, prob[priority[ok]]) / w.sum()
        overall = np.dot(w, delta) / w.sum()
        values.append([shift, shift - fraction * overall, shift - overall])
    ci = interval(values)
    observed = allocate(full, fraction)[ok]
    return dict(
        draws=draws,
        clusters=len(keys),
        **{
            k: dict(delta=float(np.mean((observed - c) * delta)), ci95=[r[i] for r in ci])
            for i, (k, c) in enumerate((("vs_one", 0), ("vs_random", fraction), ("vs_two", 1)))
        },
    )


def compare(items, limit, *, detail=False):
    data = list(decisions(items))
    full = np.array([r["initial"] for r in data])
    target = np.array([r["target"] for r in data])
    ok = target != 0
    pair = np.array([r["double"] for r in data])
    labels = np.array([r["i"] for r in data])[ok]
    chapters = np.array([r["chapter"] for r in data])[ok]
    first = np.array([r["first"] for r in data])[ok]
    unanimous = np.array([r["unanimous"] for r in data])[ok]
    # Allocate BEFORE inspecting any held-out direction or tie.
    policies = {
        "always": np.ones(len(full)),
        "fixed": (np.abs(full) <= limit).astype(float),
        **{f"rank{q}": allocate(full, q / 100) for q in (10, 25, 50)},
    }
    a = error(full[ok], target[ok])
    b = error(pair[ok], target[ok])
    result = dict(
        verses=len(items),
        identical=sum(r["identical"] for r in items),
        decisions=len(data),
        target_ties=int((~ok).sum()),
        first_ties=int((full[ok] == 0).sum()),
        double_ties=int((pair[ok] == 0).sum()),
        n=len(a),
        one=float(a.mean()),
        two=float(b.mean()),
        median_absolute_gap=float(np.median(np.abs(full))),
        target_e2=int((target > 0).sum()),
        policies={},
    )
    for k, raw in policies.items():
        ask = raw[ok]
        rec = costs(a, b, ask)
        rec["all_extra"] = float(raw.mean())
        rec["random_all_rate"] = float(policy(a, b, rec["all_extra"]).mean())
        if k == "rank25":
            rec["reranked"] = {h: rerank([r[h] for r in data], full, ok, a, b) for h in ("i", "chapter")}
        selected = policy(a, b, ask)
        if k in ("rank25", "fixed", "always"):
            rec["paired"] = {
                "vs_one": paired_change(a, selected, labels),
                "vs_random": paired_cost(a, b, ask, labels),
                "vs_two": paired_change(b, selected, labels),
            }
            if detail:
                rec["chapter_vs_random"] = paired_cost(a, b, ask, chapters)
                rec["omitted_chapter"] = {
                    str(v): costs(a[chapters != v], b[chapters != v], ask[chapters != v])
                    for v in np.unique(chapters)
                }
        result["policies"][k] = rec
    if detail:

        def slice_info(mask):
            return dict(
                n=int(mask.sum()),
                one=float(a[mask].mean()),
                two=float(b[mask].mean()),
                rank25=costs(a[mask], b[mask], policies["rank25"][ok][mask]),
            )

        result["by_version"] = {k: slice_info(first == k) for k in VERSIONS}
        result["unanimous"] = slice_info(unanimous)
        result["split"] = slice_info(~unanimous)
    return result


def run(study):
    original = PROJECT / "history" / "cpu" / "c4f.json"
    limit = read_json(original)["thresholds"]["25"]
    study.inputs[original.name] = file_sha256(original)
    study.params.update(
        steps=STEPS,
        primary=384,
        source_threshold=limit,
        draws=5000,
        metric="chrF2",
        target="sign of three disjoint mean gaps",
        budget=0.25,
        panel=VERSIONS,
    )
    aligned = gita(study)
    metric = CHRF()
    result = {}
    for step in STEPS:
        a, b = (study.predictions(name, step) for name in ("e1", "e2"))
        rows = []
        for r in aligned:
            i = r["i"]
            refs = r["versions"]
            if refs.keys() != set(VERSIONS):
                raise ValueError("Expected five versions")
            scores = {
                k: metric.sentence_score(b[i], [v]).score - metric.sentence_score(a[i], [v]).score
                for k, v in refs.items()
            }
            rows.append(
                dict(
                    i=i,
                    chapter=r["chapter"],
                    verse=r["verse"],
                    gaps=scores,
                    identical=a[i] == b[i],
                    clean=max_similarity(refs.values()) < 0.8,
                )
            )
        study.rows(f"gaps-{step}", rows)
        filtered = [r for r in rows if r["clean"]]
        clean = compare(filtered, limit, detail=step == 384)
        result[str(step)] = {"clean": clean, "all": compare(rows, limit)}
        selected = clean["policies"]["rank25"]
        study.metrics.update(
            {
                f"step{step}_{k}": v
                for k, v in dict(
                    one=clean["one"],
                    two=clean["two"],
                    rank25=selected["rate"],
                    random=selected["random_all_rate"],
                ).items()
            }
        )
    core = result["384"]["clean"]
    p = core["policies"]["rank25"]
    study.notes.append(
        f"Шаг 384, {core['verses'] - core['identical']} стихов с разными переводами. "
        f"Расхождение с тремя другими версиями при одном эталоне {percent(core['one'])}, "
        f"при двух {percent(core['two'])}, при отборе четверти {percent(p['rate'])}, "
        f"при случайной четверти {percent(p['random_all_rate'])}. Качество по оценке человека не измерялось."
    )
    return result
