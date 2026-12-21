"""C4c. Test multiple evaluation signals on the same outputs and controlled role reversals."""

from itertools import chain

import numpy as np
from sacrebleu.metrics import BLEU, CHRF
from sklearn.preprocessing import normalize

from .blocking import NEGATIVE
from .common import SEED, groups, interval, paired_mean
from .entities import key_text, ner
from .matching import encode, encoder_specs
from .postprocess import cascade, collapse
from .review import load
from .roles import templates

VERB_FORMS = {
    "paśyati": ("see", "seen"),
    "rakṣati": ("protect", "protected"),
    "smarati": ("remember", "remembered"),
    "vandate": ("greet", "greeted"),
    "pṛcchati": ("ask", "asked"),
    "anugacchati": ("follow", "followed"),
}


def probes(*, plain=False):
    """Compare equivalent and role-reversed alternatives with the same voice and lexicon."""
    for r in chain(templates(), templates(cross=True)):
        base, participle = VERB_FORMS[r["verb"]]
        for style, verb, swap in (
            ("active", f"does {base}", False),
            ("passive", f"is {participle} by", True),
        ):
            a, b = (r["b"], r["a"]) if swap else (r["a"], r["b"])
            row = {
                "id": r["id"],
                "pair": r["pair"],
                "style": style,
                "reference": r["right"],
                "correct": f"{a[0].upper() + a[1:]} {verb} {b}.",
                "reversed": f"{b[0].upper() + b[1:]} {verb} {a}.",
            }
            if plain:
                # Exploratory control after the initial voice contrast.
                for key in ("reference", "correct", "reversed"):
                    row[key] = row[key].removesuffix(".").casefold()
            yield row


def outputs(study):
    steps = [(s, k) for k in (384, 512, 256, 128) for s in ("e1", "e2")]
    study.params["order"] = steps
    files = [study.predictions(s, k) for s, k in steps]
    candidates = list(zip(*files, strict=True))
    return {
        "e1": files[0],
        "e2": files[1],
        "collapse": list(map(collapse, files[0])),
        "repeat_2": [cascade(c[:2])[0] for c in candidates],
        "repeat_8": [cascade(c)[0] for c in candidates],
        "early_20": [cascade(c, threshold=0.2)[0] for c in candidates],
    }


def embeddings(study, texts):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(study.params["threads"])
    torch.manual_seed(SEED)
    path = study.hf_dir("e5")
    study.params["encoders"] = {"e5": encoder_specs(study)["e5"]}
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    vocab = list(dict.fromkeys(texts))

    def load_model():
        return AutoModel.from_pretrained(path, local_files_only=True).to("cpu").eval()

    vectors, truncated = encode(study, load_model, tok, "e5", "content_en", vocab)
    vectors = normalize(vectors, copy=False)
    return dict(zip(vocab, vectors, strict=True)), {"unique": len(vocab), "truncated": truncated}


def similarity(a, b, vectors):
    return float(np.dot(vectors[a], vectors[b]))


def lexical_metrics(sentence=False):
    return {"chrf": CHRF(), "chrfpp": CHRF(word_order=2), "bleu": BLEU(effective_order=sentence)}


def role_scores(contrasts, vectors):
    metrics = lexical_metrics(sentence=True)
    records = []
    for r in contrasts:
        a, b, ref = r["correct"], r["reversed"], r["reference"]
        delta = {
            k: m.sentence_score(a, [ref]).score - m.sentence_score(b, [ref]).score for k, m in metrics.items()
        }
        delta["e5"] = similarity(a, ref, vectors) - similarity(b, ref, vectors)
        records.append({**r, "margins": delta})
    result = {}
    for key in (*metrics, "e5"):
        vals = {}
        result[key] = {}
        for voice in ("active", "passive"):
            sample = [r for r in records if r["style"] == voice]
            pairs = [r["pair"] for r in sample]
            v = np.array([r["margins"][key] for r in sample])
            vals[voice] = (v > 1e-8).astype(int)
            result[key][voice] = {
                "n": len(v),
                "correct": int((v > 1e-8).sum()),
                "ties": int((abs(v) <= 1e-8).sum()),
                "reversed": int((v < -1e-8).sum()),
                "median_margin": float(np.median(v)),
            }
        result[key]["passive_minus_active"] = paired_mean(vals["passive"] - vals["active"], pairs)
    return result, records


def corpus_draws(metric, hyps, refs, works, draws):
    """Match the point estimate and recompute each metric from pooled corpus counts."""
    raw = np.asarray(metric._extract_corpus_statistics(hyps, [refs]), dtype=np.int64)
    by_work = np.stack([raw[idx].sum(0) for idx in groups(works).values()])

    def score(stats):
        return float(metric._compute_score_from_stats(stats).score)

    estimate = score(by_work.sum(0))
    if abs(estimate - metric.corpus_score(hyps, [refs]).score) > 1e-9:
        raise ValueError("Corpus statistics disagree with the public SacreBLEU API")
    estimates = np.array([score(work) for work in by_work[draws].sum(1)])
    return estimate, estimates


def names_found(text, names):
    surface = " " + key_text(text, True) + " "
    return [int(" " + name + " " in surface) for name in names]


def evidence(texts, refs, names, works, vectors):
    neg = np.array([bool(NEGATIVE.search(t)) for t in refs])
    pred = np.array([int(bool(NEGATIVE.search(t))) for t in texts])
    similar = np.array([similarity(a, b, vectors) for a, b in zip(texts, refs, strict=True)])
    result = {
        "e5": (similar, works),
        "negative_when_present": (pred[neg], works[neg]),
        "negative_when_absent": (pred[~neg], works[~neg]),
    }
    for key in ("names", "names_filtered"):
        hits, labels = [], []
        for book, t, mentions in zip(works, texts, names, strict=True):
            if key == "names_filtered":
                if len(mentions) > 10:
                    continue
                mentions = [name for name in mentions if len(name) > 1]
            hits.extend(names_found(t, mentions))
            labels.extend([book] * len(mentions))
        result[key] = (np.array(hits), np.array(labels))
    return result


DEFAULT_PAIRS = (("early_20", "e1"), ("early_20", "repeat_8"), ("collapse", "e1"))


def compare(translations, refs, names, works, vectors, *, pairs=DEFAULT_PAIRS):
    rng = np.random.default_rng(SEED)
    n = len(set(works))
    draws = rng.integers(n, size=(2000, n))
    result, samples, obs, rows = {}, {}, {}, [{"i": i} for i in range(len(refs))]
    for key, texts in translations.items():
        print(f"Scoring {key}", flush=True)
        result[key] = {"empty": sum(not t.strip() for t in texts)}
        samples[key] = {}
        for name, m in lexical_metrics().items():
            score, scores = corpus_draws(m, texts, refs, works, draws)
            samples[key][name] = scores
            result[key][name] = score
        obs[key] = evidence(texts, refs, names, works, vectors)
        for name, (values, _) in obs[key].items():
            result[key][name] = {"mean": float(values.mean()), "n": len(values)}
            if name != "e5":
                result[key][name]["count"] = int(values.sum())
        for i, t in enumerate(texts):
            rows[i][key] = {
                "e5": float(obs[key]["e5"][0][i]),
                "names": sum(names_found(t, names[i])),
                "negative": bool(NEGATIVE.search(t)),
            }
    deltas = {}
    for a, b in pairs:
        record = {}
        for name in samples[a]:
            record[name] = {
                "delta": result[a][name] - result[b][name],
                "ci95": interval(samples[a][name] - samples[b][name]),
            }
        for name, (values, labels) in obs[a].items():
            record[name] = paired_mean(values - obs[b][name][0], labels)
        keep = np.array(
            [bool(x.strip() and y.strip()) for x, y in zip(translations[a], translations[b], strict=True)]
        )
        similarity_delta = obs[a]["e5"][0] - obs[b]["e5"][0]
        record["e5_both_nonempty"] = paired_mean(similarity_delta[keep], works[keep])
        record["e5_wins"] = int((similarity_delta > 1e-8).sum())
        record["e5_losses"] = int((similarity_delta < -1e-8).sum())
        deltas[f"{a}_minus_{b}"] = record
    return {"systems": result, "comparisons": deltas}, rows


def run(study):
    study.params.update(
        {
            "threads": 2,
            "draws": 2000,
            "ner": "dslim/distilbert-NER",
            "voices": ["active", "passive"],
            "additional_control": "casefold and remove final period on both sides",
            "cosine": "uncentered, query prefix on both sides, blank answers included",
            "roles_tolerance": 1e-8,
            "threshold": 0.2,
        }
    )
    translations = outputs(study)
    refs = [r["en"] for r in study.validation]
    works = np.array([r["work"] for r in study.validation])
    # Reuse the exact recognition task and cache of C6b, including its 80 train contexts.
    items, _, _ = load(study)
    records = ner(study, [x["english"] for x in items.values()] + refs)[len(items) :]
    names = [
        sorted({key_text(m["text"], True) for m in r["mentions"] if m["type"] == "PER"} - {""})
        for r in records
    ]
    contrasts = list(probes())
    vectors, counts = embeddings(
        study,
        chain(
            refs,
            *translations.values(),
            (r[k] for r in contrasts for k in ("reference", "correct", "reversed")),
        ),
    )
    summary, rows = compare(translations, refs, names, works, vectors)
    summary["embedding_inputs"] = counts
    summary["role_test"], roles = role_scores(contrasts, vectors)
    study.rows("role-test", roles)
    plain = list(probes(plain=True))
    control, control_counts = embeddings(
        study, (r[k] for r in plain for k in ("reference", "correct", "reversed"))
    )
    summary["plain_inputs"] = control_counts
    summary["role_test_plain"], sensitivity = role_scores(plain, control)
    study.rows("role-test-plain", sensitivity)
    study.rows(
        "signals",
        (
            {"id": r["id"], "name_count": len(n), **row}
            for r, n, row in zip(study.validation, names, rows, strict=True)
        ),
    )
    for key, data in summary["systems"].items():
        study.metrics[key + "_e5"] = data["e5"]["mean"]
        study.metrics[key + "_names"] = data["names"]["mean"]
        study.metrics[key + "_bleu"] = data["bleu"]
    main = summary["comparisons"]["early_20_minus_e1"]
    study.notes.append(
        f"Остановка при 20% против E1. На {len(refs)} строках разница chrF2 "
        f"{main['chrf']['delta']:+.4f}, chrF++ {main['chrfpp']['delta']:+.4f}, "
        f"BLEU {main['bleu']['delta']:+.4f}, косинуса E5 {main['e5']['delta']:+.5f}. "
        f"Доля совпавших имён изменилась на {100 * main['names']['delta']:+.2f} п. п."
    )
    return summary
