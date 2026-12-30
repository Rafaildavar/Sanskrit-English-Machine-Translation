"""C2. Token counts and bilingual sentence matching. No generation or prompt construction."""

from collections import defaultdict
import gc
from importlib.metadata import version
from itertools import batched
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize as unit_length

from ..config import fingerprint, read_json, write_json
from .audit import fair_alarms, variants
from .common import SEED, ascii_text, groups, paired_mean
from .inference import configure, prepare_nllb


def fertility(tok, texts):
    """Count subword pieces without tags per whitespace unit containing a letter."""
    words = np.array([sum(any(c.isalpha() for c in w) for w in t.split()) for t in texts])
    lengths, unknown = [], []
    for subset in batched(texts, 128):
        encoded = tok(list(subset), add_special_tokens=False, verbose=False).input_ids
        lengths.extend(map(len, encoded))
        unknown.extend(ids.count(tok.unk_token_id) for ids in encoded)
    return np.array(lengths), words, np.array(unknown)


def token_report(values, indices):
    lens, words, unk = (x[indices] for x in values)
    return {
        "n": len(lens),
        "tokens": int(lens.sum()),
        "words": int(words.sum()),
        "pieces_per_word": float(lens.sum() / words.sum()),
        "mean_length": float(lens.mean()),
        "p95": float(np.quantile(lens, 0.95)),
        "unknown": int(unk.sum()),
        "over_254": int((lens > 254).sum()),
    }


def encode(study, get_model, tok, name, side, texts):
    import torch

    key = fingerprint(
        [name, side, texts, study.params["encoders"][name], version("torch"), version("transformers")]
    )
    root = study.base / "embeddings"
    root.mkdir(exist_ok=True)
    path = root / (key + ".npy")
    if path.exists() and path.with_suffix(".json").exists():
        matrix = np.load(path, allow_pickle=False)
        if matrix.shape[0] != len(texts) or not np.isfinite(matrix).all():
            raise ValueError(f"Bad cached matrix {name} {side}")
        return matrix, read_json(path.with_suffix(".json"))["truncated"]
    is_e5 = name == "e5"
    model = get_model()
    width = model.config.hidden_size if is_e5 else model.config.d_model
    matrix = np.empty((len(texts), width), dtype=np.float32)
    truncated = 0
    with torch.inference_mode():
        for k, idx in enumerate(batched(sorted(range(len(texts)), key=lambda i: len(texts[i])), 16)):
            source = [("query: " if is_e5 else "") + texts[i] for i in idx]
            kwargs = {"padding": True, "return_tensors": "pt", "verbose": False}
            inputs = (
                tok(text_target=source, **kwargs) if (not is_e5 and side == "en") else tok(source, **kwargs)
            )
            if inputs.input_ids.shape[1] > 512:
                truncated += int((inputs.attention_mask.sum(1) > 512).sum())
                kwargs.update(truncation=True, max_length=512)
                inputs = (
                    tok(text_target=source, **kwargs)
                    if (not is_e5 and side == "en")
                    else tok(source, **kwargs)
                )
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs.attention_mask.unsqueeze(2)
            result = (hidden * mask).sum(1) / mask.sum(1)
            if not torch.isfinite(result).all():
                raise FloatingPointError(f"Nonfinite {name} embedding")
            matrix[list(idx)] = result.numpy()
            if k % 100 == 0:
                print(f"{name} {side} {k * 16}/{len(texts)}", flush=True)
    if truncated:
        print(f"{name} {side} >512: {truncated}", flush=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, matrix, allow_pickle=False)
    tmp.replace(path)
    write_json(path.with_suffix(".json"), {"truncated": truncated})
    return matrix, truncated


def gold_sets(rows):
    """Accept identical-source alternatives and exact text duplicates of valid targets."""
    by_text, by_source = defaultdict(set), defaultdict(set)
    for i, r in enumerate(rows):
        by_text[r["en"]].add(i)
        by_source[r["deva"].casefold()].add(r["en"])
    return [sorted(set().union(*(by_text[t] for t in by_source[r["deva"].casefold()]))) for r in rows]


def rank(matrix, start, gold, books, tie):
    """Ranks by descending score with an independent, seeded tie order."""
    for offset, scores in enumerate(matrix):
        i = start + offset
        truth = gold[i]
        best = max(scores[truth])
        best_tie = min(tie[j] for j in truth if scores[j] == best)
        above = (scores > best) | ((scores == best) & (tie < best_tie))
        local = np.where(books == books[i])[0]
        inside = [j for j in truth if books[j] == books[i]]
        top = max(scores[inside])
        local_tie = min(tie[j] for j in inside if scores[j] == top)
        ahead = (scores[local] > top) | ((scores[local] == top) & (tie[local] < local_tie))
        yield 1 + int(above.sum()), 1 + int(ahead.sum())


def rank_metrics(ranks):
    return {
        "n": len(ranks),
        "top1": int((ranks == 1).sum()),
        "recall1": float((ranks == 1).mean()),
        "recall5": float((ranks <= 5).mean()),
        "mrr": float((1 / ranks).mean()),
        "median_rank": float(np.median(ranks)),
    }


def top_indices(matrix, tie):
    """Return one top target per row, with the same seeded tie priority as rank()."""
    top = matrix == matrix.max(axis=1, keepdims=True)
    return np.where(top, tie, len(tie)).argmin(axis=1)


def concentration(indices, books):
    counts = np.bincount(indices, minlength=len(books))
    return {
        "distinct_targets": int((counts > 0).sum()),
        "most_popular": int(counts.max()),
        "ten_most_popular": int(np.sort(counts)[-10:].sum()),
        "other_work": int((books[indices] != books).sum()),
    }


def controls(rows, source, target, allowed=39):
    """C8 follow-up. Score source/target mismatches without retrieving a replacement."""
    catalog = {r["en"]: i for i, r in enumerate(rows)}
    altered = list(variants(rows))
    margin = -np.einsum("ij,ij->i", source, target)
    out = {}
    for key in ("same_work", "close_length"):
        ids = [catalog[row[key]] for row in altered]
        wrong = -np.einsum("ij,ij->i", source, target[ids])
        fair = fair_alarms(margin, wrong, allowed)
        out[key] = {
            "n": len(rows),
            "unchanged_budget": allowed,
            "recall": float(fair.mean()),
            "auc": float(roc_auc_score([0] * len(rows) + [1] * len(rows), np.r_[margin, wrong])),
            "paired_correct": float((wrong > margin).mean()),
            "ties": int((wrong == margin).sum()),
        }
    return out


def encoder_specs(study):
    spec = study.config["model"]
    return {
        "nllb": {
            "weights": spec["weights_sha256"],
            "pool": "masked mean",
            "dtype": "float16",
            "prefix": "language",
            "batch": 16,
            "limit": 512,
        },
        "e5": {
            "weights": study.sources["public"]["e5/model.safetensors"]["sha256"],
            "pool": "masked mean",
            "dtype": "float32",
            "prefix": "query: ",
            "batch": 16,
            "limit": 512,
        },
    }


def sources(study):
    configure()
    rows = study.validation
    study.params["encoders"] = encoder_specs(study)
    return {
        "deva": [r["deva"] for r in rows],
        "iast": [r["sa"] for r in rows],
        "ascii": [ascii_text(r["sa"]) for r in rows],
        "en": [r["en"] for r in rows],
    }


def held_out_means(matrix, target, books):
    """Center both sides on other works only, even when ranking the complete pool."""
    cache = {}
    for book, idx in groups(books).items():
        other = books != book
        if not other.any():
            raise ValueError("Centering needs more than one work")
        cache[book] = (matrix[other].mean(0), target[other].mean(0))

    def batch(i, j):
        labels = books[i:j]
        result = np.empty((len(labels), len(target)), dtype=np.float32)
        for book, idx in groups(labels).items():
            src_center, tgt_center = cache[book]
            result[idx] = unit_length(matrix[i:j][idx] - src_center) @ unit_length(target - tgt_center).T
        return result

    return batch


def representations(study, name, texts):
    """Yield one matrix at a time. Avoid reloading weights on a completed cache."""
    from transformers import AutoModel, AutoTokenizer
    from ..nllb import pinned_model, tokenizer_for

    if name == "e5":
        path = study.hf_dir("e5")
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    else:
        path = pinned_model(study.config, study.work)
        tok = tokenizer_for(study.config, path)
        study.params.update({"model": study.config["model"], "dtype": "float16", "threads": 4})
    model = None

    def get_model():
        nonlocal model
        if model is None:
            if name == "e5":
                model = AutoModel.from_pretrained(path, local_files_only=True).to("cpu").eval()
            else:
                base_model, _ = prepare_nllb(study, "b0")
                model = base_model().get_encoder()
                del base_model
                gc.collect()
        return model

    for side in ("en", "deva", "iast", "ascii"):
        if name == "nllb" and side not in ("en", "deva"):
            yield tok, side, None, None
        else:
            matrix, truncated = encode(study, get_model, tok, name, side, texts[side])
            yield tok, side, matrix, truncated
            del matrix
    del model
    gc.collect()


def run(study):
    texts = sources(study)
    rows = study.validation
    books = np.array([r["work"] for r in rows])
    strata = groups(books)
    groupings = {field: groups([r[field] for r in rows]) for field in ("period", "genre", "translator")}
    gold = gold_sets(rows)
    tie = np.random.default_rng(SEED).permutation(len(rows))
    strict = [i for i, r in enumerate(rows) if r["script"] == "iast"]
    single = [i for i, targets in enumerate(gold) if len(targets) == 1]
    study.params.update(
        {"centering": ["none", "pool", "other_works_deva"], "missing_pair_alarm_budget": 39, "draws": 2000}
    )
    result = {
        "tokens": {},
        "matches": {},
        "multi_gold": sum(len(g) > 1 for g in gold),
        "expected_random_r1": sum(map(len, gold)) / len(rows) ** 2,
        "truncated": {},
        "mismatch_detection": {},
    }
    positions = [{"id": r["id"], "work": r["work"]} for r in rows]
    ranks = {}

    def evaluate(label, batch):
        all_ranks = []
        winners = []
        for start in range(0, len(rows), 128):
            block = batch(start, start + 128)
            if not np.isfinite(block).all():
                raise ValueError(f"Bad similarity: {label}")
            all_ranks.extend(rank(block, start, gold, books, tie))
            winners.extend(top_indices(block, tie).tolist())
        values = np.array(all_ranks)
        ranks[label] = values[:, 0]
        correct = np.array([w in g for w, g in zip(winners, gold, strict=True)])
        if not np.array_equal(correct, ranks[label] == 1):
            raise ValueError(f"Top candidates and ranks disagree for {label}")
        stats = {
            "global": rank_metrics(values[:, 0]),
            "local": rank_metrics(values[:, 1]),
            "single_gold": rank_metrics(values[single, 0]),
            "concentration": concentration(winners, books),
            "books": {b: rank_metrics(values[idx, 0]) for b, idx in strata.items()},
            "strict_iast": rank_metrics(values[strict, 0]),
            "strata": {
                name: {b: rank_metrics(values[idx, 0]) for b, idx in strata_map.items()}
                for name, strata_map in groupings.items()
            },
        }
        result["matches"][label] = stats
        study.metrics[label + "_r1"] = stats["global"]["recall1"]
        for item, position in zip(positions, all_ranks, strict=True):
            item[label] = position
        print(label, stats["global"], flush=True)

    lengths = np.array([len(r["en"]) for r in rows])
    source = np.array([len(r["deva"]) for r in rows])
    with study.corpus.connect() as db:
        ratios = [
            len(row[0]) / len(row[1])
            for row in db.execute(
                "SELECT model_source, english FROM examples WHERE split='train' AND eligible_train=1 AND row_idx%53=0"
            )
        ]
    ratio = float(np.median(ratios))
    study.params["median_train_length_ratio"] = ratio
    evaluate("length", lambda i, j: -np.abs(source[i:j, None] / ratio - lengths[None, :]))
    lexical = [" ".join(re.findall("[a-z]+", ascii_text(t.lower()))) for t in texts["ascii"] + texts["en"]]
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 4), dtype=np.float32).fit_transform(lexical)
    target = tfidf[len(rows) :].T.tocsr()
    evaluate("letters", lambda i, j, x=tfidf, y=target: (x[i : min(j, len(rows))] @ y).toarray())
    del tfidf, target
    for name in ("e5", "nllb"):
        for tok, side, matrix, truncated in representations(study, name, texts):
            label = f"{name}_{side}"
            if matrix is not None:
                result["truncated"][label] = truncated
            if side == "en":
                target = matrix
                continue
            values = fertility(tok, texts[side])
            result["tokens"][label] = {
                "all": token_report(values, list(range(len(rows)))),
                "books": {k: token_report(values, idx) for k, idx in strata.items()},
                "strict_iast": token_report(values, strict),
                "strata": {
                    group: {b: token_report(values, idx) for b, idx in strata_map.items()}
                    for group, strata_map in groupings.items()
                },
            }
            if name == "nllb" and side != "deva":
                continue
            for centered in (False, True):
                a, b = (unit_length(mat - mat.mean(0) if centered else mat) for mat in (matrix, target))
                method = label + ("_center" if centered else "")
                evaluate(method, lambda i, j, x=a, y=b: x[i:j] @ y.T)
                result["mismatch_detection"][method] = controls(rows, a, b)
            if side == "deva":
                evaluate(label + "_other_works", held_out_means(matrix, target, books))
            del matrix, a, b
        del target, tok
        gc.collect()
    result["paired_recall"] = {}
    for a, b in (
        ("e5_deva", "e5_iast"),
        ("e5_deva", "e5_ascii"),
        ("e5_deva", "letters"),
        ("e5_deva_center", "e5_deva"),
        ("e5_deva_other_works", "e5_deva"),
        ("e5_deva_other_works", "e5_deva_center"),
        ("nllb_deva", "e5_deva"),
        ("nllb_deva_center", "nllb_deva"),
        ("nllb_deva_other_works", "nllb_deva"),
        ("e5_deva_center", "nllb_deva_center"),
        ("e5_deva_other_works", "nllb_deva_other_works"),
        ("e5_iast_center", "e5_ascii_center"),
    ):
        change = (ranks[a] == 1).astype(int) - (ranks[b] == 1).astype(int)
        result["paired_recall"][a + "_minus_" + b] = {
            **paired_mean(change, books),
            "gained": int((change > 0).sum()),
            "lost": int((change < 0).sum()),
        }
    study.rows("ranks", positions)
    study.notes.append(
        f"В пуле из {len(rows)} строк Recall@1 на деванагари у E5 "
        f"{study.metrics['e5_deva_r1']:.2%}, у NLLB {study.metrics['nllb_deva_r1']:.2%}. "
        "Это сопоставление предложений без генерации."
    )
    return result
