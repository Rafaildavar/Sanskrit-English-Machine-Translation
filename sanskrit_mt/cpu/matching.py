"""C2. Token counts and bilingual sentence matching. No generation or prompt construction."""

from collections import defaultdict
import gc
from importlib.metadata import version
from itertools import batched
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as unit_length

from ..config import fingerprint
from .common import SEED, ascii_text, groups, paired_mean
from .inference import configure, load_nllb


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


def encode(study, model, tok, name, side, texts):
    import torch

    key = fingerprint(
        [name, side, texts, study.params["encoders"][name], version("torch"), version("transformers")]
    )
    root = study.base / "embeddings"
    root.mkdir(exist_ok=True)
    path = root / (key + ".npy")
    if path.exists():
        return np.load(path, allow_pickle=False)
    is_e5 = name == "e5"
    width = model.config.hidden_size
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
    return matrix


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


def run(study):
    from transformers import AutoModel, AutoTokenizer

    configure()
    rows = study.validation
    books = np.array([r["work"] for r in rows])
    strata = groups(books)
    gold = gold_sets(rows)
    tie = np.random.default_rng(SEED).permutation(len(rows))
    texts = {
        "deva": [r["deva"] for r in rows],
        "iast": [r["sa"] for r in rows],
        "ascii": [ascii_text(r["sa"]) for r in rows],
        "en": [r["en"] for r in rows],
    }
    spec = study.config["model"]
    study.params["encoders"] = {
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
    result = {
        "tokens": {},
        "matches": {},
        "multi_gold": sum(len(g) > 1 for g in gold),
        "expected_random_r1": sum(map(len, gold)) / len(rows) ** 2,
    }
    positions = [{"id": r["id"], "work": r["work"]} for r in rows]
    ranks = {}

    def evaluate(label, batch):
        all_ranks = []
        for start in range(0, len(rows), 128):
            block = batch(start, start + 128)
            if not np.isfinite(block).all():
                raise ValueError(f"Bad similarity: {label}")
            all_ranks.extend(rank(block, start, gold, books, tie))
        values = np.array(all_ranks)
        ranks[label] = values[:, 0]
        stats = {
            "global": rank_metrics(values[:, 0]),
            "local": rank_metrics(values[:, 1]),
            "books": {b: rank_metrics(values[idx, 0]) for b, idx in strata.items()},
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
    path = study.hf_dir("e5")
    for name in ("e5", "nllb"):
        if name == "e5":
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModel.from_pretrained(path, local_files_only=True).to("cpu").eval()
        else:
            full, tok = load_nllb(study, "b0")
            model = full.get_encoder()
            del full
            gc.collect()
        target = encode(study, model, tok, name, "en", texts["en"])
        for side in ("deva", "iast", "ascii"):
            label = f"{name}_{side}"
            values = fertility(tok, texts[side])
            result["tokens"][label] = {
                "all": token_report(values, list(range(len(rows)))),
                "books": {k: token_report(values, idx) for k, idx in strata.items()},
                "strict_iast": token_report(values, [i for i, r in enumerate(rows) if r["script"] == "iast"]),
            }
            if name == "nllb" and side != "deva":
                continue
            matrix = encode(study, model, tok, name, side, texts[side])
            for centered in (False, True):
                a, b = (unit_length(mat - mat.mean(0) if centered else mat) for mat in (matrix, target))
                evaluate(label + ("_center" if centered else ""), lambda i, j, x=a, y=b: x[i:j] @ y.T)
            del matrix, a, b
        del target, tok, model
        gc.collect()
    result["paired_recall"] = {}
    for a, b in (
        ("e5_deva", "e5_iast"),
        ("e5_deva", "e5_ascii"),
        ("e5_deva", "letters"),
        ("nllb_deva", "e5_deva"),
        ("nllb_deva_center", "nllb_deva"),
    ):
        result["paired_recall"][a + "_minus_" + b] = paired_mean(
            (ranks[a] == 1).astype(int) - (ranks[b] == 1).astype(int), books
        )
    study.rows("ranks", positions)
    study.notes.append(
        f"В пуле из {len(rows)} строк Recall@1 на деванагари у E5 "
        f"{study.metrics['e5_deva_r1']:.2%}, у NLLB {study.metrics['nllb_deva_r1']:.2%}. "
        "Это сопоставление предложений без генерации."
    )
    return result
