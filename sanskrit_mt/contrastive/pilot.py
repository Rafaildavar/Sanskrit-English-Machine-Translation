"""Train-only inputs for the paired P2 and P3 RAG pilots."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
TRAIN_REV = "12d9143a9f483116e68791fa7f683f52ba60199c"
TRAIN_SHA = "114654039752d4e720eb0b59c53f32698f9186c76574217ce7cc4db4df0999f5"
TRAIN_URL = (
    "https://huggingface.co/datasets/buddhist-nlp/mitrasamgraha-released-data-only/"
    f"resolve/{TRAIN_REV}/data/train-00000-of-00001.parquet"
)
# Order and row counts in this exact Parquet. Derived from the 49 train TSVs
# of dharmamitra/mitrasamgraha-dataset at a792673ced11e4cf73a6cccfdedae6b09c3f4e09.
# The seven malformed TSV lines without a tab are absent from this release.
TRAIN_WORKS = (
    ("GP12agp_bi_u", 14207, "purana"),
    ("GSP30tantralu2", 4550, "religious"),
    ("G14garsa-eng", 4436, "religious"),
    ("GE07hv_conpu", 7468, "epic"),
    ("GE07mbh-ganguly", 90789, "epic"),
    ("GK16dkavy", 417, "poetry"),
    ("GK19kaku", 424, "poetry"),
    ("GK19meghd", 103, "poetry"),
    ("GK19ragh", 488, "poetry"),
    ("GK21sokss", 12515, "poetry"),
    ("GP12sivap", 19136, "purana"),
    ("GP12skp", 67176, "purana"),
    ("GP12visnup", 3574, "purana"),
    ("GS38kautil", 5346, "treatise"),
    ("GS40susruta", 10233, "treatise"),
    ("GSD36manubhau", 19919, "treatise"),
    ("GSD36manu", 1384, "religious"),
    ("GSD36visnu", 2831, "religious"),
    ("GSD37apastd_u", 307, "vedic"),
    ("GSD37gautdh_u", 518, "vedic"),
    ("GSP27yogva", 25801, "religious"),
    ("GSP28tantrava", 6171, "treatise"),
    ("GSP29nyamanu", 7763, "treatise"),
    ("GSP31iskamatu", 606, "treatise"),
    ("GSP33jimuvi", 1756, "religious"),
    ("GSP33vacbhamu", 1350, "treatise"),
    ("GSP36sadha", 1755, "treatise"),
    ("GV00avs", 2822, "vedic"),
    ("GV00samavedu", 1343, "vedic"),
    ("GV01rvh", 11645, "vedic"),
    ("GV03sb", 6193, "vedic"),
    ("GV05chupsau", 5109, "treatise"),
    ("GVKyajurvedu", 7501, "vedic"),
    ("GVsyajurvedu", 1776, "vedic"),
    ("Kv", 5052, "religious"),
    ("Ppdhp", 842, "religious"),
    ("T04bsa047", 873, "treatise"),
    ("T04tatpa", 17186, "treatise"),
    ("T04tat", 981, "treatise"),
    ("T06bsa018", 20, "treatise"),
    ("T06bsa065", 151, "treatise"),
    ("T06sthmavt1", 888, "treatise"),
    ("T06sthmavt_u", 2601, "treatise"),
    ("T06sthtvbh", 635, "treatise"),
    ("T06vasvvmsu", 162, "treatise"),
    ("T06vmvkbh_u", 630, "treatise"),
    ("T07vakobhau", 10827, "treatise"),
    ("T07vakobhku", 598, "treatise"),
    ("T09hjatm", 2683, "treatise"),
)
GENRES = sorted({g for _, _, g in TRAIN_WORKS})
COHORTS = ("p2_120", "p3_60")


def sha_file(file):
    with Path(file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_parquet(path):
    import time
    import urllib.request

    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        for attempt in range(4):
            try:
                tmp = path.with_suffix(".part")
                urllib.request.urlretrieve(TRAIN_URL, tmp)
                if sha_file(tmp) != TRAIN_SHA:
                    raise ValueError("Unexpected train parquet SHA-256")
                tmp.replace(path)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    if sha_file(path) != TRAIN_SHA:
        raise ValueError("Use the pinned train parquet or pass a prepared CSV")
    return path


def read_train(path):
    """Use the team's CSV when supplied, otherwise reconstruct from the pinned train."""
    path = Path(path)
    keep = ["sentence_id", "document_id", "genre", "source_text", "target_text"]
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "split" in df and not df.split.str.strip().str.lower().eq("train").all():
            raise ValueError("Only train rows can be used here")
        if "document_group_id" not in df:
            df["document_group_id"] = df.document_id
        df = df[keep + ["document_group_id"]].copy()
    else:
        df = pd.read_parquet(get_parquet(path), columns=["sanskrit", "english"])
        df = df.rename(columns={"sanskrit": "source_text", "english": "target_text"}).fillna("")
        work, counts, genre = zip(*TRAIN_WORKS)
        df["document_id"] = np.repeat(work, counts)
        df["document_group_id"] = df.document_id
        df["genre"] = np.repeat(genre, counts)
        df["sentence_id"] = [
            f"train:{w}:{i:06d}" for w, n, _ in TRAIN_WORKS for i in range(1, n + 1)
        ]
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    df["genre"] = df.genre.str.lower()
    if not df.sentence_id.str.startswith("train:").all() or not df.sentence_id.is_unique:
        raise ValueError("Expected distinct train:... sentence IDs")
    if path.suffix.lower() == ".csv":
        # Match P2's hierarchy if the supplied table has missing work groups.
        unknown = {"", "unknown", "none", "nan", "na", "n/a"}
        fallback = ("doc::" + df.document_id).mask(
            df.document_id.str.lower().isin(unknown), "sentence::" + df.sentence_id
        )
        df["document_group_id"] = ("group::" + df.document_group_id).mask(
            df.document_group_id.str.lower().isin(unknown), fallback
        )
    if set(df.genre) != set(GENRES):
        raise ValueError(f"Expected {GENRES}, got {sorted(df.genre.unique())}")
    df = df[df.source_text.ne("") & df.target_text.ne("")].reset_index(drop=True)
    if path.suffix.lower() != ".csv" and len(df) != 391533:
        raise ValueError("Unexpected number of nonempty pairs")
    return df


def clean_p3(value):
    """P3 cell 7, preserving the order of its four substitutions."""
    s = unicodedata.normalize("NFC", value).strip()
    s = re.sub(r"^\s*SECTION\s+[IVXLCDM0-9]+\s*(?:\([^)]*\))?\s*[:.\-]?\s*", "", s, flags=re.I)
    s = re.sub(r"^\s*(?:\(\d+\)|\d+[.)])\s*", "", s)
    s = re.sub(r"\s*(?:\|\|\s*\d+\s*\|\||//\s*[^/]{1,100}\s*//)\s*$", "", s)
    s = re.sub(r"(?<=[A-Za-zāīūṛṝḷḹṃḥṅñṭḍṇśṣ])\d+(?=\s|$|[.,;:!?])", "", s)
    return re.sub(r"\s+", " ", s).strip()


def select_panels(raw, per_genre=20, seed=SEED):
    """The first ten per group reproduce P3 dev before any retrieval filter."""
    clean = raw.copy()
    for col in ("source_text", "target_text"):
        clean[col] = clean[col].map(clean_p3)
    clean = clean[clean.source_text.ne("") & clean.target_text.ne("")].copy()
    groups = list(clean.groupby("genre", sort=True))
    ids = [g.sample(n=per_genre, random_state=seed).index for _, g in groups]
    dev = pd.Index(np.concatenate([ix[:10] for ix in ids]))
    if per_genre < 10 or not dev.equals(
        pd.Index(np.concatenate([g.sample(n=10, random_state=seed).index for _, g in groups]))
    ):
        raise ValueError("P3 dev selection changed")
    expanded = pd.Index(np.concatenate(ids))
    p2_pool = raw.loc[~raw.index.isin(expanded)]
    p3_pool = clean.loc[
        ~clean.index.isin(dev) & ~clean.document_id.str.contains("GK19rag", case=False)
    ]
    return {
        "p2_120": (raw.loc[expanded], p2_pool),
        "p3_60": (clean.loc[dev], p3_pool),
    }


def p3_smoke_panel(full, seed=SEED):
    """Recreate P3's optional 12-query, 600-candidate smoke test from its full split."""
    dev, pool = full
    queries = dev.groupby("genre", sort=True).head(2)
    restored = dev[~dev.document_id.str.contains("GK19rag", case=False)]
    restored = restored[~restored.sentence_id.isin(queries.sentence_id)]
    pool = pd.concat([pool, restored]).sort_index()
    pool["work_id"] = pool.document_id.str.replace(
        r"(?i)([_-](train|test|valid|validation|dev|licen[cs]e|cc[-_]?by.*))+$", "", regex=True
    )
    chosen = []
    for _, group in pool.groupby("genre", sort=True):
        buckets = [
            work.sample(frac=1, random_state=seed).index.to_list()
            for _, work in group.groupby("work_id", sort=True)
        ]
        n = min(len(group), 100)
        while n:
            for bucket in buckets:
                if bucket and n:
                    chosen.append(bucket.pop())
                    n -= 1
    return queries, pool.loc[chosen].drop(columns="work_id")


def deva(text):
    from indic_transliteration import sanscript

    text = unicodedata.normalize("NFC", text).strip()
    if re.search("[\u0900-\u097f]", text):
        return text
    return sanscript.transliterate(text, sanscript.IAST, sanscript.DEVANAGARI)


def chargrams(s, width=5):
    return {s[i : i + width] for i in range(len(s) - width + 1)}


def twin_pair(left, right):
    """P2's normalized equality or symmetric character containment."""
    x, y = [re.sub(r"[^\u0900-\u097F0-9]", "", deva(s).lower()) for s in (left, right)]
    if x == y and x:
        return True
    a, b = chargrams(x), chargrams(y)
    overlap = len(a & b)
    return overlap >= 18 and overlap >= 0.85 * min(len(a), len(b))


def ranked_five(query, pool, sims, panel):
    if not np.isfinite(sims).all() or len(pool) != len(sims):
        raise ValueError("Invalid retrieval scores")
    idx = np.arange(len(pool))
    if panel == "p2_120":
        idx = idx[pool.document_group_id.to_numpy() != query.document_group_id]
    elif panel != "p3_60":
        raise ValueError(panel)
    matches = []
    skipped = 0
    for i in idx[np.argsort(-sims[idx])]:
        row = pool.iloc[i]
        twin = twin_pair(query.source_text, row.source_text)
        if panel == "p2_120" and twin:
            skipped += 1
            continue
        matches.append({"id": row.sentence_id, "cosine": float(sims[i]), "twin": twin})
        if len(matches) == 5:
            return matches, skipped
    raise ValueError(f"Insufficient eligible neighbours for {query.sentence_id}")


def freeze_neighbors(panels, vectors, index, input_sha):
    """Store ranks and IDs only. Matrix uses integer offsets into normalized sources."""
    bundle = {"train_sha256": input_sha, "seed": SEED, "panels": {}}
    for panel, (queries, pool) in panels.items():
        poi = np.array([index[s] for s in pool.source_text], dtype=np.int32)
        qoi = np.array([index[s] for s in queries.source_text], dtype=np.int32)
        if set(queries.sentence_id) & set(pool.sentence_id):
            raise ValueError("Pilot leaked into its pool")
        rows = []
        # Equivalent to P3's pool_vec @ dev_vector. Reuse the matrix between queries.
        pool_vec = vectors[poi]
        for q, j in zip(queries.itertuples(), qoi, strict=True):
            neighbors, skipped = ranked_five(q, pool, pool_vec @ vectors[j], panel)
            rows.append({"id": q.sentence_id, "neighbors": neighbors, "skipped_twins": skipped})
        del pool_vec
        bundle["panels"][panel] = {
            "pool_size": len(pool),
            "queries": rows,
            "source_hash": digest(queries.source_text.tolist()),
        }
    return bundle
