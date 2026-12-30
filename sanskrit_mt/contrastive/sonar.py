"""Recompute the two frozen sets of five neighbours with the original SONAR."""

import json
import os
import time
from pathlib import Path

import numpy as np

from .pilot import (
    deva,
    digest,
    freeze_neighbors,
    p3_smoke_panel,
    read_train,
    select_panels,
    sha_file,
)


def sonar_embeddings(texts, cache):
    import torch
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("Enable GPU in Kaggle")
    print("SONAR", torch.cuda.get_device_name(), len(texts), "unique sentences", flush=True)
    tag = digest(texts)[:20]
    cache = Path(cache) / tag
    cache.mkdir(parents=True, exist_ok=True)
    model = TextToEmbeddingModelPipeline(
        encoder="text_sonar_basic_encoder",
        tokenizer="text_sonar_basic_encoder",
        device=torch.device("cuda"),
        dtype=torch.float32,
    )
    model.eval()
    matrix = np.lib.format.open_memmap(
        cache / "vectors.npy", mode="w+", dtype="float32", shape=(len(texts), 1024)
    )
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(texts), 2048):
            end = min(start + 2048, len(texts))
            path = cache / f"{start}.npy"
            if path.exists():
                v = np.load(path, allow_pickle=False)
            else:
                v = model.predict(texts[start:end], source_lang="san_Deva", batch_size=64)
                v = v.detach().float().cpu().numpy()
                v = v / np.linalg.norm(v, axis=1, keepdims=True)
                np.save(path.with_suffix(".part.npy"), v)
                os.replace(path.with_suffix(".part.npy"), path)
            if v.shape != (end - start, 1024) or not np.allclose(
                np.linalg.norm(v, axis=1), 1, atol=1e-4
            ):
                raise ValueError(f"Bad vectors in {path}")
            matrix[start:end] = v
            if (start // 2048) % 4 == 0 or end == len(texts):
                print(
                    f"SONAR {end}/{len(texts)} after {time.monotonic() - started:.1f}s", flush=True
                )
    matrix.flush()
    return matrix


def make_bundle(path, cache, out):
    train = read_train(path)
    panels = select_panels(train)
    idx = {}
    norm = {}
    for key, (queries, pool) in panels.items():
        print(key, len(queries), "queries against", len(pool), "train pairs", flush=True)
        for series in (pool.source_text, queries.source_text):
            for src in series:
                if src not in idx:
                    text = deva(src)
                    if not text:
                        raise ValueError("Empty SONAR input")
                    idx[src] = norm.setdefault(text, len(norm))
    texts = list(norm)
    del norm
    vectors = sonar_embeddings(texts, cache)
    bundle = freeze_neighbors(panels, vectors, idx, sha_file(path))
    smoke = {"p3_60": p3_smoke_panel(panels["p3_60"])}
    bundle["smoke_p3"] = freeze_neighbors(smoke, vectors, idx, sha_file(path))["panels"]["p3_60"]
    bundle["sonar"] = {
        "model": "text_sonar_basic_encoder",
        "language": "san_Deva",
        "dtype": "float32",
        "unique": len(texts),
        "texts_sha256": digest(texts),
        "k": 5,
    }
    Path(out).write_text(json.dumps(bundle, ensure_ascii=False, indent=2))
    print("Saved", out, digest(bundle), flush=True)
