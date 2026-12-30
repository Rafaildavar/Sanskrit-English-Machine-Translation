"""Chunked CPU teacher forcing shared by the new lexical and sentence contrasts."""

import gc
from importlib.metadata import version
from itertools import batched
import math

from ..config import fingerprint, read_json, write_json
from .inference import prepare_nllb
from .roles import log_probabilities


def score(study, system, queries):
    get_model, tok = prepare_nllb(study, system)
    packages = {k: version(k) for k in ("torch", "transformers", "peft")}
    root = study.base / "role-scores"
    root.mkdir(exist_ok=True)
    prefix = ["paired-v1", study.code, system, study.params, study.inputs, packages]
    unique = list(dict.fromkeys(queries))
    table = {}
    for chunk in batched(unique, 256):
        path = root / (fingerprint([prefix, chunk]) + ".json")
        if not path.exists():
            values = log_probabilities(get_model(), tok, chunk, batch_size=study.params["batch"])
            tmp = path.with_suffix(".tmp")
            write_json(tmp, values)
            tmp.replace(path)
        for key, (prob, n) in zip(chunk, read_json(path), strict=True):
            if not math.isfinite(prob) or prob > 0 or n < 1:
                raise ValueError("Unexpected cached log probability or token count")
            table[key] = (prob, n)
        print(f"{study.code} {system} scores {len(table)}/{len(unique)}", flush=True)
    study.inputs[system + "-queries"] = fingerprint(unique)
    study.inputs[system + "-scores"] = fingerprint(list(table.values()))
    del get_model, tok
    gc.collect()
    return table
