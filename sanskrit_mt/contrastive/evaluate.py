"""Paired, all-rows accounting for a train-only decoding pilot."""

import json
import math
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF

from .decode import ARMS, dump_atomic
from .pilot import SEED, digest
from .prompts import output_flags

CHRF_SENT = CHRF(char_order=6, word_order=0, beta=2)
BLEURT_URL = "https://storage.googleapis.com/bleurt-oss-21/BLEURT-20.zip"


def get_scorer(cache, examples=None):
    """Use the original Google BLEURT-20 scorer and checkpoint, as in P2/P3."""
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    from bleurt import score as bleurt_score

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    ckpt = cache / "BLEURT-20"
    if not (ckpt / "bleurt_config.json").is_file() or not (ckpt / ".ready").is_file():
        archive = cache / "BLEURT-20.zip"
        for attempt in range(3):
            try:
                if not archive.exists() or archive.stat().st_size != 2140294207:
                    print("Downloading Google BLEURT-20", flush=True)
                    urllib.request.urlretrieve(BLEURT_URL, archive)
                with zipfile.ZipFile(archive) as z:
                    if not all(
                        Path(f).parts[0] == "BLEURT-20" and ".." not in Path(f).parts
                        for f in z.namelist()
                    ):
                        raise ValueError("Unexpected BLEURT archive layout")
                    z.extractall(cache)
                (ckpt / ".ready").touch()
                break
            except (OSError, zipfile.BadZipFile):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    # Google's length batching omits padding, keeping the same weights and tokens.
    # Compare both official code paths before using the faster one.
    config = json.loads((ckpt / "bleurt_config.json").read_text())
    if examples is not None and len(examples) and config.get("dynamic_seq_length"):
        unique = examples[["reference", "translation"]].drop_duplicates()
        lengths = unique.reference.str.len() + unique.translation.str.len()
        check = unique.iloc[lengths.to_numpy().argsort()]
        check = check.iloc[np.linspace(0, len(check) - 1, min(8, len(check)), dtype=int)]
        kwargs = dict(
            references=check.reference.tolist(), candidates=check.translation.tolist(), batch_size=4
        )
        scorer = bleurt_score.LengthBatchingBleurtScorer(str(ckpt))
        try:
            fixed = np.asarray(bleurt_score.BleurtScorer.score(scorer, **kwargs))
            dynamic = np.asarray(scorer.score(**kwargs))
            error = float(np.max(np.abs(fixed - dynamic)))
            if np.isfinite(error) and error <= 1e-5:
                scorer.pilot_batching_check = {"n": len(check), "max_abs_error": error}
                print("Verified BLEURT-20 length batching", scorer.pilot_batching_check, flush=True)
                return scorer
            print("BLEURT-20 check differed. Using the fixed-length scorer.", error, flush=True)
        except (ValueError, AssertionError, tf.errors.OpError) as err:
            print("Using fixed-length BLEURT-20 after", type(err).__name__, flush=True)
        scorer.close()
    return bleurt_score.BleurtScorer(str(ckpt))


def collect_rows(records, predictions, references, detect_language=None, zero_controls=None):
    """Join references after the translations are frozen. Never drop empty outputs."""
    inputs = {(row["panel"], row["id"]): row for row in records}
    expected = {(p, sid, arm) for p, sid in inputs for arm in ARMS}
    if zero_controls is not None:
        expected.update((p, sid, "paired_zero") for p, sid in inputs)
        predictions = [*predictions, *zero_controls]
    actual = {(r["panel"], r["id"], r["arm"]) for r in predictions}
    if (
        expected != actual
        or len(actual) != len(predictions)
        or len(inputs) != len(records)
        or set(references) != set(inputs)
    ):
        raise ValueError("Missing or repeated arm, sentence or reference")
    out = []
    flags = {}
    for pred in predictions:
        key = pred["panel"], pred["id"]
        rec = inputs[key]
        ref = references[key]
        if not ref.strip():
            raise ValueError("Empty reference")
        stages = ["first", "final"] if key[0] == "p3_60" else ["first"]
        if "retry" in pred and key[0] != "p3_60":
            raise ValueError("Unexpected retry in the P2 panel")
        for stage in stages:
            entry = pred.get("retry", pred["first"]) if stage == "final" else pred["first"]
            text = entry["text"]
            fkey = (rec["source"], text)
            if fkey not in flags:
                flags[fkey] = output_flags(*fkey, detect_language)
            f = flags[fkey]
            if stage == "first" and key[0] == "p3_60" and f["bad"] != ("retry" in pred):
                raise ValueError("P3 retry did not follow its first-pass flags")
            retried = stage == "final" and "retry" in pred
            seconds = pred["first"]["seconds"] + (entry["seconds"] if retried else 0)
            out.append(
                {
                    "panel": key[0],
                    "stage": stage,
                    "arm": pred["arm"],
                    "id": key[1],
                    "document": rec["document"],
                    "genre": rec["genre"],
                    "twin": rec["has_twin"],
                    "source": rec["source"],
                    "reference": ref,
                    "translation": text,
                    "seconds": seconds,
                    "tokens": entry["tokens"],
                    "capped": entry["capped"],
                    "retry": retried,
                    "chrF": CHRF_SENT.sentence_score(text, [ref]).score,
                    **f,
                    "copy_incl_short": f["copy"] or f["exact"],
                    "short_exact": f["exact"] and not f["copy"],
                }
            )
    return pd.DataFrame(out)


def add_bleurt(frame, scorer, cache):
    """Score each distinct (reference, prediction) once and check coverage."""
    pairs = list(zip(frame.reference, frame.translation, strict=True))
    unique = list(dict.fromkeys(pairs))
    cache = Path(cache)
    tag = digest(["Google-BLEURT-20", unique])
    scores = []
    for i in range(0, len(unique), 64):
        block = unique[i : i + 64]
        path = cache / tag[:16] / f"bleurt-{i:04d}.json"
        if path.exists():
            obj = json.loads(path.read_text())
            if (
                obj["hash"] != digest(block)
                or obj["tag"] != tag
                or obj.get("checksum") != digest(obj["values"])
            ):
                raise ValueError("Wrong BLEURT checkpoint")
            values = obj["values"]
        else:
            refs, hyps = zip(*block, strict=True)
            values = list(
                map(float, scorer.score(references=list(refs), candidates=list(hyps), batch_size=8))
            )
            dump_atomic(
                path,
                {"hash": digest(block), "tag": tag, "values": values, "checksum": digest(values)},
            )
        if len(values) != len(block) or not np.isfinite(values).all():
            raise ValueError("Incomplete BLEURT scores")
        scores.extend(values)
        print(f"BLEURT-20 {len(scores)}/{len(unique)} distinct predictions", flush=True)
    lookup = dict(zip(unique, scores, strict=True))
    return frame.assign(BLEURT=[lookup[pair] for pair in pairs])


def zero_comparison(scored):
    """Audit the numerical effect of doubling the batch without changing the rule."""
    data = []
    for (panel, stage), grp in scored.groupby(["panel", "stage"], sort=False):
        baseline = grp[grp.arm == "greedy"].set_index("id").sort_index()
        zero = grp[grp.arm == "paired_zero"].set_index("id").sort_index()
        if not len(baseline) or not baseline.index.equals(zero.index) or not zero.index.is_unique:
            raise ValueError("Expected one paired-zero control per greedy output")
        data.append(
            {
                "panel": panel,
                "stage": stage,
                "n": len(zero),
                "changed": int((zero.translation != baseline.translation).sum()),
                "delta_copy_n": int(zero["copy"].sum() - baseline["copy"].sum()),
                "delta_non_english_n": int(zero.non_english.sum() - baseline.non_english.sum()),
                "delta_BLEURT": (zero.BLEURT - baseline.BLEURT).mean(),
                "delta_chrF": (zero.chrF - baseline.chrF).mean(),
                "sec_per_sentence": zero.seconds.mean(),
            }
        )
    return pd.DataFrame(data)


def keep_rule(copy_delta, bleurt_delta, chrf_delta):
    """Screen on the paired point estimates, without rounding or tolerances."""
    return bool(copy_delta < 0 and bleurt_delta >= 0 and chrf_delta >= 0)


def sensitivity(frame):
    """Recheck the point decision under two prespecified, secondary comparisons."""
    data = []
    for (panel, stage), grp in frame.groupby(["panel", "stage"], sort=False):
        baseline = grp[grp.arm == "greedy"].set_index("id").sort_index()
        if panel == "p2_120":
            label = "exclude_GK19ragh"
            mask = ~baseline.document.str.contains("GK19rag", case=False)
        else:
            label = "exclude_retrieved_twins"
            mask = ~baseline.twin
        zero = grp[grp.arm == "paired_zero"].set_index("id").sort_index()
        checks = [(label, baseline[mask]), ("vs_paired_zero", zero)]
        for check, base in checks:
            if base.empty:
                continue
            for arm in ARMS:
                if arm == "greedy":
                    continue
                alt = grp[grp.arm == arm].set_index("id").loc[base.index]
                b = math.fsum(alt.BLEURT - base.BLEURT) / len(base)
                c = math.fsum(alt.chrF - base.chrF) / len(base)
                row = {
                    "panel": panel,
                    "stage": stage,
                    "check": check,
                    "arm": arm,
                    "n": len(alt),
                    "delta_BLEURT": b,
                    "delta_chrF": c,
                }
                for flag in ("copy", "copy_incl_short", "non_english"):
                    n = int(alt[flag].sum())
                    ref_n = int(base[flag].sum())
                    row[flag + "_n"] = n
                    row["baseline_" + flag + "_n"] = ref_n
                    if flag != "non_english":
                        row["keep_" + flag] = keep_rule(n - ref_n, b, c)
                data.append(row)
    return pd.DataFrame(data)


def paired_indices(genres, reps=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    codes = np.array(genres)
    draws = []
    for genre in sorted(set(genres)):
        positions = np.flatnonzero(codes == genre)
        draws.append(rng.choice(positions, size=(reps, len(positions)), replace=True))
    return np.concatenate(draws, axis=1)


def summarize(frame, reps=10000):
    """Paired differences against greedy. Resample within genres, keeping strata fixed."""
    if (
        frame.empty
        or not np.isfinite(frame[["BLEURT", "chrF", "seconds"]].to_numpy(dtype=float)).all()
    ):
        raise ValueError("Every row requires a finite score and runtime")
    summary, effects, genres = [], [], []
    for (panel, stage), grp in frame.groupby(["panel", "stage"], sort=False):
        if set(grp.arm) != set(ARMS) or grp.duplicated(["id", "arm"]).any():
            raise ValueError("Partial arm grid")
        base = grp[grp.arm == "greedy"].set_index("id").sort_index()
        boot = paired_indices(base.genre, reps)
        for arm, (mode, weight) in ARMS.items():
            alt = grp[grp.arm == arm].set_index("id").sort_index()
            if not alt[["genre", "document", "source", "reference"]].equals(
                base[["genre", "document", "source", "reference"]]
            ):
                raise ValueError("Unpaired inputs")
            common = {"panel": panel, "stage": stage, "arm": arm, "mode": mode, "lambda": weight}
            for genre, part in [("all", alt), *list(alt.groupby("genre"))]:
                row = {
                    **common,
                    "n": len(part),
                    "works": int(part.document.nunique()),
                    "BLEURT": part.BLEURT.mean(),
                    "chrF": part.chrF.mean(),
                    "sec_per_sentence": part.seconds.mean(),
                    "mean_tokens": part.tokens.mean(),
                    "changed": int((part.translation != base.loc[part.index].translation).sum()),
                }
                for flag in (
                    "copy",
                    "non_english",
                    "copy_or_non_english",
                    "exact",
                    "short_exact",
                    "copy_incl_short",
                    "bad",
                    "forbidden",
                    "empty",
                    "capped",
                    "retry",
                    "twin",
                ):
                    row[flag + "_n"] = int(part[flag].sum())
                    row[flag + "_pct"] = 100.0 * part[flag].mean()
                if genre == "all":
                    overall = row
                else:
                    genres.append({**row, "genre": genre})
            for metric in (
                "copy",
                "copy_incl_short",
                "non_english",
                "copy_or_non_english",
                "BLEURT",
                "chrF",
                "seconds",
            ):
                d = alt[metric].to_numpy(float) - base[metric].to_numpy(float)
                if metric in ("copy", "copy_incl_short", "non_english", "copy_or_non_english"):
                    d *= 100
                diff = math.fsum(d) / len(d)
                overall["delta_" + metric] = diff
                if arm != "greedy":
                    lo, hi = np.quantile(d[boot].mean(axis=1), [0.025, 0.975])
                    effects.append(
                        {
                            **common,
                            "metric": metric,
                            "n": len(d),
                            "delta": diff,
                            "ci_low": float(lo),
                            "ci_high": float(hi),
                            "n_lower": int((d < 0).sum()),
                            "n_higher": int((d > 0).sum()),
                        }
                    )
            for flag in ("copy", "copy_incl_short"):
                overall["keep_" + flag] = keep_rule(
                    overall["delta_" + flag], overall["delta_BLEURT"], overall["delta_chrF"]
                )
            summary.append(overall)
    return tuple(pd.DataFrame(rows) for rows in (summary, effects, genres))
