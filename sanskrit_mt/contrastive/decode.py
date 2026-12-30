"""Paired greedy decoding for Qwen3. See ZurichNLP/ContraDecode at 261cb0d."""

import gc
import json
import os
import random
import time
from pathlib import Path

import torch

from .pilot import SEED, digest
from .prompts import forbidden, output_flags, paired_prompts

MODEL = "Qwen/Qwen3-4B"
MODEL_REV = "1cfa9a7208912126459214e8b04321603b3df60c"
WEIGHTS = (0.1, 0.3, 0.5, 0.7)
ARMS = {"greedy": ("greedy", 0.0)}
for branch in ("language", "source"):
    for weight in WEIGHTS:
        ARMS[f"{branch}_{weight:.1f}"] = (branch, weight)
LIMIT = {"p2_120": 256, "p3_60": 384}


def contrast_scores(real, wrong, weight):
    """ContraDecode, m2m100.py lines 21–51, for a batch of independent pairs.

    The upstream LLaMA path uses weights [1, -lambda] on *probabilities*.
    Zero or negative mass cannot win. Both prompts receive the same prefix.
    """
    if not 0 <= weight < 1:
        raise ValueError("lambda must be in [0, 1)")
    if real.shape != wrong.shape or real.ndim != 2:
        raise ValueError("Expected aligned real and wrong [batch, vocabulary] matrices")
    if weight == 0:
        return real.float()
    good = torch.softmax(real.float(), dim=-1)
    bad = torch.softmax(wrong.float(), dim=-1)
    mass = good - weight * bad
    return mass.clamp_min(0).log()


class PairProcessor:
    """Scores are stacked as [all real prompts, all contrast prompts]."""

    def __init__(self, weight, banned=None):
        self.weight = weight
        self.banned = banned
        self.invalid = None

    def __call__(self, input_ids, scores):
        if self.weight is not None:
            if len(scores) % 2:
                raise ValueError("Expected an even number of prompt rows")
            positive, negative = scores.chunk(2)
            scores = contrast_scores(positive, negative, self.weight)
        if self.banned is not None:
            scores[:, self.banned] = -torch.inf
        invalid = ~torch.isfinite(scores.amax(dim=-1)).all()
        self.invalid = invalid if self.invalid is None else self.invalid | invalid
        # Identical scores force each pair to consume identical generated tokens
        # while Transformers maintains two independent KV caches.
        return torch.cat((scores, scores), dim=0) if self.weight is not None else scores


def forbidden_ids(tok, device):
    return torch.tensor(
        [i for i in range(len(tok)) if forbidden(tok.decode([i], skip_special_tokens=True))],
        device=device,
        dtype=torch.long,
    )


def tokenize_triplet(tok, record, retry=False):
    prompts = paired_prompts(record, retry)
    tokens = {}
    for branch_name, prompt in prompts.items():
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        tokens[branch_name] = tok(rendered, truncation=False)["input_ids"]
    return tokens


def make_batches(triplets, batch_size, max_pair_tokens=13500):
    """Match padding, ordering and group sizes across the nine conditions."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    widths = {sid: max(map(len, prompts.values())) for sid, prompts in triplets.items()}
    group = []
    for sid in sorted(triplets, key=widths.get):
        if group and (
            len(group) >= batch_size or (len(group) + 1) * 2 * widths[sid] > max_pair_tokens
        ):
            yield group
            group = []
        group.append(sid)
    if group:
        yield group


def sync_cuda(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def generate_tokens(model, tok, inputs, panel, branch_name, weight, banned=None, limit=None):
    """Run native Transformers greedy generation with an optional paired processor."""
    n = len(inputs)
    real = [x["greedy"] for x in inputs]
    paired = branch_name != "greedy"
    if not paired and weight != 0:
        raise ValueError("Greedy is the unmodified positive control")
    prompts = real + [x[branch_name] for x in inputs] if paired else real
    width = max(len(x) for triplet in inputs for x in triplet.values())
    limit = limit or LIMIT[panel]
    if width + limit > model.config.max_position_embeddings:
        raise ValueError(f"Context overflow: {width} + {limit}")
    if tok.padding_side != "left":
        raise ValueError("Left padding is required for causal generation")
    encoded = tok.pad(
        {"input_ids": prompts},
        padding="max_length",
        max_length=width,
        return_tensors="pt",
        return_attention_mask=True,
        verbose=False,
    ).to(model.device)
    processor = PairProcessor(weight if paired else None, banned)
    eos = model.generation_config.eos_token_id if panel == "p2_120" else tok.eos_token_id
    eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])
    # Match the stopping rules of the two supplied notebooks.
    pad = tok.eos_token_id if panel == "p2_120" else tok.pad_token_id
    sync_cuda(model.device)
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=limit,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=pad,
            eos_token_id=eos,
            logits_processor=[processor] if paired or banned is not None else [],
        )
    sync_cuda(model.device)
    elapsed = time.perf_counter() - start
    if processor.invalid is not None and processor.invalid.item():
        raise RuntimeError("No valid token after filtering, or non-finite model scores")
    sequences = generated[:, width:].tolist()
    if paired and sequences[:n] != sequences[n:]:
        raise RuntimeError("The two prompts diverged in their generated prefix")
    predictions = []
    for seq in sequences[:n]:
        stop = next((i for i, t in enumerate(seq) if t in eos_ids), len(seq))
        ids = seq[:stop]
        predictions.append(
            {
                "text": tok.decode(ids, skip_special_tokens=True).strip(),
                "tokens": len(ids),
                "capped": stop == len(seq) and len(seq) >= limit,
                "seconds": elapsed / n,
                "batch": n,
                "padded_width": width,
            }
        )
    return predictions


def safe_generate(model, tok, inputs, panel, branch_name, weight, banned=None, limit=None):
    try:
        return generate_tokens(model, tok, inputs, panel, branch_name, weight, banned, limit)
    except torch.cuda.OutOfMemoryError:
        if len(inputs) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(inputs) // 2
    print(f"OOM: splitting {len(inputs)} prompts", flush=True)
    return [
        item
        for half in (inputs[:mid], inputs[mid:])
        for item in safe_generate(model, tok, half, panel, branch_name, weight, banned, limit)
    ]


def dump_atomic(file, obj):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, file)


def run_panel(model, tok, rows, out_dir, batch_size=4, banned=None, zero_controls=None):
    """Interleave arms by batch, persist group results atomically and allow safe resume."""
    panel = rows[0]["panel"]
    if panel == "p3_60" and banned is None:
        raise ValueError("P3 requires the original script ban")
    if panel == "p2_120" and banned is not None:
        raise ValueError("P2 must be run without a script ban")
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or any(r["panel"] != panel for r in rows):
        raise ValueError("Inconsistent panel")
    prompts = {sid: tokenize_triplet(tok, r) for sid, r in by_id.items()}
    retry_prompts = (
        {sid: tokenize_triplet(tok, r, retry=True) for sid, r in by_id.items()}
        if panel == "p3_60"
        else {}
    )
    arms = ARMS.copy()
    if zero_controls is not None:
        # This control isolates changes due solely to doubling the batch in FP16.
        # Keep it separate from the nine experimental arms and from reported timing.
        arms["paired_zero"] = ("language", 0.0)
    batches = list(make_batches(prompts, batch_size))
    signature = digest(
        [
            MODEL_REV,
            panel,
            prompts,
            retry_prompts,
            arms,
            LIMIT,
            batches,
            banned.tolist() if banned is not None else None,
            SEED,
            str(torch.__version__),
            "v2",
        ]
    )
    folder = Path(out_dir) / panel / signature[:16]
    print(panel, len(rows), "sentences,", len(batches), "batches", signature, flush=True)
    # Prime CUDA and generation caches outside timed trials. Test lambda=0 explicitly.
    warmup = [prompts[batches[0][0]]]
    control = safe_generate(model, tok, warmup, panel, "greedy", 0, banned, 12)[0]
    zero = safe_generate(model, tok, warmup, panel, "language", 0, banned, 12)[0]
    print(
        panel,
        "greedy vs paired lambda=0, first 12 tokens equal:",
        control["text"] == zero["text"],
        flush=True,
    )
    dump_atomic(
        folder / "runtime.json",
        {
            "signature": signature,
            "model": MODEL,
            "revision": MODEL_REV,
            "max_new_tokens": LIMIT[panel],
            "n": len(rows),
            "zero_smoke_equal": control["text"] == zero["text"],
            "n_banned": 0 if banned is None else len(banned),
        },
    )
    start = time.perf_counter()
    done = []
    for j, ids in enumerate(batches):
        order = list(arms)
        random.Random(SEED + j).shuffle(order)
        for arm in order:
            name, weight = arms[arm]
            accumulator = zero_controls if arm == "paired_zero" else done
            dest = folder / f"batch-{j:04d}-{arm}.json"
            if dest.exists():
                block = json.loads(dest.read_text())
                if (
                    block.get("signature") != signature
                    or block.get("arm") != arm
                    or block.get("checksum") != digest(block.get("rows"))
                    or [(x["id"], x["arm"], x["panel"]) for x in block["rows"]]
                    != [(sid, arm, panel) for sid in ids]
                ):
                    raise ValueError(f"Checkpoint mismatch: {dest}")
                accumulator.extend(block["rows"])
                continue
            batch = [prompts[sid] for sid in ids]
            first = safe_generate(model, tok, batch, panel, name, weight, banned)
            results = []
            for sid, pred in zip(ids, first, strict=True):
                record = by_id[sid]
                response = {"id": sid, "arm": arm, "panel": panel, "first": pred}
                if panel == "p3_60" and output_flags(record["source"], pred["text"])["bad"]:
                    strict = [retry_prompts[sid]]
                    response["retry"] = safe_generate(
                        model, tok, strict, panel, name, weight, banned
                    )[0]
                results.append(response)
            dump_atomic(
                dest,
                {"arm": arm, "signature": signature, "rows": results, "checksum": digest(results)},
            )
            accumulator.extend(results)
        print(
            f"{panel}: {len(done)}/{len(rows) * len(ARMS)} translations, "
            f"{time.perf_counter() - start:.1f}s",
            flush=True,
        )
    return done
