"""Small-batch CPU NLLB generation with content-addressed restartable batches."""

from functools import cache
import gc
from importlib.metadata import version
from itertools import batched
from time import monotonic

from ..config import fingerprint, read_json, write_json


def configure():
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(42)


def prepare_nllb(study, system):
    """Validate all files eagerly. Only materialize weights for a cache miss."""
    import torch
    from transformers import AutoModelForSeq2SeqLM
    from ..nllb import pinned_model, tokenizer_for

    configure()
    path = pinned_model(study.config, study.work)
    study.params.update({"model": study.config["model"], "dtype": "float16", "threads": 4})
    tokenizer = tokenizer_for(study.config, path)
    adapter = None
    if system != "b0":
        adapter = study.kaggle(system, 384, "adapter_model.safetensors")
        study.kaggle(system, 384, "adapter_config.json")

    @cache
    @torch.inference_mode(False)
    def get_model():
        model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True, dtype=torch.float16)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(
                model, adapter.parent, local_files_only=True, autocast_adapter_dtype=False, torch_device="cpu"
            ).merge_and_unload()
        model.to("cpu").eval()
        if any(p.device.type != "cpu" for p in model.parameters()):
            raise RuntimeError("CPU only")
        gc.collect()
        return model

    return get_model, tokenizer


def checked_decode(model, inputs, kwargs):
    """Reject non-finite raw scores before the generator masks any tokens."""
    import torch

    calls = 0

    def check_scores(module, args, scores):
        nonlocal calls
        if scores.device.type != "cpu" or not torch.isfinite(torch.stack(torch.aminmax(scores))).all():
            raise FloatingPointError("Non-finite or non-CPU logits")
        calls += 1

    handle = model.get_output_embeddings().register_forward_hook(check_scores)
    try:
        seq = model.generate(**inputs, **kwargs)
    finally:
        handle.remove()
    if not calls:
        raise RuntimeError("The output layer was not checked")
    if not seq[:, 1].eq(kwargs["forced_bos_token_id"]).all():
        raise RuntimeError("Missing target language prefix")
    return seq


def generate(
    study, system, texts, get_model, tokenizer, *, limit=256, batch_size=8, block=0, suppress_unk=False
):
    """Reuse exact batches, including padding order and model versions."""
    import torch
    from ..nllb import generation_kwargs

    kwargs = generation_kwargs(study.config, tokenizer) | {"max_new_tokens": limit}
    if block:
        kwargs["no_repeat_ngram_size"] = block
    if suppress_unk:
        kwargs["suppress_tokens"] = [tokenizer.unk_token_id]
    identity = {
        "decode": kwargs,
        "max_input": 256,
        "system": system,
        "params": study.params,
        "packages": {k: version(k) for k in ("torch", "transformers", "peft")},
        "adapter": study.inputs.get(
            next(
                (
                    k
                    for k in study.inputs
                    if f"/runs/{system}/" in k and k.endswith("adapter_model.safetensors")
                ),
                "",
            )
        ),
        "revision": 1 if study.code == "c1" else 3,
    }
    unique = list(dict.fromkeys(texts))
    lengths = [len(seq) for seq in tokenizer(unique, verbose=False).input_ids]
    by_length = sorted(range(len(unique)), key=lengths.__getitem__)
    root = study.base / "generation" / fingerprint(identity)[:16]
    root.mkdir(exist_ok=True, parents=True)
    records, start = {}, monotonic()
    with torch.inference_mode():
        for k, idx in enumerate(batched(by_length, batch_size)):
            batch = [unique[i] for i in idx]
            path = root / (fingerprint(batch) + ".json")
            if path.exists():
                answers = read_json(path)
                if [x["input_tokens"] for x in answers] != [lengths[i] for i in idx]:
                    raise ValueError(f"Cached token counts differ for {path.name}")
            else:
                x = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
                model = get_model()
                started = monotonic()
                seq = checked_decode(model, x, kwargs)
                elapsed = monotonic() - started
                answers = []
                for i, ids, prediction in zip(
                    idx, seq, tokenizer.batch_decode(seq, skip_special_tokens=True), strict=True
                ):
                    answers.append(
                        {
                            "prediction": prediction,
                            "input_tokens": lengths[i],
                            "truncated": lengths[i] > 256,
                            "capped": not ids[1:].eq(tokenizer.eos_token_id).any().item(),
                            "generated": int(ids[1:].ne(tokenizer.pad_token_id).sum()),
                            "unknown_tokens": int(ids[1:].eq(tokenizer.unk_token_id).sum()),
                            "batch_seconds_per_row": elapsed / len(batch),
                            "logits_checked": True,
                        }
                    )
                tmp = path.with_suffix(".tmp")
                write_json(tmp, answers)
                tmp.replace(path)
            records.update(zip(batch, answers, strict=True))
            if k % 5 == 0 or len(records) == len(unique):
                print(
                    f"{system} greedy {len(records)}/{len(unique)} | {monotonic() - start:.1f}s", flush=True
                )
    return [records[text] for text in texts]
