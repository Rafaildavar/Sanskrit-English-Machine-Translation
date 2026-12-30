"""Rebuild P3_fixed_v2 prompts from ranked SONAR rows without target references."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


BASE = "652d0520ffc782b375dd58026d354a4592a0f72c"
SOURCE_SHA = "f5c82e425a22edf453fd28d06d4b7d87b70d68cac8dbd5277a073f943ddcc4b0"
SCORES_SHA = "5f8071f21815034c9e05a17dc653d7270e807c65751751412ba231aa6a477034"
MODEL = "qwen4-35b-a3b-noreason"
SYSTEM_PROMPT = """You are translating Sanskrit into English.
Rules:
- Answer in English only. Never answer in Sanskrit, Chinese, Hindi or any other language.
- Do not copy or transliterate the source sentence. Only proper names and untranslatable terms may stay in Latin transliteration.
- Translate the whole sentence, adding nothing.
- No verse numbers, notes, explanations or alternatives."""
STRICT_RETRY = "Translate the complete Sanskrit sentence into English. Output English translation only. Do not repeat, transliterate, explain, summarize, or add notes. If uncertain, provide the closest faithful English translation."


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_prompt(source, examples, strict=False):
    p = SYSTEM_PROMPT
    if strict:
        p += "\n" + STRICT_RETRY
    if examples:
        p += "\nThe examples are translations of OTHER passages. Use them for terminology and style. Do not copy them.\n"
        p += "\n".join(
            f"Sanskrit: {x['source']}\nEnglish: {x['target']}"
            for x in reversed(examples)
        )
    return p + f"\n\nSanskrit: {source}\nEnglish translation:"


def reconstruct(r, tokenizer=None):
    if r["experiment"] != "E1S" or r["k"] != 10 or len(r["retrieved_examples"]) != 10:
        raise ValueError("Expected the frozen E1S k=10 export")
    if (
        len(set(r["retrieved_sentence_ids"])) != 10
        or r["sentence_id"] in r["retrieved_sentence_ids"]
    ):
        raise ValueError("Duplicate or self retrieval")
    source = r["source_text"]
    candidates = r["retrieved_examples"]
    # P3 stored the count of literal 'Sanskrit: ' strings, which may occur in the data.
    sizes = [
        k
        for k in range(1, 11)
        if build_prompt(source, candidates[:k]).count("Sanskrit: ") - 1
        == r["examples_in_prompt"]
    ]
    if len(sizes) != 1:
        raise ValueError("Ambiguous prompt reconstruction")
    k = sizes[0]
    prompt = build_prompt(source, candidates[:k])
    if tokenizer is not None:

        def length(n):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": build_prompt(source, candidates[:n])}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return len(tokenizer(text).input_ids)

        if length(k) > 4096 or (k < 10 and length(k + 1) <= 4096):
            raise ValueError(
                f"{r['sentence_id']}: tokenizer disagrees with exported count"
            )
    return {
        "sentence_id": r["sentence_id"],
        "source": source,
        "n_examples": k,
        "prompt": prompt,
        "prompt_sha256": sha(prompt),
    }


def load_source(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError(f"Expected original E1S_k10_V0.jsonl from {BASE}")
    records = [
        json.loads(row) for row in source.read_text(encoding="utf-8").splitlines()
    ]
    if (
        len(records) != 300
        or len({r["sentence_id"] for r in records}) != 300
        or sorted(Counter(r["genre"] for r in records).values()) != [50] * 6
    ):
        raise ValueError("Unexpected sample")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--tokenizer",
        help="Optional Qwen3-4B tokenizer directory for independent length checks",
    )
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    records = load_source(args.source)
    rows = [reconstruct(r, tokenizer) for r in records]
    args.dest.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    print(len(rows), "prompts", dict(Counter(r["n_examples"] for r in rows)))


if __name__ == "__main__":
    main()
