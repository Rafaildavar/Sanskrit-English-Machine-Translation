"""Run Qwen4 on the frozen P3 prompts using a free NeuralDeep subscription."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from getpass import getpass
import json
import os
from pathlib import Path
import threading
import time
import unicodedata

import requests

from .prepare import sha, STRICT_RETRY, MODEL

ROOT = "https://api.neuraldeep.tech/v1/"
MAX_TOKENS = 384
RANGES = [
    (0x4E00, 0x9FFF),
    (0x3400, 0x4DBF),
    (0x20000, 0x2FA1F),
    (0x3040, 0x30FF),
    (0xAC00, 0xD7AF),
    (0x0900, 0x097F),
    (0x0400, 0x052F),
    (0x0600, 0x06FF),
    (0x0E00, 0x0E7F),
]


def bad_flags(output, source):
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 42
    out = str(output or "").strip()
    flags = []
    if not out:
        flags.append("empty")
    forbidden = any(any(a <= ord(ch) <= b for a, b in RANGES) for ch in out)
    if forbidden:
        flags.append("forbidden_script")
        if any("A" <= c <= "Z" or "a" <= c <= "z" for c in out):
            flags.append("mixed_script")

    def fold(x):
        return "".join(
            c
            for c in unicodedata.normalize("NFKD", x.lower())
            if not unicodedata.combining(c) and c.isalpha()
        )

    def ng(x):
        return {x[i : i + 5] for i in range(len(x) - 4)}

    a, b = fold(source), fold(out)
    if len(b) >= 25 and len(a) >= 25 and len(ng(a) & ng(b)) / max(1, len(ng(b))) > 0.65:
        flags.append("source_copy")
    try:
        if len(out.split()) >= 3 and detect(out) != "en":
            flags.append("non_english")
    except Exception:
        pass
    return flags


class Client:
    def __init__(self, key):
        self.headers = {"Authorization": "Bearer " + key}
        self.lock = threading.Lock()
        self.next = 0
        self.stop = threading.Event()
        self.calls = 0
        self.limits()

    def limits(self):
        r = requests.get(
            ROOT + "limits", headers=self.headers, timeout=25, allow_redirects=False
        )
        r.raise_for_status()
        info = r.json()
        if (
            info.get("tier") != "free"
            or info.get("key", {}).get("billing_mode") != "subscription"
            or info.get("wallet") is not None
        ):
            raise RuntimeError("Requires Free subscription mode, no wallet")
        quota = info["chat"]
        if not info["decision"]["can_request"] or MODEL in info.get(
            "blocked_models", []
        ):
            raise RuntimeError("Requests currently unavailable")
        self.allowed = min(quota["session"]["remaining"], quota["week"]["remaining"])
        self.gap = max(3.2, 60.0 / quota["rpm"]["limit"] + 0.15)
        self.workers = min(3, info["parallel_limit"])
        print("Free plan confirmed. Available requests:", self.allowed, flush=True)

    def reserve(self):
        with self.lock:
            if self.calls >= self.allowed:
                raise RuntimeError(
                    "Reached free allowance. Resume after the next free window."
                )
            wait = self.next - time.monotonic()
            if wait > 0:
                self.stop.wait(wait)
            if self.stop.is_set():
                raise RuntimeError("Stopped")
            self.next = time.monotonic() + self.gap
            self.calls += 1

    def request(self, prompt):
        body = {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS,
            "stream": False,
        }
        for attempt in range(5):
            self.reserve()
            started = time.monotonic()
            try:
                reply = requests.post(
                    ROOT + "chat/completions",
                    headers=self.headers,
                    json=body,
                    timeout=(15, 220),
                    allow_redirects=False,
                )
            except (requests.Timeout, requests.ConnectionError):
                print("Transient network error", attempt + 1, flush=True)
                self.stop.wait(5 * (attempt + 1))
                continue
            elapsed = time.monotonic() - started
            if reply.status_code in {429, 500, 502, 503, 504, 529}:
                delay = reply.headers.get("Retry-After", "")
                delay = int(delay) if delay.isdigit() else 15 * (attempt + 1)
                print("Retry", reply.status_code, "in", delay, "s", flush=True)
                if delay > 180:
                    raise RuntimeError("Free API cooldown, resume later")
                with self.lock:
                    self.next = max(self.next, time.monotonic() + delay)
                continue
            if reply.status_code != 200:
                raise RuntimeError(f"Chat endpoint returned HTTP {reply.status_code}")
            result = reply.json()
            choice = result["choices"][0]
            text = (choice["message"].get("content") or "").strip()
            if "<think>" in text:
                text = (
                    text.split("</think>", 1)[-1].strip() if "</think>" in text else ""
                )
            usage = result.get("usage") or {}
            return {
                "output": text,
                "finish_reason": choice.get("finish_reason"),
                "model": result.get("model", MODEL),
                "elapsed_s": round(elapsed, 4),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens"
                ),
                "prompt_sha256": sha(prompt),
                "utc": datetime.now(timezone.utc).isoformat(),
            }
        raise RuntimeError("API retries exhausted")


def write(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def translate(client, out, row, index):
    prompt = row["prompt"]
    if sha(prompt) != row["prompt_sha256"]:
        raise ValueError("Prompt digest mismatch")
    path = out / f"{index:03d}.json"
    record = {
        "sentence_id": row["sentence_id"],
        "requested": MODEL,
        "n_examples": row["n_examples"],
        "steps": [],
    }
    if path.exists():
        record = json.loads(path.read_bytes())
        if (
            record["sentence_id"] != row["sentence_id"]
            or record["requested"] != MODEL
            or record["steps"][0]["prompt_sha256"] != sha(prompt)
        ):
            raise ValueError("Incompatible checkpoint")
        if record.get("done"):
            return record
    if not record["steps"]:
        step = client.request(prompt)
        step["flags"] = bad_flags(step["output"], row["source"])
        record["steps"].append(step)
        write(path, record)
    if record["steps"][0]["flags"] and len(record["steps"]) == 1:
        marker = "\nThe examples are translations"
        retry = prompt.replace(marker, "\n" + STRICT_RETRY + marker, 1)
        step = client.request(retry)
        step["flags"] = bad_flags(step["output"], row["source"])
        record["steps"].append(step)
    record["done"] = True
    write(path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument(
        "--key-file", type=Path, help="Local file outside the repository"
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= 300:
        parser.error("--limit must be between 1 and 300")
    args.out.mkdir(exist_ok=True, parents=True, mode=0o700)
    key = (
        args.key_file.read_text().strip()
        if args.key_file
        else os.environ.get("NEURALDEEP_API_KEY") or getpass("API key: ").strip()
    )
    client = Client(key)
    rows = [
        json.loads(line)
        for line in args.prompts.read_text(encoding="utf-8").splitlines()
    ][: args.limit]
    bad_flags("This is an English sentence.", "")
    finished = 0
    with ThreadPoolExecutor(max_workers=client.workers) as pool:
        futures = [
            pool.submit(translate, client, args.out, row, i)
            for i, row in enumerate(rows)
        ]
        try:
            for future in as_completed(futures):
                record = future.result()
                finished += 1
                last = record["steps"][-1]
                if (
                    finished <= 3
                    or finished % 10 == 0
                    or len(record["steps"]) > 1
                    or last["finish_reason"] != "stop"
                ):
                    print(
                        finished,
                        len(rows),
                        record["sentence_id"],
                        last["model"],
                        len(record["steps"]),
                        last["finish_reason"],
                        len(last["output"]),
                        last["completion_tokens"],
                        last["elapsed_s"],
                        last["flags"],
                        flush=True,
                    )
        except BaseException:
            client.stop.set()
            for future in futures:
                future.cancel()
            raise
    print("New requests:", client.calls, flush=True)


if __name__ == "__main__":
    main()
