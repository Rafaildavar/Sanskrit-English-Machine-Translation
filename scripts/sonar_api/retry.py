"""Recover a separate translation for each truncated analysis, without replacing scores."""

import argparse
from getpass import getpass
import json
import os
from pathlib import Path

from .infer import Client, bad_flags
from .prepare import STRICT_RETRY, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--key-file", type=Path)
    args = parser.parse_args()
    if args.dest.exists():
        raise FileExistsError(args.dest)
    selected = []
    for i, line in enumerate(args.prompts.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        item = json.loads((args.checkpoints / f"{i:03d}.json").read_bytes())
        last = item["steps"][-1]
        if (
            row["sentence_id"] != item["sentence_id"]
            or not item["done"]
            or item["steps"][0]["prompt_sha256"] != sha(row["prompt"])
        ):
            raise ValueError("Unexpected checkpoint")
        if last["finish_reason"] == "length" and last["output"].lower().startswith(
            "thinking process:"
        ):
            selected.append(row)
    if not selected:
        print("No truncated analysis detected.")
        return
    key = (
        args.key_file.read_text().strip()
        if args.key_file
        else os.environ.get("NEURALDEEP_API_KEY") or getpass("API key: ").strip()
    )
    client = Client(key)
    with args.dest.open("x", encoding="utf-8") as file:
        for r in selected:
            marker = "\nThe examples are translations"
            strict = r["prompt"].replace(marker, "\n" + STRICT_RETRY + marker, 1)
            reply = client.request(strict)
            output = reply["output"]
            if (
                reply["finish_reason"] != "stop"
                or output.lower().startswith("thinking process:")
                or bad_flags(output, r["source"])
            ):
                raise ValueError("Recovery did not yield a clean translation")
            row = dict(
                sentence_id=r["sentence_id"],
                translation=output,
                model=reply["model"],
                prompt_sha256=sha(strict),
                output_sha256=sha(output),
                included_in_scores=False,
            )
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                "Separate recovery",
                row["sentence_id"],
                reply["finish_reason"],
                len(output),
            )


if __name__ == "__main__":
    main()
