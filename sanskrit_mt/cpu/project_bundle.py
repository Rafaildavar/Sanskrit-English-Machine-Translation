"""Build the shareable retrospective using only selected, committed research artifacts."""

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from .card_bundle import git, pack, relocate, sha

PRINT_EDITION = "history/reports/sanskrit-english-report-2026-12-22.pdf"
PUBLIC = re.compile(
    r"history/(?:[^/]+\.(?:md|csv|html)|cards/[^/]+\.(?:md|csv|html|json)|"
    r"cpu/(?:[a-z0-9]+\.(?:md|json)|README\.md)|decisions/\d{4}-[a-z0-9-]+\.md|"
    r"figures/[a-z0-9-]+\.png|runs/[a-f0-9]{32}\.md)"
)


def project_files(revision):
    buf = BytesIO(git("archive", "--format=zip", revision, "history", PRINT_EDITION))
    with ZipFile(buf) as archive:
        committed = {
            path: archive.read(path)
            for path in archive.namelist()
            if PUBLIC.fullmatch(path) or path == PRINT_EDITION
        }
    paths = {name: name for name in committed}
    paths["history/report.html"] = "index.html"
    paths[PRINT_EDITION] = Path(PRINT_EDITION).name
    data = {"REVISION.txt": (revision + "\n").encode()}
    for path, body in committed.items():
        if path.endswith(".md"):
            body = relocate(path, paths, body.decode(), revision).encode()
        elif path == "history/report.html":
            body = re.sub(rb'href="(?!#|https?://)', b'href="history/', body)
        data[paths[path]] = body
    for code, r in json.loads(data["history/cpu/manifest.json"]).items():
        if (
            sha(data[f"history/cpu/{code}.json"]) != r["summary_sha256"]
            or sha(data["history/runs/" + r["run_id"] + ".md"]) != r["note_sha256"]
        ):
            raise ValueError(f"Different content for {code}")
    if not data[paths[PRINT_EDITION]].startswith(b"%PDF-") or b"measurements" not in data["index.html"]:
        raise ValueError("Missing or unusable report")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    revision = git("rev-parse", "HEAD").decode().strip()
    stamp = datetime.fromtimestamp(
        int(git("show", "-s", "--format=%ct", revision)), timezone.utc
    ).timetuple()[:6]
    pack(args.out, project_files(revision), stamp)


if __name__ == "__main__":
    main()
