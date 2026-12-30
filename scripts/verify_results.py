"""Verify the submitted translation results from the public files, without model access."""

import csv
from decimal import Decimal
import hashlib
from html import unescape
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "report"
DATA = PAPER / "evidence"
HISTORY = ROOT / "history"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_bundle():
    """Compare every archived source and data file to the submitted snapshot."""
    files = [*PAPER.glob("*.tex"), PAPER / "lit.bib", PAPER / "README.md"]
    files += [
        path
        for path in DATA.rglob("*")
        if path.suffix in {".md", ".py", ".json", ".tsv", ".csv"}
    ]
    expected = {p.relative_to(PAPER).as_posix(): p for p in files}
    with ZipFile(PAPER / "overleaf.zip") as archive:
        actual = archive.namelist()
        require(len(actual) == len(set(actual)), "Duplicate archive member")
        missing = set(expected).symmetric_difference(actual)
        require(not missing, f"Unexpected or missing Overleaf files: {sorted(missing)}")
        for name, path in expected.items():
            require(
                archive.read(name) == path.read_bytes(), f"Stale Overleaf file: {name}"
            )
    print(f"Overleaf: {len(expected)} source and evidence files match.")


def verify_snapshots():
    """Check that the report's shared aggregates agree with the experiment history."""
    count = 0
    for folder in (DATA, DATA / "adapters", DATA / "contrastive"):
        original = HISTORY / "contrastive" if folder.name == "contrastive" else HISTORY
        for path in folder.iterdir():
            if path.suffix not in {".json", ".tsv"}:
                continue
            # Notebook tables are checked separately below and in verify_retrieval.py.
            if (
                path.name.startswith("original-p2-")
                or path.name == "indictrans2-test.tsv"
            ):
                continue
            source = original / path.name
            if path.name == "cloud3-h3-reading.json":
                full = json.loads(source.read_bytes())
                subset = json.loads(path.read_bytes())
                same = bool(subset) and all(
                    full[key] == value for key, value in subset.items()
                )
            else:
                same = source.read_bytes() == path.read_bytes()
            require(same, f"Report and history disagree: {path.name}")
            count += 1
    print(f"History: {count} shared evidence files agree.")


def verify_indictrans():
    """Read the saved A0/A4 output, including sample sizes and six-decimal scores."""
    notebook = ROOT / "notebooks" / "indictrans2-a0-a4.ipynb"
    cells = json.loads(notebook.read_bytes())["cells"]
    tables = [
        "".join(output.get("data", {}).get("text/html", ""))
        for cell in cells
        for output in cell.get("outputs", [])
    ]
    (table,) = [t for t in tables if "A0_IndicTrans2" in t and "A4_IndicTrans2" in t]
    header, *rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", table, re.S)
    columns = [
        unescape(h.strip()) for h in re.findall(r"<th>(.*?)</th>", header) if h.strip()
    ]
    observed = {}
    for row in rows:
        values = [unescape(v.strip()) for v in re.findall(r"<td>(.*?)</td>", row)]
        record = dict(zip(columns, values, strict=True))
        observed[record["experiment"]] = record
    with (DATA / "adapters/indictrans2-test.tsv").open(
        encoding="utf-8", newline=""
    ) as stream:
        saved = list(csv.DictReader(stream, delimiter="\t"))
    require(
        len(saved) == len(rows) == len(observed) == 2,
        "Expected two IndicTrans2 systems",
    )
    for record in saved:
        require(
            observed[record["experiment"]] == record,
            "IndicTrans2 notebook and test table disagree",
        )
    print("IndicTrans2: A0 and A4 match the original notebook output.")


def verify_decoding():
    """Recalculate the matched chrF2 differences using the CPU control."""

    def result(filename, key):
        lines = (HISTORY / filename).read_text(encoding="utf-8").splitlines()
        (row,) = [line for line in lines if key in line]
        return row.split("\t")[1]

    def score(line):
        return Decimal(re.search(r"chrF2 = ([0-9]+\.[0-9]+)", line)[1])

    greedy = score(
        result("translation-results-en.tsv", "E1, step 384, CPU replication")
    )
    collapsed = score(result("decoding-results.tsv", "post-processing to collapse"))
    blocked = result("decoding-results.tsv", "(C3d,")
    changes = [Decimal(x) for x in re.findall(r"\+([0-9.]+) vs\.", blocked)]
    expected = [score(blocked) - baseline for baseline in (greedy, collapsed)]
    require(changes == expected, "NLLB decoding effects differ from the CPU scores")
    print(f"NLLB: {greedy} to {score(blocked)} chrF2, gain {changes[0]}.")


def verify_rag_pairs():
    """Match the report's shared prompt comparison to the published SONAR run."""
    record = "history/sonar-qwen4/paired_scores.csv"
    manifest = json.loads((DATA / "rag/provenance.json").read_bytes())
    original = ROOT / record
    require(
        hashlib.sha256(original.read_bytes()).hexdigest() == manifest["sha256"][record],
        "The Qwen comparison file has changed since the report was built.",
    )
    columns = {
        "sentence_id": "sentence_id",
        "work": "work_id",
        "genre": "genre",
        "examples": "n_examples",
        "same_work": "same_work_demo",
        "literal": "reference_in_demo",
        "commentary": "qwen4_commentary",
        "E1S_10_bleurt": "qwen3_bleurt",
        "E1S_10_chrf": "qwen3_chrf",
        "Q4_bleurt": "qwen4_bleurt",
        "Q4_chrf": "qwen4_chrf",
    }
    with (
        original.open(encoding="utf-8", newline="") as src,
        (DATA / "rag/p3-paired.csv").open(encoding="utf-8", newline="") as dst,
    ):
        pairs = zip(csv.DictReader(src), csv.DictReader(dst), strict=True)
        for ref, paper in pairs:
            for field, key in columns.items():
                a, b = ref[key], paper[field]
                if field.endswith(("_bleurt", "_chrf")):
                    ok = abs(float(a) - float(b)) < 1e-9
                else:
                    ok = a == b
                require(ok, f"RAG mismatch for {ref['sentence_id']} in {field}")
    print("SONAR: the Qwen3 and Qwen4 matched rows agree with the archived run.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O so the statistical checks can use assertions.")
    verify_bundle()
    verify_snapshots()
    verify_indictrans()
    verify_decoding()
    verify_rag_pairs()
    for study in ("cloud3_h3", "cloud4", "retrieval", "rag"):
        print(f"\nChecking {study}", flush=True)
        subprocess.run([sys.executable, str(DATA / f"verify_{study}.py")], check=True)
    print("\nAll public result checks passed.")


if __name__ == "__main__":
    main()
