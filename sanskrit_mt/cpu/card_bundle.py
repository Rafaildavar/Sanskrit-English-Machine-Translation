"""Package only the three December cards. Raw review forms go in a separate private ZIP."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import posixpath
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

from ..config import PROJECT, file_sha256, read_json
from .card_index import CODES
from .card_tables import CARDS, ROOT, table, tables

GRAPHICS = {
    "references": "01-translator-style",
    "roles": "02-semantic-roles",
    "directions": "02-directions",
    "refcost": "01-reference-budget",
    "third": "01-third",
    "cases": "02-cases",
    "restored": "02-restored",
    "lexicon": "02-lexicon",
    "review": "03-expert-review",
    "triage": "03-triage",
    "collisions": "03-overlaps",
    "reserve": "03-reserve",
    "priorities": "01-priorities",
    "polarity": "01-polarity",
    "mixed": "02-mixed",
    "agreement": "02-agreement",
    "shortlist": "02-shortlist",
    "rotation": "03-rotation",
    "ballots": "03-ballots",
}
GITHUB = "https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/"
LINK = re.compile(r"(\]\()([^)]+)(\))")


def source_check(archive):
    lock = read_json(CARDS / "source.json")
    if file_sha256(archive) != lock["sha256"]:
        raise ValueError("Check the original archive SHA-256")
    with ZipFile(archive) as z:
        if len(z.namelist()) != len(set(z.namelist())) or z.testzip():
            raise ValueError("Duplicate or corrupt member")
        if {name: sha256(z.read(name)).hexdigest() for name in z.namelist()} != lock["files_sha256"]:
            raise ValueError("Archive content changed")
    return lock


def sha(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT)


def relocate(original, paths, content, revision):
    def link(m):
        url = m[2]
        if url.startswith(("#", "https://", "http://", "mailto:")):
            return m[0]
        path, hashmark, fragment = url.partition("#")
        dest = posixpath.normpath(posixpath.join(posixpath.dirname(original), path))
        if dest.startswith("../") or dest.startswith("/"):
            raise ValueError("External relative path")
        if dest in paths:
            replacement = posixpath.relpath(paths[dest], posixpath.dirname(paths[original]) or ".")
        else:
            replacement = GITHUB + revision + "/" + dest
        return m[1] + replacement + hashmark + fragment + m[3]

    return LINK.sub(link, content)


def result_files(revision):
    manifest = read_json(ROOT / "cpu" / "manifest.json")
    runs = {k: manifest[k] for k in CODES}
    files = {}
    public_tables = tables()
    names = [
        "README.md",
        "runs.md",
        "ten.md",
        "report.html",
        "source.json",
        "02-moves.csv",
        "02-mixed-decisions.csv",
        *public_tables,
        *(k for k in read_json(CARDS / "source.json")["files_sha256"] if k.endswith(".md")),
    ]
    for name in names:
        files["history/cards/" + name] = name
    for name, body in public_tables.items():
        if (CARDS / name).read_bytes() != body.encode():
            raise ValueError("Regenerate public card tables")
    for code, info in runs.items():
        note = "history/runs/" + info["run_id"] + ".md"
        document = f"history/cpu/{code}.md"
        numbers = f"history/cpu/{code}.json"
        if (
            file_sha256(PROJECT / note) != info["note_sha256"]
            or file_sha256(PROJECT / numbers) != info["summary_sha256"]
        ):
            raise ValueError("Published snapshot differs from the run record")
        files[note] = note
        files[document] = document
        files[numbers] = numbers
    protocols = sorted((ROOT / "decisions").glob("00*-*card*.md"))
    if [int(d.name[:4]) for d in protocols if 15 <= int(d.name[:4]) <= 37] != list(range(15, 38)):
        raise ValueError("Missing or repeated research protocol in decisions 15 to 37")
    for d in protocols:
        if 15 <= int(d.name[:4]) <= 37:
            doc = "history/decisions/" + d.name
            files[doc] = doc
    for chart, name in GRAPHICS.items():
        files[f"history/figures/cpu-{chart}.png"] = name + ".png"
    for record in runs.values():
        for name, digest in record["inputs"].items():
            if re.fullmatch(r"cpu-role-[a-z-]+\.tsv", name):
                path = "configs/" + name
                if file_sha256(PROJECT / path) != digest:
                    raise ValueError(f"Annotation file changed: {name}")
                files[path] = path
    # Separate diagnostic added after the C5q design, never part of its MLflow inputs.
    extra = "configs/cpu-role-mixed-audit-ai.tsv"
    files[extra] = extra
    files["history/cpu/manifest.json"] = "history/cpu/manifest.json"
    if git("show", f"{revision}:history/cpu/manifest.json") != (ROOT / "cpu" / "manifest.json").read_bytes():
        raise ValueError("Uncommitted run manifest")
    out = {"history/cpu/manifest.json": encode(runs), "REVISION.txt": (revision + "\n").encode()}
    # Preserve the exact bytes of all MLflow notes. Link out to earlier common
    # protocols instead of copying non-card studies into the results archive.
    for path, title in {
        "history/cpu/README.md": "Общая серия CPU",
        "history/decisions/0006-cpu.md": "Исходный план серии CPU",
        "history/decisions/0008-cpu-controls.md": "Протокол выбора кандидатов",
        "history/decisions/0011-cpu-voice.md": "Протокол проверки залога",
    }.items():
        files[path] = path
        out[path] = (
            f"# {title}\n\n[Полный документ на GitHub]({GITHUB}{revision}/{path}) · "
            "[Три карточки из ZIP](../../README.md) · [Журнал](../../runs.md)\n"
        ).encode()
    for path, dest in files.items():
        if path in out:
            continue
        content = (PROJECT / path).read_bytes()
        if git("show", f"{revision}:{path}") != content:
            raise ValueError(f"Uncommitted public result {path}")
        if path.endswith(".md"):
            content = relocate(path, files, content.decode(), revision).encode()
        if path.endswith(".html"):
            content = content.replace(b'href="../cpu/', b'href="history/cpu/').replace(
                b'href="../runs/', b'href="history/runs/'
            )
        if dest in out:
            raise ValueError("Duplicate destination")
        out[dest] = content
    for run in runs.values():
        note = out[f"history/runs/{run['run_id']}.md"]
        if sha(note) != run["note_sha256"]:
            raise ValueError("An archived MLflow note was changed")
    return out


def verify_links(files):
    for name, content in files.items():
        if name.endswith(".md"):
            links = [match[2] for match in LINK.finditer(content.decode())]
        elif name.endswith(".html"):
            links = re.findall(r'<a [^>]*?href="([^"]+)"', content.decode())
        else:
            continue
        for url in links:
            link = url.split("#")[0]
            if not link or link.startswith(("https://", "http://", "mailto:")):
                continue
            path = posixpath.normpath(posixpath.join(posixpath.dirname(name), link))
            if path not in files:
                raise ValueError(f"Unresolved link {name}: {link}")


def pack(path, files, stamp):
    verify_links(files)
    entries = dict(files)
    entries["SHA256SUMS.txt"] = "".join(sha(entries[k]) + "  " + k + "\n" for k in sorted(entries)).encode()
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        for name, content in sorted(entries.items()):
            if posixpath.normpath(name) != name or name.startswith(("/", "../")):
                raise ValueError("Unsafe member name")
            info = ZipInfo(name, stamp)
            info.external_attr = 0o600 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(data) as check:
        if check.testzip() or any(check.read(k) != v for k, v in entries.items()):
            raise ValueError("Invalid archive")
    if path.exists() and path.read_bytes() == data.getvalue():
        print(path, "already verified")
        return
    with path.open("xb") as target:
        target.write(data.getvalue())
    print(path, len(entries), "members", file_sha256(path))


def review_files(revision):
    """Use immutable MLflow records so subsequent previews cannot alter a review packet."""
    import csv
    import random
    from ..config import read_jsonl
    from .annotations import indexed, validate
    from .common import SEED
    from .card_review import extended
    from .frame_order import ANCHORS, ORDERS
    from .roles import FRAMES

    manifest = read_json(ROOT / "cpu" / "manifest.json")

    def original(k):
        folder = ROOT / "mlflow" / "artifacts" / manifest[k]["run_id"] / "artifacts" / "study"
        if file_sha256(folder / "summary.json") != manifest[k]["summary_sha256"]:
            raise ValueError(f"Local artifacts differ for {k}")
        return folder

    def json_lines(rows):
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()

    original_c5 = original("c5")
    blank = list(read_jsonl(original_c5 / "blind.jsonl"))
    keys = list(read_jsonl(original_c5 / "key.jsonl"))
    validate("c5", indexed("c5", blank), indexed("c5", keys))
    if len(blank) != 570 or sum(len(k["systems"]) for k in keys) != 714:
        raise ValueError("Check original review count")
    result = {
        "REVISION.txt": (revision + "\n").encode(),
        "reviewer/c5.jsonl": json_lines(blank),
        "coordinator/c5-key.jsonl": json_lines(keys),
    }
    raw = list(read_jsonl(original("c5c") / "b0-order.jsonl"))
    events = {e["id"]: e for e in raw}
    with ANCHORS.open(encoding="utf-8") as file:
        offsets = list(csv.DictReader(file, delimiter="\t"))
    with FRAMES.open(encoding="utf-8") as file:
        forms = list(csv.DictReader(file, delimiter="\t"))
    packets = []
    answer_key = []
    for i, (r, anchor, form) in enumerate(zip(raw, offsets, forms, strict=True), 1):
        if r["id"].split(":")[-1] != anchor["index"] or form["index"] != anchor["index"]:
            raise ValueError("Frame indices differ")
        variants = list(ORDERS)
        random.Random(SEED + i).shuffle(variants)
        packets.append(
            dict(
                task=i,
                source=r["original"],
                **{"variant_" + str(j): r["forms"][o] for j, o in enumerate(variants, 1)},
                subject="",
                subject_case="",
                object="",
                object_case="",
                verb="",
                meaning="",
                acceptable_variants="",
                uncertain="",
                comment="",
                reviewer="",
            )
        )
        answer_key.append(
            dict(
                task=i,
                id=r["id"],
                **(form | anchor),
                correct=r["right"],
                swapped=r["wrong"],
                **{"variant_" + str(j): o for j, o in enumerate(variants, 1)},
            )
        )
    result["reviewer/frames.csv"] = table(packets).encode("utf-8-sig")
    result["coordinator/frames-key.csv"] = table(answer_key).encode("utf-8-sig")
    grouped = {}
    for t in read_jsonl(original("c5e") / "translations.jsonl"):
        source = events[t["id"]]["forms"][t["order"]]
        group = (t["id"], t["order"], source, t["prediction"])
        grouped.setdefault(group, []).append(t["system"])
    shuffled = list(grouped)
    random.Random(SEED).shuffle(shuffled)
    short = [
        dict(task=i, source=e[2], translation=e[3], label="", reviewer="") for i, e in enumerate(shuffled)
    ]
    short_key = [dict(task=i, id=e[0], order=e[1], systems=grouped[e]) for i, e in enumerate(shuffled)]
    validate("c5", indexed("c5", short), indexed("c5", short_key))
    if len(events) != 46 or sum(len(k["systems"]) for k in short_key) != 828:
        raise ValueError("Missing short outputs")
    result["reviewer/c5e.jsonl"] = json_lines(short)
    result["coordinator/c5e-key.jsonl"] = json_lines(short_key)
    result["reviewer/README.md"] = (
        "# Независимая разметка санскрита и английских ответов\n\n"
        "Сначала заполните frames.csv по 46 фрагментам. Исходная строка дана в IAST. "
        "Назовите действующего участника, второго участника, их падежи и глагол. Укажите смысл события, "
        "номера допустимых сокращённых вариантов от 1 до 6 через пробел и сомнения. "
        "Если ни один не подходит, напишите 0. Необязательные пояснения оставьте в comment. "
        "В reviewer укажите псевдоним.\n\n"
        f"В c5.jsonl {len(blank)} заданий по шаблонам и полным фразам. В c5e.jsonl {len(short)} заданий "
        "по сокращённым входам. У каждого задания видны исходник и один перевод. "
        "При проверке учитывайте залог, эпитеты и однозначные местоимения. "
        "1 означает, что действие и его направление сохранены. 2 означает, что действие приписано другому "
        "участнику в обратном направлении. 3 означает пропуск участника. "
        "Вводите ? при другом действии, неясной связи, неоднозначной отсылке или сомнительном исходнике. "
        "Новых человеческих решений в этих бланках нет.\n\n"
        "Из корня проекта замените пути на свои и укажите отдельный выходной файл для каждого разметчика. "
        "Для второго набора поменяйте только имена входного и выходного файлов, код опыта c5 остаётся тем же. "
        "Программа сохраняет ответы после каждого задания. Для паузы введите q.\n\n"
        "~~~bash\n.venv/bin/python -m sanskrit_mt.cpu.annotations fill c5 --blank reviewer/c5.jsonl "
        "--reviewer R1 --output R1-c5.jsonl\n~~~\n"
    ).encode()
    result["README.md"] = (
        "# Локальный комплект координатора · карточки 02 и 03\n\n"
        "Комплект содержит исходные тексты. Ключи и бланки лежат отдельно. "
        "Разметчику предназначена только папка [reviewer](reviewer/README.md). "
        "До получения ответов не показывайте ключи и результаты моделей. Оценки ИИ не включены. "
        "Короткие варианты привязаны к тем же 46 событиям. При расхождении разбора с ключом сначала "
        "разберите вопрос допустимости перестановки. Строки с сомнительным исходником помечайте отдельно.\n\n"
        "Из корня проекта укажите пути к распакованным файлам. Для c5e используйте одноимённые "
        "бланк и ключ, код опыта в команде остаётся c5. Для нескольких участников перечислите "
        "исходящие файлы после флага --labels. Итоги двух наборов храните отдельно.\n\n"
        "~~~bash\n.venv/bin/python -m sanskrit_mt.cpu.annotations check c5 --blank reviewer/c5.jsonl "
        "--key coordinator/c5-key.jsonl\n.venv/bin/python -m sanskrit_mt.cpu.annotations score c5 "
        "--blank reviewer/c5.jsonl --key coordinator/c5-key.jsonl --labels R1-c5.jsonl --output scores-c5.json\n~~~\n"
    ).encode()
    for path, body in extended(original, events, manifest).items():
        result[path] = result.get(path, b"") + body
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--private-review", type=Path)
    args = parser.parse_args()
    source_check(args.original)
    revision = git("rev-parse", "HEAD").decode().strip()
    stamp = datetime.fromtimestamp(
        int(git("show", "-s", "--format=%ct", revision)), timezone.utc
    ).timetuple()[:6]
    pack(args.results, result_files(revision), stamp)
    if args.private_review:
        pack(args.private_review, review_files(revision), stamp)


if __name__ == "__main__":
    main()
