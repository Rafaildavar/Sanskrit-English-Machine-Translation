"""Make blind local worksheets for the later role and word-alignment studies."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from ..config import DEFAULT_WORK_DIR, file_sha256, read_json, read_jsonl
from .annotations import check_blank, indexed, majority, reviewer_panel
from .card_tables import table
from .common import SEED


def json_lines(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def assignments(blank, key):
    """Expand identical prompts only in the coordinator key."""
    check_blank("c5", blank)
    if blank.keys() != key.keys():
        raise ValueError("Mismatched blind packet")
    seen = set()
    grouped = defaultdict(set)
    mapping = {}
    for task, row in key.items():
        if not row["uses"] or row["task"] != task[0]:
            raise ValueError("Empty or misplaced key")
        for r in row["uses"]:
            unit = (r["id"], r["condition"], r["system"])
            if unit in seen:
                raise ValueError("Duplicated condition")
            seen.add(unit)
            grouped[unit[:2]].add(unit[-1])
            mapping[unit] = task
    for (_, name), pool in grouped.items():
        expected = {"before", "after"} if name == "confirmed-e1" else {"b0", "e1", "e2"}
        if pool != expected:
            raise ValueError("Incomplete comparison")
    return mapping


def blind_panel(output, name, rows, expected):
    groups = defaultdict(list)
    for source, prediction, event, condition, system in rows:
        groups[(source, prediction)].append(dict(id=event, condition=condition, system=system))
    tasks = list(groups)
    random.Random(SEED).shuffle(tasks)
    forms = [dict(task=i, source=s, translation=t, label="", reviewer="") for i, (s, t) in enumerate(tasks)]
    keys = [dict(task=i, uses=groups[k]) for i, k in enumerate(tasks)]
    mapping = assignments(indexed("c5", forms), indexed("c5", keys))
    if len(mapping) != expected:
        raise ValueError(f"Unexpected number of outputs for {name}")
    output["reviewer/" + name + ".jsonl"] = json_lines(forms)
    output["coordinator/" + name + "-key.jsonl"] = json_lines(keys)
    return len(tasks)


def worksheet(original, manifest):
    path = DEFAULT_WORK_DIR / "cpu" / "sources" / "lex-items.json"
    if file_sha256(path) != manifest["c6j"]["inputs"]["lex-items.json"]:
        raise ValueError("Wrong alignment source")
    items = {x["id"]: x for x in read_json(path)}
    queue = list(read_jsonl(original("c6j") / "queue.jsonl"))
    words = {(r["id"], r["word"]): r for r in read_jsonl(original("c6d") / "words.jsonl")}
    observed = read_json(original("c6j") / "summary.json")
    units = [(r["id"], r["word"]) for r in queue]
    if len(units) != 67 or len(set(units)) != 67 or len({x[0] for x in units}) != observed["contexts"]:
        raise ValueError("Wrong review budget or duplicate word")
    for metric, count in observed["observed"].items():
        if sum(words[u][metric] for u in units) != count:
            raise ValueError("Unexpected review totals")
    # Keep words from the same sentence together to reduce reading effort. Hide rank and vote counts.
    order = list(dict.fromkeys(x[0] for x in units))
    random.Random(SEED).shuffle(order)
    sheet, key = [], []
    for context, identity in enumerate(order, 1):
        row = items[identity]
        tokens = {x["i"]: x["unsandhied"] for x in row["tokens"]}
        for pos in sorted(p for sid, p in units if sid == identity):
            i = len(sheet) + 1
            sheet.append(
                dict(
                    task=i,
                    context=context,
                    sanskrit=row["sanskrit"],
                    position=pos,
                    word=tokens[pos],
                    segmented=" ".join(f"{n}·{t}" for n, t in tokens.items()),
                    english=row["english"],
                    options=" ".join(f"{n}·{x['t']}" for n, x in enumerate(row["en_tokens"], 1)),
                    selected="",
                    comment="",
                    reviewer="",
                )
            )
            key.append(dict(task=i, id=identity, word=pos))
    return {
        "reviewer/c6j.csv": table(sheet).encode("utf-8-sig"),
        "coordinator/c6j-key.csv": table(key).encode("utf-8-sig"),
    }


def extended(original, events, manifest):
    output = worksheet(original, manifest)
    surrogate, restored, focus = [], [], []
    for code in ("c5h", "c5i"):
        for t in read_jsonl(original(code) / "translations.jsonl"):
            condition = "/".join(
                [code, t.get("pair", "original"), t.get("mode", t.get("treatment")), str(t["assignment"])]
            )
            surrogate.append((t["source_IAST"], t["prediction"], t["id"], condition, t["system"]))
    base = {
        (t["id"], t["order"], t["system"]): t["prediction"]
        for t in read_jsonl(original("c5e") / "translations.jsonl")
    }
    for code in ("c5j", "c5k", "c5l", "c5m", "c5n"):
        for t in read_jsonl(original(code) / "ratings.jsonl"):
            e = events[t["id"]]
            source = e["forms"][e["observed"]]
            if t["baseline"] != base[(t["id"], e["observed"], t["system"])]:
                raise ValueError("The original short translation changed")
            restored.append((source, t["prediction"], t["id"], code + "/" + t["policy"], t["system"]))
            if (code, t["system"], t["policy"]) == ("c5n", "e1", "supported") and t["prediction"] != t[
                "baseline"
            ]:
                for system, field in (("before", "baseline"), ("after", "prediction")):
                    focus.append((source, t[field], t["id"], "confirmed-e1", system))
    n = blind_panel(output, "focus", focus, 22)
    a = blind_panel(output, "names", surrogate, 2160)
    b = blind_panel(output, "restored", restored, 2622)
    output["reviewer/README.md"] = (
        "\n## Дополнительные задания\n\n"
        f"Начать можно с focus.jsonl. В нём {n} коротких заданий. Отмечайте роли теми же кодами. "
        "Сомнения по действию, лишние подробности перевода и номер задания стоит выписать отдельно. "
        f"В names.jsonl {a} заданий на замену имён, в restored.jsonl ещё {b} с исходными участниками. "
        "Для всех файлов JSONL используйте команду fill c5, меняя пути к файлам. "
        "Часть текстов повторяется между наборами. Для независимой проверки дайте их разным людям.\n\n"
        "В c6j.csv у 67 слов нужно указать соответствие в английском предложении. "
        "Ориентируйтесь на position в segmented. В selected впишите через пробел номера из options, "
        "начиная с 1. Введите 0, если соответствия нет, или ? при сомнении. "
        "В reviewer укажите псевдоним, в comment можно объяснить решение. Сохраните CSV в UTF-8.\n"
    ).encode()
    output["README.md"] = (
        "\n## Продолжение карточек 02 и 03\n\n"
        "В focus собраны исходные и изменённые ответы E1 для 11 замен C5n с подтверждением написаний. "
        "Это выборка изменённых случаев, полный знаменатель 46 к ней неприменим. "
        "В names входят 2 160 результатов C5h и C5i, в restored 2 622 результата C5j–C5n. "
        "Одинаковые сочетания исходника и перевода внутри каждого набора показаны один раз. "
        "Ключ сохраняет все назначения. Названия систем и условия раскрываются только при подсчёте. "
        "Для новых бланков вместо команды score c5 используйте следующую команду.\n\n"
        "~~~bash\n.venv/bin/python -m sanskrit_mt.cpu.card_review --blank reviewer/focus.jsonl "
        "--key coordinator/focus-key.jsonl --labels R1-focus.jsonl --output focus-scores.json\n~~~\n\n"
        "Для проверки бланка с ключом опустите --labels и --output. Для других наборов замените focus "
        "на names или restored. Несколько файлов оценок перечислите после --labels. "
        "Таблица c6j.csv содержит 41 предложение из опубликованной части MITRA train. Номера английских "
        "позиций в бланке начинаются с 1. Ключ c6j-key.csv хранит идентификатор предложения и номер "
        "слова в нём. Ранее опубликованные ответы экспертов в бланк не включены.\n"
    ).encode()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blank", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--labels", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    blank = indexed("c5", read_jsonl(args.blank))
    mapping = assignments(blank, indexed("c5", read_jsonl(args.key)))
    if not args.labels and not args.output:
        print(len(blank), "blind prompts,", len(mapping), "outputs")
        return
    if not args.labels or not args.output:
        parser.error("Provide --labels and --output together")
    panel = reviewer_panel("c5", blank, [read_jsonl(f) for f in args.labels])
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for (_, condition, system), task in mapping.items():
        counts[condition][system][majority([v[task] for v in panel])] += 1
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(
            dict(reviewers=len(panel), prompts=len(blank), counts=counts), f, indent=2, ensure_ascii=False
        )
        f.write("\n")


if __name__ == "__main__":
    main()
