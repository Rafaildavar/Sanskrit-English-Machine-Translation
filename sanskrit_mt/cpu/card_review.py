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


def worksheet(original, manifest, code="c6j"):
    path = DEFAULT_WORK_DIR / "cpu" / "sources" / "lex-items.json"
    codes = ("c6j", "c6o") if code == "c6-paired" else (code,)
    words = {(r["id"], r["word"]): r for r in read_jsonl(original("c6d") / "words.jsonl")}
    queues = {}
    for trial in codes:
        if file_sha256(path) != manifest[trial]["inputs"]["lex-items.json"]:
            raise ValueError("Wrong alignment source")
        queue = list(read_jsonl(original(trial) / "queue.jsonl"))
        observed = read_json(original(trial) / "summary.json")
        units = [(r["id"], r["word"]) for r in queue]
        if len(units) != 67 or len(set(units)) != 67 or len({x[0] for x in units}) != observed["contexts"]:
            raise ValueError("Wrong review budget or duplicate word")
        for metric, count in observed["observed"].items():
            if sum(words[u][metric] for u in units) != count:
                raise ValueError("Unexpected review totals")
        queues[trial] = units
    items = {x["id"]: x for x in read_json(path)}
    return alignment_sheet(items, queues, code)


def alignment_sheet(items, queues, code):
    """Deduplicate by sentence ID and position, not by word form or English text."""
    if any(len(set(group)) != len(group) for group in queues.values()):
        raise ValueError("Repeated word within a single queue")
    paired = len(queues) > 1
    units = sorted(set.union(*(set(group) for group in queues.values()))) if paired else queues[code]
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
            entry = dict(task=i, id=identity, word=pos)
            if paired:
                entry.update({"in_" + k: int((identity, pos) in group) for k, group in queues.items()})
            key.append(entry)
    return {
        f"reviewer/{code}.csv": table(sheet).encode("utf-8-sig"),
        f"coordinator/{code}-key.csv": table(key).encode("utf-8-sig"),
    }


def mixed_focus(rows):
    """Cover every lexical item and verb once in a small independent review set."""
    from .mixed_cases import FORMS
    from .roles import NOUNS

    rng = random.Random(SEED)
    names = [x for x, _ in NOUNS["new_names"]]
    common = [x for x, _ in NOUNS["new_common"]]
    rng.shuffle(names)
    rng.shuffle(common)
    selected = {f"{a}-{b}:{v}" for a, b, v in zip(names, common, FORMS, strict=True)}
    for row in rows:
        key, _, order = row[2].rsplit(":", 2)
        if key in selected and order in ("OSV", "SOV"):
            yield row


def extended(original, events, manifest):
    output = worksheet(original, manifest)
    output.update(worksheet(original, manifest, "c6o"))
    output.update(worksheet(original, manifest, "c6-paired"))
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
    mixed = [
        (r["sa"], r["prediction"], r["id"], "mixed", s)
        for s in ("b0", "e1", "e2")
        for r in read_jsonl(original("c5q") / (s + "-free.jsonl"))
    ]
    rerank = (
        (
            events[t["id"]]["forms"][events[t["id"]]["observed"]],
            t["prediction"],
            t["id"],
            t["policy"],
            t["system"],
        )
        for t in read_jsonl(original("c5r") / "ratings.jsonl")
    )
    mix_tasks = blind_panel(output, "mixed", mixed, 7776)
    quick_tasks = blind_panel(output, "mixed-focus", mixed_focus(mixed), 72)
    rank_tasks = blind_panel(output, "rerank", rerank, 414)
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
        f"В mixed-focus.jsonl {quick_tasks} заданий для короткой проверки новых фраз. "
        f"Полный набор mixed.jsonl содержит {mix_tasks} заданий, в rerank.jsonl {rank_tasks} "
        "заданий на восстановление имён. Правила подсчёта те же.\n\n"
        "Для общей проверки используйте только c6-paired.csv. В нём 79 разных заданий из двух очередей. "
        "Для проверки одной очереди подойдут c6j.csv или c6o.csv по 67 слов. Заполняйте один из этих трёх файлов. "
        "Для каждого слова укажите соответствие в английском предложении. "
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
        "на names, restored, mixed, mixed-focus или rerank. Несколько файлов оценок перечислите после --labels. "
        "Таблица c6j.csv содержит 41 предложение из опубликованной части MITRA train. Номера английских "
        "позиций в бланке начинаются с 1. Ключ c6j-key.csv хранит идентификатор предложения и номер "
        "слова в нём. В c6o.csv 40 предложений. Для них используйте c6o-key.csv.\n\n"
        "Для общей проверки передайте только c6-paired.csv. В c6-paired-key.csv столбцы in_c6j и in_c6o "
        "обозначают принадлежность слова к каждой очереди. После получения оценок соедините бланк и ключ по task. "
        "Среди 79 слов 55 входят в обе очереди. Каждую очередь оценивайте по её 67 словам. "
        "Чтобы получить независимые оценки, выдайте копии одного бланка разным людям.\n\n"
        "В mixed включены "
        "7 776 выходов C5q, в rerank 414 результатов C5r. В mixed-focus выделены 72 выхода C5q "
        "для шести пар, двух направлений действия, SOV и OSV и трёх моделей. Каждое имя, "
        "нарицательное и глагол участвуют в одной паре. Сочетания выбраны по спискам слов с seed 42 "
        "без учёта качества. Это часть mixed, исключите двойной счёт при объединении. "
        "Передайте разметчику только reviewer. "
        "Ранее опубликованные ответы экспертов в бланки не включены.\n"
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
