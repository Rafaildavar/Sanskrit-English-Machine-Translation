"""Screen saved P2, P3 and contrastive translations without running a model."""

import argparse
import inspect
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

from .notebook import ROOT, cell
from .pilot import SEED, chargrams
from .prompts import FORBIDDEN_RANGES, folded, forbidden, output_flags


def repeated_block(text):
    """Four consecutive repeats spanning at least twelve words, ignoring punctuation."""
    words = re.findall(r"[^\W\d_]+", text.casefold())
    for size in range(1, len(words) // 4 + 1):
        copies = max(4, (12 + size - 1) // size)
        length = size * copies
        for i in range(len(words) - length + 1):
            if words[i] != words[i + size]:
                continue
            block = words[i : i + size]
            if words[i : i + length] == block * copies:
                return " ".join(block)
    return ""


def read_outputs(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as file:
            return pd.DataFrame(json.loads(line) for line in file if line.strip())
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            with archive.open("segments-private.jsonl") as file:
                return pd.DataFrame(json.loads(line) for line in file if line.strip())
    raise ValueError("Expected a CSV, a JSONL or the contrastive pilot audit ZIP")


def review_outputs(frame, detect_language=None):
    """One summary per condition and stage. Return every stage of a flagged row."""
    if frame.empty:
        raise ValueError("Empty file")
    source_key = "source_text" if "source_text" in frame else "source"
    id_key = "sentence_id" if "sentence_id" in frame else "id"
    if source_key not in frame or id_key not in frame:
        raise ValueError("Need source_text and sentence_id, or source and id")
    stages = {"first_output": "first", "final_output": "final"}
    if not any(k in frame for k in stages):
        stages = (
            {"qwen_translation": "first"} if "qwen_translation" in frame else {"translation": ""}
        )
    if not any(k in frame for k in stages):
        raise ValueError("No complete output column found")
    keys = [k for k in ("panel", "arm", "experiment", "condition", "k") if k in frame]
    reference_keys = (
        "reference_translation",
        "reference_translation_for_manual_review",
        "reference",
    )
    cache, records = {}, []
    for item in frame.astype(object).where(frame.notna(), "").to_dict("records"):
        src, sid = str(item[source_key]).strip(), str(item[id_key]).strip()
        if not src or not sid:
            raise ValueError("Missing source or ID")
        for column, stage in stages.items():
            if column not in item:
                continue
            text = str(item[column]).strip()
            if (src, text) not in cache:
                flags = output_flags(src, text, detect_language)
                cache[src, text] = (flags, repeated_block(text))
            flags, block = cache[src, text]
            # P3's truncated flag belongs to final_output only.
            raw_cap = item.get("capped", item.get("truncated", ""))
            if column == "first_output":
                raw_cap = ""
            cap = str(raw_cap).lower()
            if cap not in ("true", "1", "1.0", "false", "0", "0.0", ""):
                raise ValueError("Unrecognised truncation flag")
            hit_limit = cap in ("true", "1", "1.0")
            short_exact = flags["exact"] and not flags["copy"]
            rec = {k: str(item[k]) for k in keys}
            rec.update(
                stage=stage or str(item.get("stage") or "first"),
                id=sid,
                source=src,
                translation=text,
                reference=next((str(item[k]) for k in reference_keys if k in item), ""),
                **flags,
                short_exact=short_exact,
                loop=bool(block),
                block=block,
                cap_known=bool(cap),
                capped=hit_limit,
                needs_review=flags["bad"] or short_exact or bool(block) or hit_limit,
            )
            records.append(rec)
    detail = pd.DataFrame(records)
    group = [*keys, "stage"]
    if detail.duplicated(group + ["id"]).any():
        raise ValueError("Duplicate IDs within a condition. Use the deduplicated P2/P3 CSV.")
    counts = [
        "copy",
        "short_exact",
        "non_english",
        "empty",
        "loop",
        "cap_known",
        "capped",
        "needs_review",
    ]
    tables = []
    for labels, rows in detail.groupby(group, sort=True, dropna=False):
        entry = dict(zip(group, labels, strict=True))
        entry["n"] = len(rows)
        for key in counts:
            entry[key + "_n"] = int(rows[key].sum())
        for key in ("copy", "non_english", "needs_review"):
            entry[key + "_pct"] = float(rows[key].mean() * 100)
        tables.append(entry)
    # Keep both the original and the replacement even when the latter passes all checks.
    selected = detail.groupby([*keys, "id"], dropna=False).needs_review.transform("any")
    return pd.DataFrame(tables), detail.loc[selected].reset_index(drop=True)


def save_review(frame, folder):
    summary, private = review_outputs(frame)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(folder / "review-summary.tsv", sep="\t", index=False)
    path = folder / "review-private.jsonl"
    private.to_json(path, orient="records", lines=True, force_ascii=False)
    path.chmod(0o600)
    return summary, private


INTRO = """
# Проверка готовых переводов P2 и P3 на CPU

Укажите путь к одному файлу в `INPUT_FILE` и выполните все ячейки. Подходят выгрузки
`all_experiments_per_sentence_scores.csv`, `dev_prompt_validation.csv`, CSV или JSONL отдельных условий,
`segments-private.jsonl` и `contrastive-pilot-audit-private.zip`. Файл ноутбука с обрезанными таблицами
для подсчёта долей не подходит. Модели и доступ к GPU не нужны.

При пустом пути ноутбук ищет только локальный архив пилота в папке проекта.
В Kaggle укажите путь к своему файлу в закрытом наборе данных. Для установки отсутствующего
langdetect потребуется интернет. Тексты обрабатываются в текущем ядре.

В `review-summary.tsv` записываются количества по эксперименту, k и этапу. В `review-private.jsonl`
попадают фразы для ручной проверки, включая обе попытки P3, если хотя бы одна вызвала вопрос.
Оригиналы и переводы остаются без изменений. Храните этот файл отдельно от общих таблиц.
"""

CONFIG = """
from pathlib import Path
INPUT_FILE = ""
OUTPUT_DIR = Path("translation-review")
if not INPUT_FILE:
    rel = Path("sanskrit-research/contrastive/contrastive-pilot-audit-private.zip")
    INPUT_FILE = next((base/rel for base in (Path.cwd(),Path.cwd().parent) if (base/rel).is_file()),None)
    if INPUT_FILE is None:
        raise FileNotFoundError("Укажите в INPUT_FILE путь к CSV, JSONL или закрытому архиву пилота.")
if not Path(INPUT_FILE).is_file():
    raise FileNotFoundError(INPUT_FILE)
import importlib.util, subprocess, sys
if importlib.util.find_spec("langdetect") is None:
    subprocess.run([sys.executable,"-m","pip","install","-q","langdetect==1.0.9"],check=True)
"""

GUIDE = """
## Что проверено

* `copy_n` воспроизводит порог P3. Требуются 25 букв в обоих текстах и более 65% общих
  5-грамм ответа после снятия диакритики. `short_exact_n` добавляет точные короткие совпадения.
  Среди них возможны имена и термины.
* `non_english_n` учитывает запрещённые письменности и прогноз langdetect при трёх и более словах.
* `loop_n` отмечает блок слов, повторившийся подряд минимум четыре раза на участке от 12 слов.
  Пунктуация не учитывается. Для стихов и формул возможны естественные повторы.
* `cap_known_n` показывает, у скольких строк известен признак достижения лимита, `capped_n` —
  сколько раз он сработал. В P2 он может отсутствовать. В P3 доступен только для итогового ответа.
* `needs_review_n` объединяет все эти причины и пустые ответы. Каждая строка на данном этапе
  учитывается один раз. Влияние повторной попытки смотрите по отдельным строкам first и final.
  Изменение смысла, чисел и пропуски требуют ручной проверки.
"""


def build_review():
    preamble = (
        "import json, re, unicodedata, zipfile\nfrom pathlib import Path\nimport pandas as pd\n"
        f"SEED = {SEED}\nFORBIDDEN_RANGES = {FORBIDDEN_RANGES!r}\n"
    )
    functions = [
        chargrams,
        forbidden,
        folded,
        output_flags,
        repeated_block,
        read_outputs,
        review_outputs,
        save_review,
    ]
    code = preamble + "\n\n".join(inspect.getsource(f) for f in functions)
    cells = [
        cell("markdown", INTRO),
        cell("code", CONFIG),
        cell("code", code),
        cell("markdown", GUIDE),
        cell(
            "code",
            """
        from IPython.display import display
        summary, private = save_review(read_outputs(INPUT_FILE),OUTPUT_DIR)
        display(summary.round(3))
        print("Строк в закрытом файле с учётом обеих попыток",len(private))
        print("Папка с результатами",OUTPUT_DIR.resolve())
        """,
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": cells,
        "metadata": {
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--notebook", type=Path, default=ROOT / "notebooks" / "Contrastive-Output-Audit.ipynb"
    )
    args = parser.parse_args()
    args.notebook.write_text(json.dumps(build_review(), ensure_ascii=False, indent=1) + "\n")
