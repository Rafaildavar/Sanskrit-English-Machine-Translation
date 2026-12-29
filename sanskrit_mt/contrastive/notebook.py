"""Build the standalone paired-decoding notebook from the tested modules."""

import argparse
import ast
import base64
import hashlib
import json
import textwrap
import zlib
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
OUT = ROOT / "notebooks" / "Contrastive-Decoding-Kaggle.ipynb"


def source(name):
    """Inline only project modules. Keep editable functions in code cells."""
    code = (HERE / f"{name}.py").read_text()
    lines = code.splitlines()
    for node in ast.parse(code).body:
        if isinstance(node, ast.ImportFrom) and node.level:
            lines[node.lineno - 1 : node.end_lineno] = [""] * (node.end_lineno - node.lineno + 1)
    return "\n".join(lines).strip()


def cell(kind, text):
    text = textwrap.dedent(text).strip() + "\n"
    cell_id = hashlib.sha256(text.encode()).hexdigest()[:12]
    body = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True), "id": cell_id}
    if kind == "code":
        compile(text, cell_id, "exec")
        body.update(execution_count=None, outputs=[])
    return body


INTRO = """
# Перестаёт ли Qwen3-4B копировать санскрит?

**Kaggle · GPU T4 · Internet ON · Run All.** Для обычного прогона ничего загружать не нужно.
Внутри сохранены только идентификаторы пяти примеров SONAR и их оценки близости.
Тексты берутся из [Mitrasaṃgraha, train](https://huggingface.co/datasets/buddhist-nlp/mitrasamgraha-released-data-only).
Официальный test в запуске не участвует.

| Серия | Предложения | Условия |
|---|---:|---|
| P2 · основной пилот | 20 × 6 | Исходный промпт E1, без фильтра жанра, другие книги, k = 5, до 256 токенов |
| P3 · проверка на dev | 10 × 6 | Очищенный текст, промпт и запрет письменностей P3, до 384 токенов. Сначала сравниваем первые ответы, затем ответы после разрешённой попытки повтора |

Внутри серии **девять вариантов**. Обычный greedy и по четыре значения λ (0.1, 0.3, 0.5, 0.7)
для смены языка и подмены оригинала. Входы и пять примеров фиксированы до генерации.
Серии пересекаются по ID. Не складывайте объёмы выборок и не сравнивайте средние разных серий как эффект декодера.

Условие отбора из задания — меньше копий при BLEURT-20 и среднем посегментном chrF2 не ниже greedy.
Это разведочный отбор по точечным оценкам. При нуле копий у greedy улучшение по этому правилу невозможно.
"""

SETUP = """
from pathlib import Path
import os, sys, subprocess, shutil, gc, json, zipfile, time

# SMOKE=True оставляет по одному запросу на жанр в P2 и воспроизводит режим SMOKE из P3.
SMOKE = False
PANELS = ("p2_120", "p3_60")
BATCH_SIZE = 4
# Необязательно. Укажите полный путь к оригинальному train_prepared.csv команды.
# В этом случае поиск SONAR будет пересчитан. Для зафиксированного прогона оставьте пустым.
TEAM_TRAIN_CSV = ""
REBUILD_SONAR = False
# Можно указать папку checkpoints из предыдущего приватного запуска.
RESUME_CHECKPOINTS = ""
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
TEMP = Path("/kaggle/temp") if WORK == Path("/kaggle/working") else WORK / ".cache"
TEMP = TEMP / "contra-pilot"
TEMP.mkdir(exist_ok=True, parents=True)
ROOT = WORK / ("contrastive-smoke" if SMOKE else "contrastive-pilot")
ROOT.mkdir(exist_ok=True, parents=True)
os.environ.update(USE_TF="0", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1",
                  HF_HUB_DISABLE_XET="1",
                  HF_HUB_DOWNLOAD_TIMEOUT="120", HF_HUB_ETAG_TIMEOUT="60")
if not PANELS or len(PANELS)!=len(set(PANELS)) or set(PANELS)-{"p2_120","p3_60"}:
    raise ValueError("Check PANELS")
if RESUME_CHECKPOINTS:
    previous = Path(RESUME_CHECKPOINTS)
    if not previous.is_dir():
        raise FileNotFoundError(previous)
    for old in previous.rglob("*.json"):
        new = ROOT / "checkpoints" / old.relative_to(previous)
        if not new.exists():
            new.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(old,new)
print("Результаты", ROOT, "·", "проверка" if SMOKE else "полный пилот")
"""

INSTALL = """
packages = ["transformers==4.57.6", "huggingface-hub==0.36.2", "tokenizers==0.22.2",
            "accelerate>=1.4,<2", "sacrebleu==2.6.0", "indic-transliteration==2.3.82",
            "sentencepiece", "langdetect==1.0.9", "uv", "pyarrow", "pandas"]
subprocess.run([sys.executable,"-m","pip","install","-q", *packages],check=True)
import torch, transformers, platform
from importlib.metadata import version
if not torch.cuda.is_available():
    raise RuntimeError("В настройках Kaggle включите GPU T4.")
if transformers.__version__ != "4.57.6":
    raise RuntimeError("Перезапустите ядро после установки Transformers и выполните ячейки сверху.")
print("GPU",torch.cuda.get_device_name(), "· PyTorch", torch.__version__, "· Transformers", transformers.__version__)
"""

LOAD = """
import base64, zlib
train_path = Path(TEAM_TRAIN_CSV) if TEAM_TRAIN_CSV else TEMP / "train.parquet"
if TEAM_TRAIN_CSV and (not train_path.is_file() or train_path.suffix.lower() != ".csv"):
    raise FileNotFoundError("Expected the team's train_prepared.csv")
if not TEAM_TRAIN_CSV:
    get_parquet(train_path)
selection_file = ROOT / "neighbors.json"
if TEAM_TRAIN_CSV or REBUILD_SONAR or not FROZEN:
    run_sonar_worker(train_path, TEMP, selection_file)
    selection = json.loads(selection_file.read_text())
else:
    selection = json.loads(zlib.decompress(base64.b64decode(FROZEN)))
    if digest(selection) != BUNDLE_HASH:
        raise ValueError("Invalid embedded neighbour data")
    selection_file.write_text(json.dumps(selection,ensure_ascii=False,indent=2))
if selection["train_sha256"] != sha_file(train_path):
    raise ValueError("The frozen examples belong to a different training file")
panels = select_panels(read_train(train_path))
active_neighbors = selection["panels"].copy()
if SMOKE and "p3_60" in PANELS:
    panels["p3_60"] = p3_smoke_panel(panels["p3_60"])
    active_neighbors["p3_60"] = selection["smoke_p3"]
for key in PANELS:
    q, pool = panels[key]
    print(key, len(q), "запросов,", len(pool), "пар в поиске", q.genre.value_counts().to_dict())
"""

MATERIALIZE = """
records, refs = {}, {}
for panel in PANELS:
    query_rows, lookup = panels[panel]
    fixed = build_records(panel, query_rows, lookup, active_neighbors[panel])
    if SMOKE and panel == "p2_120":
        first_ids = set(query_rows.groupby("genre").head(1).sentence_id)
        fixed = [row for row in fixed if row["id"] in first_ids]
    records[panel] = fixed
    expected = {r["id"] for r in fixed}
    refs.update({(panel,x.sentence_id): x.target_text for x in query_rows.itertuples() if x.sentence_id in expected})
    print(panel,"·",len(fixed),"запросов ·",sum(x["has_twin"] for x in fixed),"с близким повтором в примерах")
del panels, q, pool, query_rows, lookup
gc.collect()
"""

CHECK = """
from transformers import AutoModelForCausalLM, AutoTokenizer
# При вычитании вероятностей в первой паре выигрывает второй токен.
pos = torch.tensor([[.51,.49],[.14,.86]]).log()
neg = torch.tensor([[.98,.02],[.2,.8]]).log()
torch.testing.assert_close(contrast_scores(pos,neg,.3).exp(),torch.tensor([[.216,.484],[.08,.62]]))
assert contrast_scores(pos,neg,0).argmax(-1).equal(pos.argmax(-1))
assert PairProcessor(.3)(None,torch.cat((pos,neg))).argmax(-1).tolist() == [1,1,1,1]
print("Проверка формулы пройдена. Запланировано", sum(map(len,records.values()))*len(ARMS), "первых ответов.")
identity = {
    "train_sha256": sha_file(train_path), "prepared_csv": bool(TEAM_TRAIN_CSV),
    "sonar": selection["sonar"], "selection_sha256": digest(selection),
    "input_sha256": digest(records), "model": MODEL, "revision": MODEL_REV,
    "seed": SEED, "smoke": SMOKE, "panels": list(PANELS), "arms": ARMS,
    "extra_control": "paired_zero (language, lambda=0)",
    "batch_size": BATCH_SIZE, "max_new_tokens": LIMIT, "dtype":"float16",
    "gpu": torch.cuda.get_device_name(), "python": platform.python_version(),
    "versions": {p:version(p) for p in ("torch","transformers","sacrebleu","langdetect","pandas","numpy","indic-transliteration")},
    "timing": "synchronized generation seconds / batch size including prefill, plus actual retries in final",
}
dump_atomic(ROOT/"manifest.json",identity)
dump_atomic(ROOT/"inputs-private.json", records)
tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, padding_side="left", token=False)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=MODEL_REV, dtype=torch.float16, low_cpu_mem_usage=True,
    use_safetensors=True, token=False,
).to("cuda").eval()
print("Qwen загружена. Контекст", model.config.max_position_embeddings)
"""

RUN = """
predictions, zero_controls = [], []
for panel in PANELS:
    banned = forbidden_ids(tok, model.device) if panel == "p3_60" else None
    outputs = run_panel(model, tok, records[panel], ROOT/"checkpoints", BATCH_SIZE, banned, zero_controls)
    assert len(outputs) == len(records[panel])*len(ARMS)
    dump_atomic(ROOT/f"{panel}-private.json", outputs)
    predictions.extend(outputs)
identity["generation_sha256"] = digest(predictions)
assert len(zero_controls) == sum(map(len,records.values()))
identity["zero_sha256"] = digest(zero_controls)
dump_atomic(ROOT/"paired-zero-private.json", zero_controls)
dump_atomic(ROOT/"manifest.json", identity)
print("Переводы сохранены", len(predictions), "· дополнительных проверок при λ = 0", len(zero_controls))
del model, tok
gc.collect()
torch.cuda.empty_cache()
"""

SCORE = """
raw_scores = collect_rows([r for group in records.values() for r in group], predictions, refs, zero_controls=zero_controls)
raw_scores.to_json(ROOT/"segments-without-bleurt-private.jsonl",orient="records",lines=True,force_ascii=False)
# Install the Google scorer only after translation has finished.
BLEURT_REV = "cebe7e6f996b40910cfaa520a63db47807e3bf5c"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tf-slim",
                "git+https://github.com/google-research/bleurt.git@" + BLEURT_REV], check=True)
scorer = get_scorer(TEMP, raw_scores)
scores = add_bleurt(raw_scores, scorer, ROOT / "checkpoints")
control_check = zero_comparison(scores)
robustness = sensitivity(scores)
scores[scores.arm=="paired_zero"].to_json(ROOT/"zero-private.jsonl", orient="records", lines=True, force_ascii=False, double_precision=15)
scores = scores[scores.arm!="paired_zero"].reset_index(drop=True)
scores.to_json(ROOT/"segments-private.jsonl", orient="records", lines=True, force_ascii=False, double_precision=15)
identity.update(bleurt="Google BLEURT-20",bleurt_rev=BLEURT_REV,tensorflow=version("tensorflow"),
                bleurt_scorer=type(scorer).__name__,bleurt_batching_check=getattr(scorer,"pilot_batching_check",None))
dump_atomic(ROOT/"manifest.json",identity)
"""

REPORT = """
from IPython.display import display, FileLink
summary, effects, by_genre = summarize(scores)
tables = {"summary":summary, "paired":effects, "by-genre":by_genre,
          "paired-zero":control_check, "sensitivity":robustness}
for name, table in tables.items():
    table.to_csv(ROOT/f"{name}.tsv",sep="\\t",index=False)
cols = ["arm","n","copy_n","copy_pct","short_exact_n","non_english_n","non_english_pct","copy_or_non_english_pct",
        "BLEURT","chrF","sec_per_sentence","delta_BLEURT","delta_chrF","keep_copy"]
for (panel, stage), part in summary.groupby(["panel","stage"], sort=True):
    print(panel,stage,"·", "пробный запуск" if SMOKE else "пилот")
    display(part[cols].reset_index(drop=True).round(5))
    if not SMOKE:
        candidates = part.loc[part.keep_copy, "arm"].tolist()
        print("Прошли правило отбора по флагу копирования P3", candidates or "ни один")
        print("При учёте коротких точных копий", part.loc[part.keep_copy_incl_short,"arm"].tolist() or "ни один")
print("Контроль при λ = 0 относительно greedy. Столбец changed показывает число изменившихся ответов.")
display(control_check.round(6))
# Store only the aggregates in the small shareable archive.
aggregate = WORK / (ROOT.name + "-summary.zip")
with zipfile.ZipFile(aggregate,"w",compression=zipfile.ZIP_DEFLATED) as z:
    for name in [*(f"{key}.tsv" for key in tables), "manifest.json"]:
        z.write(ROOT/name, name)
print("Сводка без исходных текстов")
display(FileLink(str(aggregate)))
private_path = WORK / (ROOT.name + "-audit-private.zip")
with zipfile.ZipFile(private_path,"w",compression=zipfile.ZIP_DEFLATED) as z:
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.suffix in {".json",".jsonl",".tsv"}:
            z.write(path, path.relative_to(ROOT))
print("Закрытый архив с переводами, эталонами и контрольными точками", private_path)
"""


def frozen_cell(path):
    if path:
        data = json.loads(Path(path).read_text())
        from .pilot import digest

        encoded = base64.b64encode(zlib.compress(json.dumps(data).encode(), 9)).decode()
        lines = "\n".join(f'    "{t}"' for t in textwrap.wrap(encoded, 108))
        return f'BUNDLE_HASH = "{digest(data)}"\nFROZEN = (\n{lines}\n)'
    return 'BUNDLE_HASH = FROZEN = ""  # Recompute SONAR when no ID list is supplied.'


def sonar_worker():
    core = source("pilot") + "\n" + source("sonar")
    # Keep the optional worker readable without maintaining a second implementation.
    return (
        "SONAR_WORKER = r'''\n" + core + "\nimport sys\n"
        "make_bundle(*map(Path,sys.argv[1:4]))\n"
        + "'''\n"
        + """
def run_sonar_worker(train_path, temp, destination):
    script = temp / "retrieve.py"
    script.write_text(SONAR_WORKER, encoding="utf-8")
    py = temp / "env" / "bin" / "python"
    if not py.is_file():
        subprocess.run(["uv", "venv", "--python", "3.12", str(py.parents[1])], check=True)
    subprocess.run(["uv","pip","install","--python",str(py),"torch==2.9.1","fairseq2==0.8.1",
                    "sonar-space==0.5.0","indic-transliteration==2.3.82","numpy","pyarrow","pandas","tqdm"],check=True)
    env = dict(os.environ)
    env.pop("PYTHONPATH",None)
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    subprocess.run([str(py),"-u",str(script),str(train_path),str(temp),str(destination)],env=env,check=True)
"""
    )


def build(path=None):
    cells = []

    def md(text):
        cells.append(cell("markdown", text))

    def code(text, *, collapse=False):
        body = cell("code", text)
        if collapse:
            body["metadata"] = {"jupyter": {"source_hidden": True}, "tags": ["hide-input"]}
        cells.append(body)

    intro = INTRO
    if not path:
        intro = intro.replace(
            "Внутри сохранены только идентификаторы пяти примеров SONAR и их оценки близости.",
            "Первый проход построит индекс SONAR и сохранит по пять соседей на запрос.",
        )
    md(intro)
    md("## 1. Настройки и окружение")
    code(SETUP)
    code(INSTALL)
    md("""
    ## 2. Выборка и пять соседей SONAR

    Здесь используются собственные выборки из открытого train. Границы и жанры 49 произведений
    восстановлены по [каталогу Mitrasaṃgraha](https://huggingface.co/datasets/dharmamitra/mitrasamgraha-dataset).
    В приложенных ноутбуках нет сохранённой таблицы `dev_set.csv`. Совпадение ID с выборкой
    команды можно проверить, если появится эта таблица или `train_prepared.csv`.

    В P3 dev берут по 10 предложений на жанр с `random_state=42` после очистки. Берём первые
    10 из той же перестановки для P3 и первые 20 для основного пилота. В каждой серии все её запросы
    удалены из поиска. В P2 исключаются другие строки той же книги и близкие повторы по правилу P2.
    В P3 сохраняется поведение функции `retrieve_dev_examples` из исходного кода. Разрешены строки
    той же книги. Из поиска исключена Raghuvaṃśa. Близкие повторы отмечаются для аудита.

    Чтобы пересчитать векторы, задайте `REBUILD_SONAR=True`. Для своего `train_prepared.csv`
    задайте `TEAM_TRAIN_CSV`. При замене файла сохранённые соседи автоматически отключаются.
    SONAR получает санскрит в деванагари, Qwen получает исходную транслитерацию соответствующей серии.

    Параметр `SMOKE=True` предназначен для проверки запуска. В P2 он оставляет по одному запросу
    из каждого жанра, сохраняя исходные примеры. В P3, как в присланном ноутбуке, берёт по два
    запроса на жанр и ищет примеры среди 600 строк, отобранных по произведениям.
    """)
    code(source("pilot"))
    code(sonar_worker(), collapse=True)
    code(frozen_cell(path), collapse=True)
    code(LOAD)
    md("""
    ## 3. Какие запросы сравниваем

    **Language** меняет язык назначения на санскрит, сохраняя пары примеров.
    **Source** заменяет только последнюю исходную фразу другой случайной фразой из этой же серии.
    При всех λ используется одна и та же перестановка без совпадений и близких повторов.
    Целевой перевод запроса не попадает ни в один промпт.
    """)
    code(source("prompts"))
    code(MATERIALIZE)
    md(r"""
    ## 4. Контрастивное декодирование

    Для каждого продолжения обе ветви видят одинаковые уже сгенерированные токены.
    Из вероятностей на настоящем запросе вычитаем взвешенные вероятности на контрольном.
    Берём логарифм положительной разности. Остальные токены получают $-\infty$.

    $$s(v)=\log\big(\max(0,\ p(v\mid x,y_{<t})-\lambda\,p(v\mid x',y_{<t}))\big).$$

    Эта реализация воспроизводит вычисление [EnsembleLogitsProcessor](https://github.com/ZurichNLP/ContraDecode/blob/261cb0de634414faf2d1d5b856b437988c2e462b/translation_models/m2m100.py#L21-L51)
    для независимых пар. См. также [реализацию для LLaMA](https://github.com/ZurichNLP/ContraDecode/blob/261cb0de634414faf2d1d5b856b437988c2e462b/translation_models/llama.py)
    и [статью Sennrich et al.](https://arxiv.org/abs/2309.07098).
    """)
    code(source("decode"))
    code(CHECK)
    md("""
    ## 5. Генерация

    Время на предложение равно времени GPU для всей группы, делённому на число реальных запросов.
    Загрузка моделей, токенизация, поиск и оценка не входят. Для P3 отдельно учитываем время
    повторной генерации. Завершённые группы записываются сразу. Повторный запуск в той же папке
    пропускает группы с подходящей подписью и проверенной контрольной суммой.

    Дополнительно к девяти вариантам запускаем обе ветви с λ = 0 для каждого запроса.
    Это проверка чувствительности greedy к изменению размера батча в FP16. Сравнение с обычным
    greedy вынесено в `paired-zero.tsv` и не влияет на отбор.
    """)
    code(RUN)
    md("""
    ## 6. Оценка и решение

    Считаем [BLEURT-20](https://github.com/google-research/bleurt) и среднее предложение за предложением
    chrF2 (0–100), в том числе для пустых ответов. Для ускорения BLEURT-20 используем
    [группировку по длине](https://github.com/google-research/bleurt#length-based-batching) только после
    сверки со стандартным расчётом на восьми парах разной длины с отклонением не более 0,00001.
    В правиле отбора сравниваем метрики без округления. Оригинальный флаг P3 `copy` требует от 25 букв
    в обоих текстах и более 65% совпавших 5-грамм ответа после снятия диакритики.
    `copy_incl_short` дополнительно учитывает точные совпадения после нормализации, включая короткие.
    `non_english` срабатывает на запрещённую письменность либо на другой язык по langdetect
    при трёх и более словах. Это эвристика, способная ошибаться на именах.

    `keep_copy` применяет условие отбора к исходному флагу P3. Второй расчёт показывает влияние коротких копий.
    В файле `paired.tsv` приведены разности с greedy и описательные парные 95% интервалы по 10 000
    перевыборок внутри жанров. Изменения долей указаны в процентных пунктах. Интервалы не учитывают
    выбор лучшего λ и зависимость предложений внутри книги.

    В `sensitivity.tsv` видно, сохраняется ли вывод на P2 без запросов из Raghuvaṃśa и на P3 без
    запросов, у которых среди пяти примеров есть близкий повтор. Там же приводим сравнение каждого λ
    с контрольным запуском обеих ветвей при λ = 0. Все исходные строки остаются в основном расчёте.
    """)
    code(source("evaluate"))
    code(SCORE)
    code(REPORT)
    md("""
    **Для обсуждения с командой** достаточно архива `*-summary.zip` на вкладке Output.
    Архив `*-audit-private.zip`, файлы `*-private.json*` и папка `checkpoints` содержат тексты.
    Они предназначены для внутреннего анализа. Для продолжения расчёта распакуйте закрытый
    архив и укажите путь к папке `checkpoints` в параметре `RESUME_CHECKPOINTS`.
    Прежде чем менять декодер, проверьте случаи, где пропала копия, и те, где упало качество.
    """)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": cells,
        "metadata": {
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "GPU", "isInternetEnabled": True},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--neighbors", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    options = parser.parse_args()
    notebook = build(options.neighbors)
    options.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
