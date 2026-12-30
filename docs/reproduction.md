# Reproducing the translation study

[Overview](../README.md) · [Results and figures](experiments.md) · [Notebook inputs](../notebooks/README.md) · [Report source](../report/main.tex)

## Check the published numbers

Run commands from the repository root. To work offline, use a Python environment that already contains NumPy. In a new checkout the only dependency for these checks is NumPy.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "numpy>=1.26,<3"
.venv/bin/python scripts/verify_results.py
```

The checks read the public archive. They do not download data, score new translations or train models. Run without Python's `-O` flag because the H3 and H4 programs use assertions.

| Evidence | What the check establishes |
|---|---|
| [IndicTrans2 A0/A4](../report/evidence/adapters/indictrans2-test.tsv) | The notebook's saved table agrees with the test counts and metrics in the report data. |
| [NLLB decoding](../history/decoding-results.tsv) and [H3](../history/cloud3-h3-reproduce.md) | The reported gain matches the two fixed-checkpoint scores. The replication uses the same 17 families and 10,000 paired draws to reconstruct scores and effects. |
| [H4](../history/cloud4-reproduce.md) | The group totals reproduce 427 estimates with intervals and leave-one-group-out ranges, including the draft and candidate-selection studies. |
| [P2 and the P3 training pilot](../report/evidence/verify_retrieval.py) | The original holdout totals agree with genre means. The training pilot retains its stated denominators, copy counts, 74 token margins and retry arithmetic. |
| [P0 and P3 test samples](../report/evidence/verify_rag.py) | The pooled counts reconstruct 23 corpus rows. On 300 matched IDs, eight systems yield 52 comparisons across metrics and subsets, with uncertainty by passage and by work. |
| [Report bundle](../report/overleaf.zip) | The files inside the Overleaf archive match the checked-in source and evidence. |

The [evidence index](../report/evidence/README.md) identifies every input. To run one calculation, execute the corresponding `verify_*.py` file in `report/evidence/`. H3 and H4 use group totals. The matched P3 study uses individual numeric scores. The assistant’s individual H4 outputs and review session remain private. Aggregate checks cannot reconstruct the original assistant or provide independent expert evaluation.

### Rebuild the retrieval evidence from the original exports

With Git history containing [the Qwen comparison](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/tree/7b2febddd41ade81069072229c07b1bc215b8f40), run the following from the repository root. This optional step rewrites the files in [`report/evidence/rag/`](../report/evidence/rag/). It reads the pinned Git blobs, verifies the prompt digests, matches sources and references by ID, and recomputes the original corpus scores and sentence chrF2. It uses saved BLEURT values and makes no inference requests.

```bash
.venv/bin/python -m pip install "sacrebleu==2.6.0"
.venv/bin/python -m scripts.build_rag_evidence
```

See the [Qwen4 run guide](../scripts/sonar_api/README.md) for generation and the separate BLEURT-20 check.

## Local pipeline

Use Python 3.12 and `uv` for NLLB. The [lockfile](../uv.lock) fixes the package versions for the local pipeline. The Kaggle and Colab notebooks manage their own dependencies. They use different versions of Transformers.

```bash
uv sync --locked --python 3.12 --extra cpu
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m sanskrit_mt --help
```

Run the following separately if you want to download the public corpus. The [baseline configuration](../configs/baseline.toml) pins the data and NLLB revisions and records file checksums. The expected counts are 391,541 training pairs, 5,587 validation pairs and 5,552 test pairs. The audit checks the files. It does not evaluate the model on the test set.

```bash
.venv/bin/python -m sanskrit_mt audit
```

For the optional B0 translation check, allow space for the model weights and cached data. Use the validation split for development.

```bash
.venv/bin/python -m sanskrit_mt b0 --split validation --limit 32 --batch-size 1 --device cpu --dtype float32
```

For local run tracking use `.venv/bin/python -m tracking ui`. Keep local MLflow databases, model checkpoints and per-passage responses out of Git.

## Build the paper

Import [overleaf.zip](../report/overleaf.zip) as a new project, select `main.tex` and choose XeLaTeX. For a local build run the commands below from the repository root. The first Tectonic run may download TeX packages.

```bash
cd report
tectonic main.tex
```

This produces `report/main.pdf`. The [submitted PDF](../report/sanskrit-english.pdf) and the [Overleaf instructions](../report/README.md) are included for readers who do not have a TeX installation.

## Experiment records

| Task | Entry point |
|:--|:--|
| Reproduce the dictionary comparison | [IndicTrans2 on Kaggle](../notebooks/indictrans2-a0-a4.ipynb) |
| Train NLLB adapters | [Training plan](../history/decisions/0004-colab-experiments.md) · [Colab](../notebooks/Experiments.ipynb) · [Kaggle](../notebooks/Experiments-Kaggle.ipynb) |
| Inspect the first controlled studies | [Guide](../history/two-studies.md) · [Results](../history/colab-results.md) |
| Reproduce the second round | [Input requirements](../history/cloud2-colab.md) · [Repetition](../notebooks/H1.1-RepeatWindow.ipynb) · [Word sense](../notebooks/H2.1-Guided.ipynb) |
| Inspect the paired replication | [Sampling, search and scoring](../history/cloud3-methods.md) · [Analysis plan](../history/decisions/0072-selective-decoding.md) · [Verification](../history/decisions/0076-quality-verification.md) |
| Trace a result to its first publication | The [log of 38 runs](../history/cloud3-runs.md) links each run to its plan, report, data and original commit. The 30 reports cover overlapping samples. |
| Check direct translation and draft editing | [Protocol](../history/decisions/0091-translation-threshold.md) · [Matched pairs](../history/decisions/0096-draft-experiment.md) · [Recalculate H4](../history/cloud4-reproduce.md) |
| Reuse aggregate results | [Training and first round](../history/translation-results-en.tsv) · [Second round](../history/cloud2-translation-results-en.tsv) · [42 English result rows](../history/cloud3-translation-results-en.tsv) |

The aggregate reports can be inspected without running a model. Reproducing the controlled Colab studies requires the corresponding private input bundle and a GPU. For the 340-passage study we ran inference on CPU. The repository documents its protocol and reports aggregate results. The input bundles, adapter weights, per-passage outputs and review keys remain private.

<details>
<summary>Практическое руководство по NLLB на русском языке</summary>

Берём готовую модель NLLB-200 Distilled 600M и дообучаем её переводить с санскрита на английский на парах из Mitrasaṃgraha. LoRA позволяет обучить небольшой набор дополнительных параметров и сохранить исходные веса. `control` показывает, как модель переводит после обычного дообучения. В E1–E5 проверяем, помогают ли отбор пар, баланс жанров, разбиение слов и подсказки для многозначных терминов. [План пяти экспериментов](../history/decisions/0004-colab-experiments.md)

В результатах можно посмотреть, что уже измерили и какие выводы позволяют сделать прогоны. В истории описано, где найти графики, параметры и сохранённые переводы. [Результаты и графики](../history/results.md#серия-lora-в-colab-и-kaggle) · [История запусков](../history/README.md)

### Запуск

Нужны Python 3.12 и доступ к закреплённым файлам Hugging Face при первом скачивании. Команды запускаются из корня проекта.

```bash
uv sync --locked
.venv/bin/python -m sanskrit_mt audit
.venv/bin/python -m sanskrit_mt b0 --split validation --limit 32 --batch-size 1 --device cpu --dtype float16
.venv/bin/python -m sanskrit_mt train-terms
.venv/bin/python -m sanskrit_mt link-works
.venv/bin/python -m sanskrit_mt link-works --splits train
.venv/bin/python -m tracking ui
```

[Общий конфиг](../configs/baseline.toml) фиксирует версии, языковые коды, параметры токенизации и B1. Манифест аудита, предсказания и терминологические материалы лежат в `.cache/sanskrit-mt/` и приложены к соответствующим запускам MLflow. Свободный диск можно выбрать общим параметром `--work-dir`. Сводка фактических измерений и опубликованных ориентиров находится в [таблице результатов](../history/results.md).

### B1 на GPU

Открой [ноутбук B1](../notebooks/B1.ipynb) в Kaggle или Colab. После успешного smoke он настроен на `STAGE = "pilot"` с 8 обновлениями и эффективным батчем 512. Для повторной проверки выбери [smoke](../configs/b1-smoke.toml). [Конфиг pilot](../configs/b1-pilot.toml) и общий конфиг задают бюджеты. Ноутбук выгрузит ZIP журнала и выведет путь к манифесту выбранного чекпойнта.

```bash
.venv/bin/python -m sanskrit_mt import-runs path/to/b1-run.zip
.venv/bin/python -m sanskrit_mt b1-eval --checkpoint path/to/b1-run-dir --split validation
```

Для повторной оценки нужны выбранный каталог `checkpoint-*` и расположенный рядом `checkpoint-manifest.json`. Для возобновления нужны последний `checkpoint-*`, включая состояние AdamW, прежний конфиг и тот же `--work-dir`. После фиксации метода итоговую оценку запускают на полном test.

[Протокол эксперимента Рафаила](../sanskrit_mt/terminology/README.md) содержит команды настройки и схему экспертной проверки.

### Код обучения LoRA

Ноутбуки запускают команду `python -m sanskrit_mt experiment-train`. В `sanskrit_mt/experiments/training.py` находятся цикл дообучения, валидация и сохранение чекпойнтов. В `data.py` реализованы отбор пар для E1 и E2 и обработка исходного текста для E3–E5. [Код обучения](../sanskrit_mt/experiments/training.py) · [Подготовка данных](../sanskrit_mt/experiments/data.py) · [Конфигурация](../configs/experiments.toml)

### Серия LoRA в Colab

Открой [Experiments.ipynb](../notebooks/Experiments.ipynb) в Colab. По умолчанию ноутбук берёт исходники из публичной ветки `main`. Для запуска с ZIP в My Drive выбери `SOURCE_MODE = "zip"`. Первый запуск — `control` с `ACTION = "smoke"`. Затем переключись на `train` и запускай контроль и E1–E5 по одному. ZIP журнала и чекпойнты сохраняются на Google Drive. Методика, порядок фиксации результатов и сравнение с публикацией описаны в [плане обучения](../history/decisions/0004-colab-experiments.md) и [плане оценки по произведениям](../history/decisions/0005-paper-work-slices.md).

Для локальной разработки и проверки стиля:

```bash
uv sync --locked --extra experiments
uv run --locked ruff check sanskrit_mt tests scripts tracking.py
```

Для проверки ноутбуков на неопределённые имена запустите `uv run ruff check --select F821 notebooks`.

### Серия LoRA в Kaggle

Открой ноутбук и прикрепи ZIP исходников через **Add Input** как приватный датасет. Версия `sanskrit-experiments-source.zip` с чекпойнтами каждые 16 шагов собрана из коммита `828f2f2`. [Ноутбук Kaggle](../notebooks/Experiments-Kaggle.ipynb) · [Ревизия архива](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/828f2f2b95759782629bcad6d6b13b4aac5717df)

Чтобы пересобрать этот архив, выполни команду из корня репозитория.

```bash
git archive --format=zip -o sanskrit-experiments-source.zip 828f2f2b95759782629bcad6d6b13b4aac5717df
```

Для сборки архива из текущей ревизии подставь `HEAD`.

Включи **Internet**, выбери **GPU T4** и укажи нужный `CONDITION`. Для фонового запуска используй **Save Version → Save & Run All**. После завершения скачай ZIP журнала в **Output → sanskrit-experiments → journals**. Сохрани `work/` для возобновления и повторной оценки.

</details>
