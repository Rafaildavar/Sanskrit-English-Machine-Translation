# Sanskrit-English-Machine-Translation
Our study focuses on preserving the intended meaning of Sanskrit texts, rather than producing fluent English alone. An incorrect interpretation of an ambiguous word, technical term, or expression can distort the source passage and make a machine-generated translation less useful for researchers and translators.

## Как устроены эксперименты

Берём готовую модель NLLB-200 Distilled 600M и дообучаем её переводить с санскрита на английский на парах из Mitrasaṃgraha. LoRA позволяет обучить небольшой набор дополнительных параметров и сохранить исходные веса. `control` показывает, как модель переводит после обычного дообучения. В E1–E5 проверяем, помогают ли отбор пар, баланс жанров, разбиение слов и подсказки для многозначных терминов. [План пяти экспериментов](history/decisions/0004-colab-experiments.md)

В результатах можно посмотреть, что уже измерили и какие выводы позволяют сделать прогоны. В истории описано, где найти графики, параметры и сохранённые переводы. [Результаты и графики](history/results.md#серия-lora-в-colab-и-kaggle) · [История запусков](history/README.md)

## Запуск

Нужны Python 3.12 и доступ к закреплённым файлам Hugging Face при первом скачивании. Команды запускаются из корня проекта.

```bash
uv sync
.venv/bin/python -m sanskrit_mt audit
.venv/bin/python -m sanskrit_mt b0 --split validation --limit 32 --batch-size 1 --device cpu --dtype float16
.venv/bin/python -m sanskrit_mt train-terms
.venv/bin/python -m sanskrit_mt link-works
.venv/bin/python -m sanskrit_mt link-works --splits train
.venv/bin/python -m tracking ui
```

[Общий конфиг](configs/baseline.toml) фиксирует версии, языковые коды, параметры токенизации и B1. Манифест аудита, предсказания и терминологические материалы лежат в `.cache/sanskrit-mt/` и приложены к соответствующим запускам MLflow. Свободный диск можно выбрать общим параметром `--work-dir`. Сводка фактических измерений и опубликованных ориентиров находится в [таблице результатов](history/results.md).

## B1 на GPU

Открой [ноутбук B1](notebooks/B1.ipynb) в Kaggle или Colab. После успешного smoke он настроен на `STAGE = "pilot"` с 8 обновлениями и эффективным батчем 512. Для повторной проверки выбери [smoke](configs/b1-smoke.toml). [Конфиг pilot](configs/b1-pilot.toml) и общий конфиг задают бюджеты. Ноутбук выгрузит ZIP журнала и выведет путь к манифесту выбранного чекпойнта.

```bash
.venv/bin/python -m sanskrit_mt import-runs path/to/b1-run.zip
.venv/bin/python -m sanskrit_mt b1-eval --checkpoint path/to/b1-run-dir --split validation
```

Для повторной оценки нужны выбранный каталог `checkpoint-*` и расположенный рядом `checkpoint-manifest.json`. Для возобновления нужны последний `checkpoint-*`, включая состояние AdamW, прежний конфиг и тот же `--work-dir`. После фиксации метода итоговую оценку запускают на полном test.

[Протокол эксперимента Рафаила](sanskrit_mt/terminology/README.md) содержит команды настройки и схему экспертной проверки.

### Код обучения LoRA

Ноутбуки запускают команду `python -m sanskrit_mt experiment-train`. В `sanskrit_mt/experiments/training.py` находятся цикл дообучения, валидация и сохранение чекпойнтов. В `data.py` реализованы отбор пар для E1 и E2 и обработка исходного текста для E3–E5. [Код обучения](sanskrit_mt/experiments/training.py) · [Подготовка данных](sanskrit_mt/experiments/data.py) · [Конфигурация](configs/experiments.toml)

### Серия LoRA в Colab

Открой [Experiments.ipynb](notebooks/Experiments.ipynb) в Colab. По умолчанию ноутбук клонирует ветку `Experiments/R` из GitHub. Для приватного репозитория добавь в Colab Secrets токен `GITHUB_TOKEN` с правом чтения репозитория и включи доступ для ноутбука. Для запуска с ZIP в My Drive выбери `SOURCE_MODE = "zip"`. Первый запуск — `control` с `ACTION = "smoke"`. Затем переключись на `train` и запускай контроль и E1–E5 по одному. ZIP журнала и чекпойнты сохраняются на Google Drive. Методика, порядок фиксации результатов и сравнение с публикацией описаны в [плане обучения](history/decisions/0004-colab-experiments.md) и [плане оценки по произведениям](history/decisions/0005-paper-work-slices.md).

Для локальной разработки и проверки стиля:

```bash
uv sync --extra experiments
uv run ruff check .
```

Ruff проверяет Python и ноутбуки. Для docstring используется конвенция Google.

### Серия LoRA в Kaggle

Открой ноутбук и прикрепи ZIP исходников через **Add Input** как приватный датасет. Версия `sanskrit-experiments-source.zip` с чекпойнтами каждые 16 шагов собрана из коммита `828f2f2`. [Ноутбук Kaggle](notebooks/Experiments-Kaggle.ipynb) · [Ревизия архива](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/828f2f2b95759782629bcad6d6b13b4aac5717df)

Чтобы пересобрать этот архив, выполни команду из корня репозитория.

```bash
git archive --format=zip -o sanskrit-experiments-source.zip 828f2f2b95759782629bcad6d6b13b4aac5717df
```

Для сборки архива из текущей ревизии подставь `HEAD`.

Включи **Internet**, выбери **GPU T4 x2** и укажи нужный `CONDITION`. Для фонового запуска используй **Save Version → Save & Run All**. После завершения скачай ZIP журнала в **Output → sanskrit-experiments → journals**. Сохрани `work/` для возобновления и повторной оценки.
