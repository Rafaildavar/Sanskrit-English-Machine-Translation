# Sanskrit–English Machine Translation

**Rafail Davar и Yulia Vasilyeva.** Отчёт на английском языке оформлен по шаблону курса `NLP Course Template`. В документе одна колонка, чёрный текст и графики на белом фоне. Под заголовком стоят имена авторов, дата убрана. Номера страниц расположены внизу по центру. Главный документ — `main.tex` в корне архива.

## Сборка

Загрузите ZIP в Overleaf как новый проект. Выберите `main.tex` и компилятор XeLaTeX. Вёрстка, три рисунка, таблицы и формулы находятся в исходниках LaTeX. Сборка не обращается к данным, Python, весам моделей или внешним изображениям.

Локально выполните `tectonic main.tex` в каталоге проекта. Для стандартного TeX Live используйте XeLaTeX, BibTeX, затем ещё два прохода XeLaTeX.

```sh
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

## Где искать результаты

| Файл | Раздел | Содержание |
|---|---|---|
| `main.tex`, `preamble.tex` | Заголовок и оформление | Название, авторы, аннотация, ссылки и нумерация страниц |
| `introduction.tex` | 1 | Мотивация исследования и вклад участников |
| `related_work.tex`, `lit.bib` | 2 | Опубликованные результаты и 26 библиографических записей |
| `model.tex` | 3 | IndicTrans2, NLLB, словарь, генерация и выбор кандидатов |
| `dataset.tex` | 4 | Отбор и очистка пар, исключение пересечений, семейства произведений |
| `experiments.tex` | 5 | Метрики, обучение, правила сравнения и интервалы |
| `results.tex` | 6.1 | A0/A4, обучение и повторы NLLB, H1–H3, лексика и смысл |
| `direct.tex` | 6.2 | H4, предельное качество выбора, частичная замена, подмена эталонов и эксперимент с черновиком |
| `retrieval.tex` | 6.3 | Исходный P2, воспроизведённые условия на train, P3, контрастивное декодирование и повторные попытки |
| `conclusion.tex` | 7 | Выводы, ограничения и дизайн следующей проверки |
| `audit.tex` | A, B | Дополнительные эксперименты, проверки метрик, результаты по жанрам и воспроизводимость |

## Как читать сравнения

- У IndicTrans2 оценён очищенный официальный тест из 5 552 пар. У NLLB приведены валидация и внутренние выборки за пределами предъявлений адаптерам. Для NLLB итогового балла на официальном тесте нет.
- В H4 ассистент Codex на основе GPT-6 переводил с IAST без английских эталонов. Средний BLEURT-20 сравнивался с 0,50. Веса NLLB оставались замороженными. В H4.1 черновик показывали на одной фразе из каждой пары, поэтому при сравнении двух режимов использованы разные исходники. Проверку отношений H4 проводил тот же ассистент. Независимой оценки специалистов по санскриту нет.
- В исходном P2 авторы объединили подготовленные train и test, затем разделили группы произведений. У двух режимов с десятью примерами оценены 179 из 180 запросов. Ведийские +6,55 относятся к E2 против E0. Добавка от ограничения жанра при фиксированном поиске равна +1,33, интервал включает ноль. Цель P2 равнялась 0,60 BLEURT.
- В новом пилоте исходный `train_prepared.csv` был недоступен. Использован восстановленный публичный train. Для 41 проверенного идентификатора совпали доступные фрагменты, документ и жанр. Пилот P2 охватывает 120 запросов. Все 60 идентификаторов P3 входят в эти 120. Отдельная проверка повтора выполнена после просмотра ошибок. Условия и знаменатели нельзя объединять.
- В таблицах P2 и P3 основной chrF2 — среднее посегментных оценок. Для основных сравнений NLLB и IndicTrans2 используется корпусная оценка. Метрики BLEURT в наших опытах приведены на исходной шкале. В таблице литературного обзора сохранено умножение на 100.

## Проверка без GPU

Для расчётов H3 и H4 нужны Python 3 и NumPy. Проверка таблиц Qwen3 использует стандартную библиотеку. Запускайте команды из каталога, где находится `main.tex`, без флага `-O`.

```sh
python3 evidence/verify_cloud3_h3.py
python3 evidence/verify_cloud4.py
python3 evidence/verify_retrieval.py
```

Скрипты H3 и H4 адаптированы из опубликованных инструкций к данным рядом с ними. Проверяются средние, доверительные интервалы и чувствительность к исключению групп. Для H4 пересчитываются 427 оценок с интервалами, включая эксперимент с черновиком и верхнюю границу при выборе готового перевода. Для Qwen3 проверяются размеры выборок, согласованность средних по жанрам, условие выбора, 74 шага копирования и арифметика повторных попыток.

Файлы в `evidence/` нужны только для сверки. `evidence/README.md` объясняет происхождение таблиц и ограничения. Индивидуальные переводы, закрытые входные данные, журнал сеанса и веса в архив не включены. Агрегаты не позволяют заново оценить отдельные ответы или независимо пересчитать перестановочный тест по парам.

## Источники проекта

- Для разделов 3–5 использованы [конфигурация][config], [бюджет LoRA][recipe] и [правила отбора][protocol].
- Для раздела 6.1 см. [IndicTrans2][indic], [обучение NLLB][train], [контроль повторов][decode], [метрики][roles], [H1 и H2][round1], [эффекты][effects1], [H1.1 и H2.1][round2], [контекст][rank] и [подсказки][effects2]. Пример с `patram` взят из строки 129 валидации при нумерации с нуля.
- Для H3 см. [шесть метрик][scores], [парные сравнения][effects], [словарные совпадения][lexical], [пересчёт][reproduce], [проверку по эталону][reading], [проверку по санскриту][relations] и [анализ всех кандидатов][coverage].
- Для раздела 6.2 см. [H4][direct], [H4.1][draft] и [пересчёт по группам][sums].
- Для раздела 6.3 использованы предоставленные `findings_report.md`, `p2-exp.ipynb` и `p3-exp-fixed-3.ipynb`. В последнем нет сохранённых результатов. Данные прогонов на train взяты из [итогов пилота][pilot]. Код доступен в [ноутбуке Kaggle][kaggle] и [ноутбуке проверки][audit].

[indic]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/379d1b80acb6dbf98e5ad5fc1e0253b337665f5f/notebooks/indictrans2-a0-a4.ipynb
[config]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/configs/baseline.toml
[recipe]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/configs/experiments.toml
[protocol]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/cloud3-methods.md
[train]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/translation-results-en.tsv
[decode]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/decoding-results.tsv
[roles]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/colab-controls.csv
[round1]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/colab-scores.tsv
[effects1]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/colab-effects.tsv
[round2]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/cloud2-results.md
[rank]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/context-transfer.md
[effects2]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/cloud2-h2-effects.tsv
[scores]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/cloud3-h3-scores.tsv
[effects]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/cloud3-h3-effects.tsv
[lexical]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/cloud3-h3-lexical.md
[reproduce]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/cloud3-h3-reproduce.md
[reading]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/cloud3-h3-reading.md
[relations]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/cloud3-h3-relations.md
[coverage]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/b833f9ed20ff3d71bc846327e35e0e9ba673101f/history/cloud3-h3-coverage.md
[direct]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/history/cloud4-results.md
[draft]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/history/cloud4-draft.md
[sums]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/history/cloud4-reproduce.md
[pilot]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/history/contrastive/RESULTS-EN.md
[kaggle]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/notebooks/Contrastive-Decoding-Kaggle.ipynb
[audit]: https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/notebooks/Contrastive-Output-Audit.ipynb
