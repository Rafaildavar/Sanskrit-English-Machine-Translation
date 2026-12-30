# Цели по произведениям Mitrasaṃgraha

В таблице 3 GEMBA для NLLB относится к дообученной NLLB 3.3B. Приоритетные сравнения фиксируем до test. [Mitrasaṃgraha, таблица 3](https://aclanthology.org/2026.wmt-main.27.pdf#page=5)

| Произведение | ID авторского файла | GEMBA статьи | Наш вариант |
|---|---|---:|---|
| Tattvasaṃgraha | `T04tat` | 47,6 | E5 |
| Bhāgavata-Purāṇa | `GP10bhp` | 46,0 | E2 |
| Śatapatha-Brāhmaṇa | `GV03sb` | 50,0 | E3 |
| Ṛgveda | `GV01rvh` | 61,7 | E3 |

## Протокол

- Оценка принимает предсказания с полного официального test только после `freeze`. Сверяем ID и хеш файла предсказаний. Для срезов дополнительно проверяем, что совпадает состав соответствующего авторского TSV с учётом кратности повторяющихся пар. Bhagavadgītā и Yogavāsiṣṭha остаются диагностическими срезами. [Авторские TSV](https://github.com/dharmamitra/mitrasamgraha-dataset)
- `score` считает corpus chrF2, документную chrF2 со своей маркировкой и парные разности с 95%-м сегментным bootstrap. Локальный BLEURT-20 доступен при установленном пакете `bleurt` и явном пути к весам. Его шкала в отчёте — исходная шкала BLEURT-20. [BLEURT](https://github.com/google-research/bleurt)
- Для прямого сравнения со статьёй `--paper-scores` принимает результаты воспроизведённого оценивания с полным набором ID, предсказаниями, версией, шкалой и способом агрегации. GEMBA требует хеш авторского промпта, reference-based режим и зафиксированного Gemini 3.1 Flash Lite. До подтверждения эквивалентности отчёт показывает статус `unverified`.
- Выборку до 100 однозначных употреблений фиксируем по санскриту. Экспертам передаём `expert-tasks.jsonl`. После разметки считаем `python -m sanskrit_mt score-experts --key … --annotations … --work-links …` с приватным `expert-key.jsonl`. Автоматическое совпадение с эквивалентом публикуем как proxy. [Инструкция разметки](../../sanskrit_mt/terminology/README.md)

## Формат внешнего оценивания

В JSON укажи `freeze_id`, объект `protocols` и массив `scores`. Ключ протокола — `chrf`, `bleurt` или `gemba`. У протокола есть `version`, `source` (воспроизводимый код либо описание), `aggregation`, `scale: "0-100"` и подтверждённый оператором `paper_equivalent`. Для BLEURT укажи `checkpoint: "BLEURT-20"`, для GEMBA — `judge: "Gemini 3.1 Flash Lite"`, `reference_based: true` и `prompt_sha256`.

У каждой оценки есть `system` (например, `e3@main`), `metric`, `scope` (`all` или ID произведения), `value`, `ids_sha256` и `predictions_sha256`. Хеши доступны в манифесте test и отчёте `score`. Для парного интервала по GEMBA приложи `segment_scores` как отображение ID → балл для варианта и контроля. Используй `aggregation: "mean of segment scores"`, если именно так вычислен агрегат.
