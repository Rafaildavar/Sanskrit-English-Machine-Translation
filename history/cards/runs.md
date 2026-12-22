# Журнал трёх карточек · 21–22 декабря 2026 года

[К выводам](README.md) · [Манифест MLflow](../cpu/manifest.json) · [Протокол дополнительных проверок](../decisions/0015-research-cards.md)

Все десять запусков выполнены на CPU. Время начала в UTC. Ссылка с полным Run ID ведёт к записи запуска, код опыта ведёт к разбору гипотезы и результата. Метрики и знаменатели доступны в JSON. В последнем столбце указана версия кода при старте.

| Начало, UTC | Карточка | Проверка | Опыт | Run ID | Числа | Git |
|---|---|---|---|---|---|---|
| 21.12 16:09 | 01 | Основное сравнение пяти версий и трёх метрик | [C4](../cpu/c4.md) | [`2d878fa429e54a14ab9a6feb470baa62`](../runs/2d878fa429e54a14ab9a6feb470baa62.md) | [JSON](../cpu/c4.json) | [5f1b118](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/5f1b1180385f0e0577b02b0e8f64ca09a633b6e1) |
| 21.12 16:09 | 03 | Точный повтор отбора из 559 соответствий | [C6](../cpu/c6.md) | [`090672f350374f4c9c5946b3b555b746`](../runs/090672f350374f4c9c5946b3b555b746.md) | [JSON](../cpu/c6.json) | [5f1b118](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/5f1b1180385f0e0577b02b0e8f64ca09a633b6e1) |
| 21.12 16:33 | 01 | Дубли, замена версии и исключение глав | [C4b](../cpu/c4b.md) | [`235925ee3e034ccf89c4fde1f7c182c6`](../runs/235925ee3e034ccf89c4fde1f7c182c6.md) | [JSON](../cpu/c4b.json) | [da55fb4](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/da55fb4fd8ad2b174bafab3bfc325987f8b53244) |
| 21.12 20:30 | 02 | Шаблоны, полные события и 714 самостоятельных выходов | [C5](../cpu/c5.md) | [`f71c8fa1def94b06954d141a444ed771`](../runs/f71c8fa1def94b06954d141a444ed771.md) | [JSON](../cpu/c5.json) | [f0060f3](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/f0060f36f0c21dccf4cfda81ad475f0897f502ae) |
| 21.12 20:38 | 02 | Проверка направления по залогу | [C5b](../cpu/c5b.md) | [`c26ed5f16aa7426bb4685226c3681642`](../runs/c26ed5f16aa7426bb4685226c3681642.md) | [JSON](../cpu/c5b.json) | [f4a6fc9](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/f4a6fc93f80a04ac56c9bfdbfbc00fad3b67ee29) |
| 22.12 05:02 | 02 | Выбор ответа для всех шести порядков слов | [C5c](../cpu/c5c.md) | [`5b18f94aad6140009d69800ff1f44772`](../runs/5b18f94aad6140009d69800ff1f44772.md) | [JSON](../cpu/c5c.json) | [1eccaea](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/1eccaea7a1a96cb744a2e85f7e7bce0cede3dee1) |
| 22.12 05:03 | 03 | Потеря одного голоса, ничьи и разбор единогласия | [C6c](../cpu/c6c.md) | [`7776010b460e4a1bba7a512b9ba3276a`](../runs/7776010b460e4a1bba7a512b9ba3276a.md) | [JSON](../cpu/c6c.json) | [1eccaea](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/1eccaea7a1a96cb744a2e85f7e7bce0cede3dee1) |
| 22.12 05:08 | 01 | Нумерация стихов и совместное ограничение выборки | [C4e](../cpu/c4e.md) | [`2fb0f8c4122a48069160747b4d869332`](../runs/2fb0f8c4122a48069160747b4d869332.md) | [JSON](../cpu/c4e.json) | [97dfe6b](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/97dfe6b869cf1de65ead9eb64419b94f0e2c6404) |
| 22.12 05:15 | 02 | Чтение 714 выходов ИИ с закрытым ключом | [C5d](../cpu/c5d.md) | [`da5e06ec96f34f3989d1b373cfa26353`](../runs/da5e06ec96f34f3989d1b373cfa26353.md) | [JSON](../cpu/c5d.json) | [d796917](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/d7969175a09261a30e5241fa301295fccb5dc0ae) |
| 22.12 05:25 | 02 | 828 самостоятельных переводов коротких событий | [C5e](../cpu/c5e.md) | [`f9f4e15ec93a49439987c54faedfc464`](../runs/f9f4e15ec93a49439987c54faedfc464.md) | [JSON](../cpu/c5e.json) | [72e1440](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/commit/72e1440c206989b733ea7b78f09e142f44f24a20) |

Проверка целостности связывает каждый Run ID с исходной заметкой, параметрами, метриками, версией модуля и хешем сводки. Запуски с повторным использованием кэша могут показывать только время его чтения и подсчёта итогов. По этим значениям нельзя сравнивать скорость моделей. Флаг `git_dirty` в манифесте относится ко всей рабочей копии. Для модулей расчёта отдельно сверены SHA‑256 с историей Git.

## Последовательность решений

1. В карточке 01 расширили пилот, обнаружили дубли и проверили эффект на тех же парах после исключений. Частичную границу в 6.23 учли в таблице нумерации.
2. В карточке 02 от шаблонов перешли к 46 корпусным событиям. Отдельно проверили залог, шесть порядков при фиксированном словаре и самостоятельные ответы. Для [C5d](../decisions/0016-card-role-reading.md) и [C5e](../decisions/0018-card-short-reading.md) метки ИИ сохранены до раскрытия ключа. [Причина проверки коротких входов](../decisions/0017-card-short-input.md) записана до новых переводов.
3. В карточке 03 воспроизвели исходные счётчики и проверили чувствительность к границам английских фрагментов, составу произведений, доступным голосам и разрыву ничьих.

Вспомогательные проверки из общего плана проекта в эти десять запусков не входят. Новые предсказания на официальном test не получали.
