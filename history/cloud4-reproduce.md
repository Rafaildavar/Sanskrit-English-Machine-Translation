# Как перепроверить результат H4

[Выводы по-русски](cloud4-results.md) · [Проверка черновика](cloud4-draft.md) · [25 строк для таблицы](cloud4-translation-results-en.tsv) · [Проект](../README.md)

## Что можно проверить с открытыми файлами

В [сводных счётчиках](cloud4-totals.json) находятся размеры групп, суммы оценок и счётчики совпадающих фрагментов без текстов, названий книг и идентификаторов предложений. Код ниже сверяет их со [сводным отчётом](cloud4-results.json). Он перестраивает все шесть показателей, запланированные разности, их интервалы и диапазоны после исключения каждой группы. Дополнительно он проверяет опыт с черновиком, шесть эффектов подмены эталона и пределы выбора из готовых списков. Полный текстовый поиск, аудит исходных переводов, повторный запуск нейросетей, пофразовые победы и расчёт перестановочного p требуют закрытых данных.

Нужны только NumPy и Python. Проверяли с Python 3.12.9 и NumPy 2.5.5. Из корня репозитория выполните следующий блок как скрипт Python, без режима `-O`. Загрузок по сети и запуска переводчика нет. Неокруглённые средние сравниваются с 0,50. Допуск для открытой сверки равен 0,00000001.

```python
"""Reproduce H4 corpus scores and paired effects from anonymous group totals."""

import json
from pathlib import Path

import numpy as np


def score(stats, name, w, n):
    """Pool sufficient statistics before computing corpus scores."""
    key = "chrfpp" if name == "chrf" else name
    x = w @ np.asarray(stats[key])
    if name in ("bleurt", "comet", "metricx"):
        return x / (w @ n)
    if name == "bleu":
        out, ref, hits, den = x[:, 0], x[:, 1], x[:, 2:6], x[:, 6:]
        smooth = 0.5 ** np.cumsum(hits == 0, axis=1)
        p = np.where(hits > 0, hits, smooth) / np.maximum(1, den)
        bp = np.exp(np.minimum(0.0, 1 - ref / np.maximum(1, out)))
        return 100 * bp * p.prod(1) ** 0.25 * (hits.sum(1) > 0) * (den[:, 3] > 0)
    assert name in ("chrf", "chrfpp")
    x = x[:, : 18 if name == "chrf" else 24]
    hyp, ref, hits = x[:, 0::3], x[:, 1::3], x[:, 2::3]
    assert (hyp > 0).all() and (ref > 0).all()
    p, r = (hits / hyp).mean(1), (hits / ref).mean(1)
    return 500 * p * r / (4 * p + r)


def estimates(panel):
    """Use identical work-level draws for every comparison in a panel."""
    n = np.asarray(panel["n"])
    k = len(n)
    assert k > 1 and n.min() > 0
    draws = np.random.default_rng(42).multinomial(k, [1 / k] * k, size=10000)
    w = np.vstack([np.ones(k, int), 1 - np.eye(k, dtype=int), draws])

    def summary(v):
        assert np.isfinite(v).all()
        lo, hi = np.quantile(v[1 + k :], [0.0125, 0.9875])
        omit = v[1 : 1 + k]
        return [float(x) for x in (v[0], lo, hi, omit.min(), omit.max())]

    report = {}
    for m in panel["metrics"]:
        y = {a: score(s, m, w, n) for a, s in panel["totals"].items()}
        sign = -1 if m == "metricx" else 1
        effects = {
            a + "-" + b: summary(sign * (y[a] - y[b])) for a, b in panel["pairs"]
        }
        for key, (a, b, c, d) in panel.get("contrasts", {}).items():
            effects[key] = summary(sign * ((y[a] - y[b]) - (y[c] - y[d])))
        if m in ("bleurt", "comet", "metricx"):
            for a, p in panel["budget"].items():
                random = (1 - p) * y["nllb"] + p * y["direct"]
                effects[a + "-expected"] = summary(sign * (y[a] - random))
        report[m] = dict(scores={a: summary(v) for a, v in y.items()}, effects=effects)
    return report


def reproduce(folder):
    """Reconstruct every stored score, interval, and leave-one-group-out range."""
    obs = json.loads((folder / "cloud4-totals.json").read_bytes())
    paper = json.loads((folder / "cloud4-results.json").read_bytes())
    assert obs["draws"] == 10000 and obs["seed"] == 42
    expected = {"H2.1": (400, 20), "H3": (340, 17), "V400": (400, 12)}
    assert set(obs["panels"]) == set(expected) == set(paper["panels"])
    total = 0
    expected.update({"draft": (240, 20)})
    for name, p in (obs["panels"] | {"draft": obs["draft"]}).items():
        assert (sum(p["n"]), len(p["n"])) == expected[name]
        assert set(p["metrics"]) == {
            "bleurt",
            "comet",
            "metricx",
            "chrf",
            "chrfpp",
            "bleu",
        }
        got = estimates(p)
        trial = name == "draft"
        want = (paper["draft"] if trial else paper["panels"][name])["estimates"]
        assert set(got) == set(want)
        for m, r in got.items():
            for kind in ("scores", "effects"):
                assert r[kind].keys() == want[m][kind].keys()
                for key, values in r[kind].items():
                    np.testing.assert_allclose(
                        values, want[m][kind][key], atol=1e-8, rtol=0
                    )
                    total += 1
        for arm in ["edit", "direct"] if trial else ["direct"]:
            v = got["bleurt"]["scores"][arm]
            print(
                name,
                arm,
                f"BLEURT-20 {v[0]:.6f} [{v[1]:.6f}, {v[2]:.6f}]",
                "mean > 0.50",
                v[0] > 0.50,
            )
        if trial:
            print("Edit vs direct", got["bleurt"]["effects"]["edit-direct"][:3])
        else:
            assert got["bleurt"]["scores"]["direct"][0] > 0.50
    for name, p in obs["specificity"].items():
        got = estimates(p)["bleurt"]["effects"]
        check = paper["panels"][name]["diagnostics"]["control"]
        for key in ("nllb", "direct", "interaction"):
            r = check[key]
            np.testing.assert_allclose(
                got[key], [r["delta"], *r["ci975"], *r["leave"]], atol=1e-8, rtol=0
            )
            total += 1
    # A separate diagnostic uses the reference to bound choice within fixed lists.
    limits = paper["selection_limit"]["panels"]
    assert set(limits) == set(obs["selection_limit"]) == {"H2.1", "H3"}
    for name, p in obs["selection_limit"].items():
        cap = limits[name]
        assert sum(p["n"]) == cap["n"] == expected[name][0]
        got = estimates(p)["bleurt"]
        for kind in ("scores", "effects"):
            assert got[kind].keys() == cap["estimates"][kind].keys()
            for a, v in got[kind].items():
                np.testing.assert_allclose(
                    v, cap["estimates"][kind][a], atol=1e-8, rtol=0
                )
                total += 1
        for width, counts in p["possible"].items():
            assert sum(counts) == cap["possible"][width]
            wins = p["exceeds"][width]
            assert sum(wins) == cap["exceeds"][width]
            assert all(0 <= c <= n for c, n in zip(wins, p["n"], strict=True))
            assert all(0 <= c <= n for c, n in zip(counts, p["n"], strict=True))
            best = got["scores"]["max" + width][0]
            print(name, width, f"reference upper bound {best:.6f}")
    print(total, "estimates with intervals and omission ranges reproduced")


if __name__ == "__main__":
    reproduce(Path("history"))
```

Контрольный вывод для основных выборок и число проверенных наборов оценок приведены ниже.

```text
H2.1 direct BLEURT-20 0.568632 [0.542066, 0.593209] mean > 0.50 True
H3 direct BLEURT-20 0.549327 [0.506064, 0.585988] mean > 0.50 True
V400 direct BLEURT-20 0.597057 [0.568529, 0.623967] mean > 0.50 True
draft edit BLEURT-20 0.536756 [0.511641, 0.561048] mean > 0.50 True
draft direct BLEURT-20 0.540052 [0.507975, 0.567342] mean > 0.50 True
Edit vs direct [-0.0032963083436091667, -0.01834933994027477, 0.012954059623492291]
H2.1 10 reference upper bound 0.455819
H2.1 5 reference upper bound 0.451574
H3 10 reference upper bound 0.445240
H3 20 reference upper bound 0.456981
H3 5 reference upper bound 0.441093
427 estimates with intervals and omission ranges reproduced
```

### Устройство таблиц

- `panels` содержит H2.1, H3 и V400 по отдельности. `n` перечисляет число фраз в каждой группе. Один элемент `scores` или `effects` в отчёте содержит пять значений в порядке «среднее или эффект, нижняя граница, верхняя граница, минимум без одной группы, максимум без одной группы». Уровень интервала 97,5%. Перевыбираются целые группы, а строки имеют одинаковый вес. Все варианты внутри выборки получают одни и те же 10 000 перевыборок. Выборки между собой не объединяются.
- Для BLEURT, COMET и MetricX числитель равен сумме оценок, знаменатель числу фраз. В `effects` положительное число всегда выгодно первому варианту, поэтому у потери MetricX знак разности развёрнут. В `scores` записана сама потеря. Для chrF++ идут тройки счётчиков «ответ, эталон, совпало» для шести символьных и двух словных порядков. chrF2 использует первые шесть троек. Для BLEU идут две длины, четыре числителя и четыре знаменателя. Сначала складываем, затем вычисляем корпусную метрику. Значения проверены встречным расчётом SacreBLEU 2.6.0 для каждого варианта.
- `nllb` означает исходную систему данной выборки. `direct` означает независимый от её черновиков перевод ассистентом. `disagreement25`, `disagreement50` и `disagreement75` заменяют указанную долю ответов с наименьшим согласием. `hash` обозначает выбор по хешу вместо согласия. `ridge50` использует [регрессию](decisions/0093-selective-translation.md). Значение `expected` рассчитывается заново в каждой перевыборке как взвешенное среднее двух систем при равновероятной замене. Для V400 исходное ранжирование глобальное. Интервал для правила условен на уже сделанных назначениях, которые при перевыборке групп могут менять суммарную долю замен.
- В `draft` единица анализа есть пара **разных** фраз, всего 240 пар. На каждое семейство приходятся 12 пар. `e1_edit` и `e1_direct` содержат сохранённые результаты NLLB в соответствующих половинах, `edit` и `direct` их конечные ответы. Эффект `edit-direct` сравнивает назначенные режимы. `adjusted` сначала вычитает уровень E1 в каждой половине. Для корпусных метрик это разность двух изменений корпусного балла.
- В `specificity` буквы `x` и `y` обозначают NLLB и прямой перевод на строках с допустимой подменой. Префикс `s` означает смещённый эталон. `interaction` есть дополнительное падение BLEURT прямого перевода при подмене. Для этой проверки берутся только блоки с двумя и более фразами одной леммы внутри семейства.

- В `selection_limit` сохранены отдельные суммы BLEURT. `b3` обозначает прежний выбор в новом расчёте. `centre` выбирает ответ по сходству с другими ответами без эталона. `max` обозначает верхнюю границу при известном эталоне. Число указывает количество позиций. В `possible` лежит число строк с максимумом строго выше 0,50 по каждой группе. В дополнительном описательном разрезе `exceeds` подсчитаны фразы, где прямой перевод превысил все варианты списка. Открытая проверка восстанавливает средние и интервалы по итоговым суммам. Повторный поиск максимума в каждом списке требует закрытых текстов и пофразовых баллов.

### H4.2. Может ли один лишь выбор ответа NLLB дать 0,50

Дополнительный план от 28 декабря 2026 года, после основных результатов H4. Исходные оценки выбранных режимов и число вариантов уже известны. План зафиксирован до полной оценки списков. Цель состоит в проверке ограничения уже сгенерированных наборов на тех же 740 фразах. Для этой диагностики используем только BLEURT-20, поскольку вопрос касается достижимости порога именно по нему.

- Для каждого входа H2.1 и H3 берём пять кандидатов с подсказками и запретом троек B3, затем добавляем пять обычных A3. На H3 дополнительно доступны две пятёрки с запретом пар B2 и A2. Последовательность списков при объединении фиксирована в порядке B3, A3, B2, A2. Кандидат в каждом случае остаётся целой строкой без правок. При равенстве берём первое вхождение.
- В каждом списке проверяем воспроизводимый выбор без эталона. Из уникальных строк берём наиболее похожую в среднем на остальные по симметричной посентенциальной chrF2. Усредняем прямое и обратное направления. Дубли не дают дополнительных голосов. Если вариант единственный, выбираем его. Этот порядок фиксируем до подсчёта новых BLEURT.
- Для верхней границы считаем BLEURT всех различных ответов на каждую фразу, затем берём максимум только внутри её списка и усредняем максимумы по всем фразам. В этом расчёте известен эталон. Это заведомо недоступная при переводе подсказка. Вариант не входит в таблицу работающих систем. Сравнение верхней границы с 0,50 отвечает на вопрос о данных конкретных списках. Оно ничего не доказывает о других способах генерации, обучении или объединении частей нескольких фраз.
- На каждой выборке сравниваем границу с фактическим выбором B3 и прямым переводом, проверяем среднее, долю фраз с хотя бы одним ответом выше 0,50 и парные интервалы по плану 0091. Интервалы показывают чувствительность к составу произведений. Вывод о достижимости порога на фиксированных строках опирается на само среднее. Не меняем ни одного ранее зафиксированного ответа или результата.
- Для 10 800 позиций оцениваем каждое уникальное сочетание исходника и кандидата один раз в этом опыте. Повторные позиции получают то же значение. Три последовательных запуска на CPU делят материал по фразам, сначала вся H2.1, затем первая и вторая половины H3. В каждом проверяем 32 контрольных балла и все ранее выбранные B3 данного запуска с допуском 0,001, сохраняем максимум расхождений. Для сравнения с B3 используем его баллы из текущего прохода.

## Происхождение данных и повтор генерации

1. Используем [Mitrasaṃgraha из конфигурации](../configs/baseline.toml), ревизия `12d9143a9f483116e68791fa7f683f52ba60199c`. H2.1 и H1.1 взяты из [второго раунда](cloud2-colab.md), H3 из [третьего](cloud3-methods.md). Это внутренние выборки из обучающей части, отфильтрованные относительно известных показов адаптерам. Для V400 порядок задаёт хеш индексов validation по [плану 0091](decisions/0091-translation-threshold.md). Официальный тест не используется. Веса адаптера E1 шага 384 во всех сравнениях одни и те же.
2. Для H2.1 и H3 берём сохранённые ответы с подсказками, выбором по контексту и общим запретом повторных троек токенов. На V400 и H1.1 исходный режим жадный, с тем же запретом. У V400 другие произведения, схема отбора и базовая система. Сравнение H2.1 с H3 проверяет повторяемость порога на других фразах, но у наборов 15 общих семейств.
3. [Текст задания и способ фиксации](decisions/0091-translation-threshold.md) сохраняют условия интерактивного перевода. Для H4 показаны только номер и IAST. Для H4.1 черновик доступен ровно на половине фраз по [плану 0096](decisions/0096-draft-experiment.md). Один итоговый ответ на вход. Группы по 20 строк, с общей историей сеанса. Упорядоченные ответы зафиксированы до подключения соответствующих эталонов. Нельзя гарантировать воспроизведение генерации закрытой модели или исключить знакомство с корпусом в прошлом. Отдельно повторена оценка уже зафиксированных ответов.
4. Формат для оценщиков состоит из источника в деванагари, итогового ответа и эталона на английском. Для BLEURT передаются только эталон и ответ, именно в таком порядке. Для COMET объединяем представления трёх текстов стандартной головой модели. Для MetricX вход имеет вид `source: {src} candidate: {mt} reference: {ref}`, выход ограничивается интервалом от 0 до 25. Исключение для одной строки BLEURT в V400 приведено в [записи 0092](decisions/0092-bleurt-length.md). В H4.1 все исходные строки и оба ответа поместились в лимиты.
5. Нейросетевые метрики посчитаны на CPU в FP32. Для экономии диска веса подавались последовательно по слоям. До принятия каждого расчёта сверялись 32 ранее оценённых примера. На двух основных наборах и на H1.1 отдельно повторяли оценку сохранённых NLLB. Столбец расхождений с архивом относится к этим повторным оценкам. При расчёте границы H4.2 максимальное отличие от 740 повторно оценённых B3 составило 0,000001520. Архивные оценки не заменяли новые значения. Числа проверки и версии сохранены в полях `verification` и `draft.verification` отчёта. Параметры допусков для нейросетей учитывают отличия вычислений на устройствах. Они отличаются от допуска для пересчёта статистики без нейросетей.

| Оценщик | Версия весов | Допуск на контрольной строке | Максимум на 32 примерах за все прогоны | Максимум относительно архива NLLB |
|:--|:--|--:|--:|--:|
| BLEURT-20 | [lucadiliello/BLEURT-20](https://huggingface.co/lucadiliello/BLEURT-20/tree/e22b9eb071dcb939da9fff08b20a7e746c72a830) | 0,001 | 0,000012398 | 0,000012696 |
| COMET-DA | [Unbabel/wmt22-comet-da](https://huggingface.co/Unbabel/wmt22-comet-da/tree/2760a223ac957f30acfb18c8aa649b01cf1d75f2) | 0,001 | 0,000000894 | 0,000007987 |
| MetricX-24 | [google/metricx-24-hybrid-large-v2p6](https://huggingface.co/google/metricx-24-hybrid-large-v2p6/tree/51e875ba5c525c81627cfd135ee10f43c87dce00) | 0,010 | 0,000009537 | 0,000015259 |

Для второго прохода BLEURT 740 прямых переводов оценили в обратном порядке с другим пределом размера пакета. Максимальное расхождение составило 0,0000120401. Контроль подменой [0094](decisions/0094-matched-reference-control.md) использует неизменённые ответы. Проверка [0095](decisions/0095-claim-review.md) выполнена тем же ассистентом по ранее выбранным утверждениям. Она не имеет независимой экспертной разметки.

### Контрольные суммы

| Фиксируемый объект | SHA-256 |
|:--|:--|
| Локальный план 0091 | `8fc6b68199f25e4133a5fa651cc9b7ae290ecf9ff6488eb3fcc3ca589dfff251` |
| Переводы H4 | `cb63f1c4bed4eebd6184fb920d67d9f808af951723bcfa7cfca10c5320726cf6` |
| Выбор по согласию и хешу | `8c54c57c1d98f7212eb092f78597fe1f749d2808a2b30067e01c49b65398cd51` |
| Решения регрессии | `e0c0abec0d009e5d308e6583752006f6ae067bf68497de365ac526e9bac425a0` |
| Переводы H4.1 | `e566e90728f3b8ddec7e6c0b05d5df6fe8a98c7b4725fda51bc81d69bceabac1` |
| Код отбора половины | `17534dec969c0c9e8abd88a3a80a47b5af60f1868936b74b0960cebec950c2c5` |
| План проверки списков H4.2 | `12efe5bac89d1828d867e50a6a6c78cbdc412509d409aeb41f201f21bbffece5` |
| Кандидаты NLLB и выбор по согласию | `54a6c604e980326055d9ea16fefcda0c7260a8d4d39c575442bed9dae9a0d46b` |
| Код открытого пересчёта | `0d51583cb570bac408de284e96cfba138009d101a9dffa2e4a8841995123fb4f` |
| Открытые счётчики | `0b4fc80f2cfac5cabb6d1ee15d5ac9e071ef79722ce6de86de96104896a60a7b` |

Первые контрольные суммы связывают файлы локального прогона и позволяют владельцу заметить последующие изменения. Они не доказывают дату фиксации, отсутствие прежнего знакомства с текстом или независимую регистрацию протокола. В открытом виде можно проверить контрольную сумму файла групповых сумм и программ из блоков, сохранив код с одним переводом строки в конце и без строк ограждения Markdown.

<details>
<summary>Правило для отбора половины фраз по черновику NLLB</summary>

Порядок полей в `train` и `test` одинаковый. Это идентификатор, семейство, санскрит и черновик. У `benefit` две колонки для обучающих примеров, рост COMET и снижение потери MetricX. H2.1 служит для обучения, с исключением общего семейства при прогнозе для H3. В V400 модель применяется глобально. Передавать BLEURT и эталоны на вход функции не требуется. Порядок исходных и переведённых строк проверен на совпадение до расчёта. Замена прямыми ответами моделируется после принятия решения.

```python
"""Fit on calibration examples only. Never pass a reference or second answer to predict."""

from collections import Counter
import hashlib
import re
import unicodedata

import numpy as np


def features(source, draft):
    """Describe the Sanskrit input and the first translator's draft."""

    def basic(text):
        words = re.findall(r"[^\W\d_]+", text.casefold())
        letters = [c for c in text if c.isalpha()]
        n = max(1, len(words))
        size = max(1, len(letters))
        pairs = list(zip(words, words[1:]))
        return [
            np.log(size),
            np.log(n),
            size / n,
            1 - len(set(words)) / n,
            1 - len(set(pairs)) / max(1, len(pairs)) if pairs else 0,
            max(Counter(words).values(), default=0) / n,
            sum(ord(c) > 127 for c in letters) / size,
            sum(text.count(k) for k in ".,|/!?") / n,
        ]

    s = unicodedata.normalize("NFC", source.strip())
    t = unicodedata.normalize("NFC", draft.strip())
    a, b = basic(s), basic(t)
    return (
        a
        + b
        + [
            b[0] - a[0],
            abs(b[0] - a[0]),
            abs(b[1] - a[1]),
            sum(c.isupper() for c in t) / max(1, len(t)),
            int(bool(t) and t[-1] in ".?!’”'\""),
            int("?" in s),
            int("?" in t),
            int(bool(re.search(r"\b(?:na|nā|nahi|mā|naiva)\b", s.casefold()))),
            int(
                bool(
                    re.search(
                        r"\b(?:not|no|never|none|without|neither|nor)\b", t.casefold()
                    )
                )
            ),
        ]
    )


def scale(x):
    """Return column scales with a fixed unit for constant features."""
    sigma = x.std(axis=0)
    return np.where(sigma > 1e-10, sigma, 1)


def predict(x, y, unseen):
    """Ridge prediction of standardized utility, with an unpenalized intercept."""
    mu, sigma = x.mean(axis=0), scale(x)
    a = ((x - mu) / sigma).clip(-4, 4)
    b = ((unseen - mu) / sigma).clip(-4, 4)
    u = ((y - y.mean(axis=0)) / scale(y)).mean(axis=1)
    center = a.mean(axis=0)
    a = a - center
    w = np.linalg.solve(a.T @ a + 40 * np.eye(a.shape[1]), a.T @ (u - u.mean()))
    return (b - center) @ w + u.mean()


def decide(train, benefit, test, grouped=True):
    """Pick half the cases per family or globally from source and draft alone.

    Each row contains (identifier, family, source, draft) in this order.
    Training utility columns are COMET gain and MetricX loss reduction.
    """
    assert len(benefit) == len(train) and np.shape(benefit) == (len(train), 2)
    assert not {r[0] for r in train} & {r[0] for r in test}
    assert np.isfinite(benefit).all()
    x = np.asarray([features(s, d) for _, _, s, d in train])
    z = np.asarray([features(s, d) for _, _, s, d in test])
    families = np.array([r[1] for r in train])
    target = np.array([r[1] for r in test])
    hashes = [hashlib.sha256(("0091:42:" + r[0]).encode()).hexdigest() for r in test]
    values = np.full(len(test), np.nan)
    selected, random = (np.zeros(len(test), bool) for _ in range(2))
    if not grouped:
        assert set(families).isdisjoint(target)
    for f in sorted(set(target)) if grouped else [None]:
        match = target == f if grouped else np.ones(len(test), bool)
        valid = families != f if grouped else np.ones(len(train), bool)
        ix = np.flatnonzero(match)
        assert len(ix) % 2 == 0 and not set(families[valid]) & set(target[match])
        values[ix] = predict(x[valid], np.asarray(benefit)[valid], z[ix])
        k = len(ix) // 2
        selected[sorted(ix, key=lambda i: (-values[i], hashes[i]))[:k]] = True
        random[sorted(ix, key=lambda i: hashes[i])[:k]] = True
    assert (
        np.isfinite(values).all() and selected.sum() == random.sum() == len(test) // 2
    )
    return selected, random, values
```

</details>
