"""Index the three original ZIP questions in actual MLflow start order."""

from datetime import datetime
import re

from ..config import read_json
from .card_tables import CARDS, ROOT
from .ten_results import results_table

REPO = "https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation"
TITLES = {
    "c4": "Основное сравнение пяти версий и трёх метрик",
    "c4b": "Дубли, замена версии и исключение глав",
    "c4e": "Нумерация стихов и совместное ограничение выборки",
    "c4f": "Порог второго эталона на 204 парах стихов",
    "c4g": "Перенос правила на реальные переводы E1 и E2",
    "c4h": "Один набор дополнительных эталонов для четырёх шагов",
    "c4i": "Веса редких слов, chrF++ и потеря отрицания",
    "c4j": "Цена ложной вставки отрицания",
    "c4k": "Одинаковый бюджет на вторую и третью версии",
    "c4l": "Проверка двух нулевых оценок на четырёх шагах",
    "c4m": "Выбор одной версии по другим главам",
    "c4n": "Повторная оценка с поправкой на сходство E1 и E2",
    "c4o": "Отрицание в санскрите и согласие двух эталонов",
    "c5": "Шаблоны, полные фразы и 714 самостоятельных переводов",
    "c5b": "Проверка направления по залогу",
    "c5c": "Выбор ответа для всех шести порядков слов",
    "c5d": "Оценка 714 ответов без названия системы и ключа",
    "c5e": "828 самостоятельных переводов коротких событий",
    "c5f": "Влияние окончаний в парах с готовыми ответами",
    "c5g": "Перенос обмена окончаниями на корпусные события",
    "c5h": "Подстановка двух имён и контроль основ",
    "c5i": "Канонический порядок и четыре назначения имён",
    "c5j": "Возврат участников из заданного словаря",
    "c5k": "Транслитерация участников без английской подсказки",
    "c5l": "402 перевода изолированных слов",
    "c5m": "Частотный словарь по обучающим парам",
    "c5n": "Свободный выбор фразы и подтверждение написаний",
    "c5o": "Падежи в шести порядках с именем и нарицательным",
    "c5p": "Два английских залога при выборе направления действия",
    "c5q": "Самостоятельный перевод при перестановке участников",
    "c5r": "Выбор английского слова из пяти вариантов по оценкам NLLB",
    "c6": "Точный повтор отбора из 559 соответствий",
    "c6c": "Потеря одного голоса, ничьи и разбор единогласия",
    "c6d": "Включение в очередь 400 пустых ответов",
    "c6e": "Сравнение с регрессией на отложенных произведениях",
    "c6f": "Стоимость чтения контекста",
    "c6g": "Повторное обучение при пересборке произведений",
    "c6h": "Приоритет пересечений без обучения",
    "c6i": "Влияние четырёх предложений и сегментации",
    "c6j": "Резерв для пустых ответов и бланк на 67 слов",
    "c6k": "Сравнение при одинаковых квотах в пяти блоках",
    "c6l": "Разделение размера резерва и порядка проверки",
    "c6m": "Перенос очереди на другую основную модель",
    "c6n": "Совместное решение моделей как предложение исправления",
    "c6o": "Когда стоит запрашивать ещё три голоса",
}
CODES = tuple(TITLES)


def catalog():
    manifest = read_json(ROOT / "cpu" / "manifest.json")
    entries = []
    for k, title in TITLES.items():
        r = manifest[k]
        run = r["run_id"]
        note = (ROOT / "runs" / (run + ".md")).read_text(encoding="utf-8")
        match = re.search(r"^- Начало .(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?\+00:00).$", note, re.M)
        if not match or run not in note or r["params"]["device"] != "cpu":
            raise ValueError(f"Unverified note for {k}")
        entries.append(
            dict(
                code=k,
                label=k[:2].upper() + k[2:],
                card="0" + str(int(k[1]) - 3),
                title=title,
                at=match[1],
                run_id=run,
                revision=r["implementation"]["git_commit"],
            )
        )
    return sorted(entries, key=lambda r: (r["at"], r["code"]))


def listing():
    lines = [
        "| Начало, UTC | Карточка | Проверка | Опыт | Run ID | Числа | Git |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in catalog():
        stamp = datetime.fromisoformat(row["at"]).strftime("%d.%m %H:%M")
        run, k, sha = row["run_id"], row["code"], row["revision"]
        lines.append(
            f"| {stamp} | {row['card']} | {row['title']} | [{row['label']}](../cpu/{k}.md) | "
            f"[`{run}`](../runs/{run}.md) | [JSON](../cpu/{k}.json) | [{sha[:7]}]({REPO}/commit/{sha}) |"
        )
    return "\n".join(lines)


def main():
    path = CARDS / "runs.md"
    body = path.read_text(encoding="utf-8")
    top, _ = body.split("| Начало, UTC |", 1)
    _, bottom = body.split("\n\nПроверка целостности", 1)
    path.write_text(top + listing() + "\n\nПроверка целостности" + bottom, encoding="utf-8")
    page = CARDS / "ten.md"
    start, body = page.read_text(encoding="utf-8").split("<!-- ten-start -->")
    _, finish = body.split("<!-- ten-end -->")
    page.write_text(
        start + "<!-- ten-start -->\n\n" + results_table() + "\n\n<!-- ten-end -->" + finish,
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
