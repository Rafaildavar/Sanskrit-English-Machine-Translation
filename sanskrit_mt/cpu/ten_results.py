"""Display exactly the ten primary endpoints in protocol 0035, in their original units."""

from ..config import PROJECT, read_json
from .paired import DRAWS

HISTORY = PROJECT / "history"
# Prompt, estimand, comparison population and bootstrap cluster.
ENDPOINTS = {
    "c4m": (
        "Выбор одного эталона по другим главам",
        "Ошибка выбора стиха",
        "8 160 решений",
        "110 + 204 пары",
    ),
    "c4n": ("Поправка на сходство E1 и E2", "Расхождение с контролем", "3 072 решения", "157 стихов"),
    "c4o": ("Согласие оригинала и двух переводов", "Средняя ошибка двух правок", "413 фраз", "193 стиха"),
    "c5o": ("Обмен падежными окончаниями", "Верный выбор E1", "1 296 входов", "36 пар"),
    "c5p": ("Сумма вероятностей двух залогов", "Верный выбор E1", "1 296 входов", "36 пар"),
    "c5q": ("Перестановка перед генерацией", "Строгое сохранение роли E1", "1 296 входов", "36 пар"),
    "c5r": ("Выбор названий из пяти кандидатов", "Оба слова точны у E1", "46 событий", "10 групп"),
    "c6m": ("Резерв при основной Gemma", "Найдено расхождений", "67 проверок", "26 файлов"),
    "c6n": ("Замена тремя голосами из пяти", "Подтверждено слов", "959 слов", "26 файлов"),
    "c6o": ("Ещё три голоса для четверти фраз", "Найдено расхождений", "67 проверок", "26 файлов"),
}


def verdict(r, confidence="ci95"):
    lo, hi = r[confidence]
    if lo > hi or r["draws"] != DRAWS:
        raise ValueError("Check uncertainty interval")
    if lo <= 0 <= hi:
        return "uncertain"
    return "gain" if (lo > 0) == r["higher"] else "loss"


def summary():
    manifest = read_json(HISTORY / "cpu" / "manifest.json")
    rows = []
    for code, (title, metric, sample, units) in ENDPOINTS.items():
        rec = manifest[code]
        primary = read_json(HISTORY / "cpu" / (code + ".json"))["primary"]
        if (
            primary["higher"] != (code[1] != "4")
            or (primary["unit"] == "count") != (code[1] == "6")
            or abs(primary["after"] - primary["before"] - primary["delta"]) > 1e-10
        ):
            raise ValueError("Unexpected primary endpoint")
        rows.append(
            dict(
                code=code[:2].upper() + code[2:],
                key=code,
                title=title,
                metric=metric,
                sample=sample,
                clusters=units,
                run_id=rec["run_id"],
                **primary,
                verdict95=verdict(primary),
                verdict995=verdict(primary, "ci995"),
            )
        )
    return rows


def csv_rows():
    for row in summary():
        fields = {k: v for k, v in row.items() if k not in ("ci95", "ci995", "key")}
        yield {
            **fields,
            "low95": row["ci95"][0],
            "high95": row["ci95"][1],
            "low995": row["ci995"][0],
            "high995": row["ci995"][1],
        }


def amount(row, field):
    v = row[field]
    if row["unit"] == "rate":
        return f"{100 * v:.2f}%".replace(".", ",")
    if row["key"] == "c6n":
        return str(int(v))
    return f"{v:.2f}".replace(".", ",")


def signed(v):
    return f"{v:+.2f}".replace(".", ",").replace("-", "−")


def range_text(row, field):
    return "[" + ", ".join(signed(x * row["scale"]) for x in row[field]) + "]"


def results_table():
    """Two uncertainty levels for the planned comparisons, aligned with the downloadable CSV."""
    labels = {"gain": "Улучшение", "loss": "Ухудшение", "uncertain": "Неясно"}
    rows = [
        "| Гипотеза и показатель | Контроль → опыт | Разница | Интервал 95% | Интервал 99,5% | Запуск |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in summary():
        run = row["run_id"]
        change = signed(row["delta"] * row["scale"])
        if row["unit"] == "rate":
            change += " п. п."
        result = labels[row["verdict95"]]
        if row["verdict995"] != row["verdict95"]:
            result += " → " + labels[row["verdict995"]].lower()
        rows.append(
            f"| [{row['code']}](../cpu/{row['key']}.md) · {row['title']}<br>{row['metric']} · {row['sample']} "
            f"| {amount(row, 'before')} → **{amount(row, 'after')}** | {change}<br>{result} "
            f"| {range_text(row, 'ci95')} | {range_text(row, 'ci995')} | [{run[:8]}](../runs/{run}.md) |"
        )
    return "\n".join(rows)
