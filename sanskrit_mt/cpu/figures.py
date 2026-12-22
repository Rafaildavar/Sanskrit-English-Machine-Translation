"""Regenerate CPU figures exclusively from the aggregate JSON files in Git."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np

from ..config import PROJECT, read_json

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

INK, SECONDARY, GRID = "#172438", "#445575", "#DDE4EE"
BLUE, RUST, TEAL, GRAY = "#194D9D", "#AB4A14", "#08735F", "#667994"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": SECONDARY,
        "ytick.color": SECONDARY,
        "axes.edgecolor": "#A5B4C9",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "axes.labelpad": 8,
    }
)
HISTORY = PROJECT / "history"


def data(code):
    return read_json(HISTORY / "cpu" / f"{code}.json")


def fmt(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def page(title, subtitle, height=5.1):
    fig = plt.figure(figsize=(11.4, height), facecolor="white")
    fig.text(0.055, 1 - 0.42 / height, title, fontsize=18, weight="bold", va="center")
    fig.text(0.055, 1 - 0.75 / height, subtitle, color=SECONDARY, va="center")
    return fig


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for position in ("xaxis", "yaxis"):
        getattr(ax, position).set_major_formatter(
            FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ",").replace("-", "−"))
        )


def routing():
    orig = data("c3")["384"]
    base = orig["e1"]["work"]
    two = orig["both"]["work"]
    eight = data("c3b")["systems"]["repeat_8"]["work"]
    books = sorted(base, key=lambda k: eight[k] - base[k])
    fig = page(
        "C3 · Выигрыш по произведениям",
        "Разница с E1 шага 384 по corpus chrF2   ·   5 587 строк validation   ·   Выбор по повторам и свёртка",
        6.4,
    )
    ax = fig.add_axes([0.174, 0.115, 0.777, 0.668])
    grid(ax, "x")
    y = np.arange(len(books))
    a, b = ([v[k] - base[k] for k in books] for v in (two, eight))
    ax.hlines(y, a, b, lw=2.3, color="#B6C5DA")
    ax.axvline(0, color=SECONDARY, lw=1)
    ax.scatter(a, y, label="2 варианта", s=40, color=RUST, zorder=3)
    ax.scatter(b, y, label="8 вариантов", s=47, marker="D", color=BLUE, zorder=3)
    for yi, v in zip(y, b, strict=True):
        ax.text(v + 0.14, yi, "+" + fmt(v), va="center", color=BLUE, fontsize=9)
    for yi, value in enumerate(a):
        if value < 0:
            ax.text(value - 0.12, yi, fmt(value), va="center", ha="right", color=RUST, fontsize=9)
    ax.set(yticks=y, yticklabels=books, xlim=(-1.3, 8.65), ylim=(-0.6, len(y) - 0.4))
    ax.set_xlabel("Изменение corpus chrF2 в пунктах")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2, borderaxespad=0)
    return fig


def budget():
    d = data("c3c")
    exact = [d["policies"][f"n{i}_p0"] for i in range(1, 9)]
    soft = [d["policies"][f"n8_p{i}"] for i in (0, 5, 10, 20)]
    fig = page(
        "C3c · Сколько переводов нужно на одну строку",
        "Моделирование по готовым ответам E1 и E2   ·   5 587 строк validation   ·   Время загрузки и генерации не измерялось",
    )
    ax = fig.add_axes([0.092, 0.153, 0.861, 0.606])
    grid(ax)
    ax.plot(
        range(1, 9),
        list(d["static"].values()),
        ls="--",
        marker="o",
        ms=4,
        color=GRAY,
        lw=1.6,
        label="Фиксированное число вариантов",
    )
    for rows, color, marker, label in (
        (exact, BLUE, "o", "Остановка без повторов"),
        (soft, RUST, "D", "Допустимая доля повторов до 20%"),
    ):
        ax.plot(
            [v["calls_per_row"] for v in rows],
            [v["chrf"] for v in rows],
            marker=marker,
            lw=2.1,
            ms=5,
            color=color,
            label=label,
        )
    ax.set(xlim=(0.76, 8.24), ylim=(17.78, 20.65), xticks=range(1, 9), yticks=[18, 18.5, 19, 19.5, 20, 20.5])
    ax.set_xlabel("Среднее число запросов на строку")
    ax.set_ylabel("Corpus chrF2")
    for entry, offset, color in (
        (soft[-1], (-75, 20), RUST),
        (exact[-1], (20, -43), BLUE),
    ):
        label = f"{fmt(entry['calls_per_row'])} запроса · {fmt(entry['chrf'])}"
        ax.annotate(
            label,
            (entry["calls_per_row"], entry["chrf"]),
            xytext=offset,
            textcoords="offset points",
            color=color,
            fontsize=9,
            weight="bold",
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9},
        )
    ax.legend(
        loc="lower right", borderaxespad=0.9, frameon=True, facecolor="white", edgecolor="none", framealpha=1
    )
    return fig


def references():
    d, b = data("c4"), data("c4b")
    rows = [d[x]["all"] for x in ("chrf", "chrfpp", "bleu")] + [b["outside_chapter_8"], b["alternative"]]
    labels = ["chrF2", "chrF++", "BLEU", "chrF2\nБез главы 8", "chrF2\nЗамена версии"]
    fig = page(
        "C4 · Как часто метрика выбирает другой стих",
        "«Бхагавадгита»   ·   104 пары в основном опыте, 90 без главы 8 и 103 при замене переводчика",
    )
    ax = fig.add_axes([0.083, 0.141, 0.87, 0.566])
    grid(ax)
    ax.axvline(2.5, lw=1.1, color=SECONDARY, ls=":")
    for key, dx, color, lab in (
        ("same", -0.25, RUST, "Версия другого стиха"),
        ("one", 0, BLUE, "Один внешний эталон"),
        ("two", 0.25, TEAL, "Два внешних эталона"),
    ):
        values = [r[key]["rate"] * 100 for r in rows]
        bars = ax.bar(np.arange(5) + dx, values, width=0.223, color=color, label=lab)
        ax.bar_label(bars, labels=[fmt(x) for x in values], padding=4, color=color, fontsize=9)
    ax.set(xticks=range(5), xticklabels=labels, ylim=(0, 16.9), yticks=range(0, 17, 4))
    ax.set_ylabel("Ошибочные решения, %")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)
    return fig


def review():
    d = data("c6")
    fig = page(
        "C6 · Где проверка эксперта находит больше расхождений",
        "559 предложенных соответствий   ·   53 расхождения с большинством из трёх разметчиков   ·   26 файлов",
    )
    ax = fig.add_axes([0.092, 0.154, 0.862, 0.624])
    grid(ax)
    rows = sorted(d["curve"] + [d["main"]], key=lambda x: x["budget"])
    for key, label, color, ls in (
        ("votes", "Голоса пяти моделей", BLUE, "-"),
        ("conf", "Уверенность основной модели", RUST, "-"),
        ("random", "Случайный отбор", GRAY, "--"),
    ):
        ax.plot(
            [0] + [r["budget"] for r in rows],
            [0] + [100 * r["recall"][key] for r in rows],
            ls=ls,
            color=color,
            marker="o" if key != "random" else None,
            ms=4,
            lw=2 if key != "random" else 1.3,
            label=label,
        )
    ax.axvline(67, color=SECONDARY, ls=":", lw=1)
    ax.scatter([67], [100 * 24 / 53], s=75, color=BLUE, edgecolors="white", zorder=4)
    ax.annotate(
        "24 из 53 за 67 проверок",
        (67, 100 * 24 / 53),
        xytext=(9, 77),
        textcoords="offset points",
        fontsize=10,
        color=BLUE,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": BLUE, "lw": 1},
    )
    ax.set(
        xlim=(0, 565),
        ylim=(0, 104),
        xticks=[0, 67, 140, 224, 280, 350, 419, 490, 559],
        yticks=range(0, 101, 20),
    )
    ax.set_xlabel("Число проверенных соответствий")
    ax.set_ylabel("Доля найденных расхождений, %")
    ax.legend(
        loc="lower right", borderaxespad=0.7, frameon=True, facecolor="white", edgecolor="none", framealpha=1
    )
    return fig


def books():
    d = data("c7")
    fig = page(
        "C7 · Перенос на другие книги и другие переводы",
        "49 произведений в train   ·   Слева macro-F1 на отложенных строках, справа 104 пары стихов validation",
    )
    ax = fig.add_axes([0.075, 0.18, 0.39, 0.516])
    bx = fig.add_axes([0.568, 0.18, 0.39, 0.516])
    for chart in (ax, bx):
        grid(chart)
        chart.set_ylim(0, 1.04)
    ax.set_title("Классификация по тексту", fontsize=12)
    bx.set_title("Расстояние между темами", fontsize=12)
    for split, label, dx, color in (
        ("random", "Случайные строки", -0.18, GRAY),
        ("grouped", "Новые книги", 0.18, BLUE),
    ):
        values = [
            d[k][split]["en" if k == "translator" else "sa"]["macro_f1"]
            for k in ("period", "genre", "translator")
        ]
        bars = ax.bar(np.arange(3) + dx, values, width=0.32, color=color, label=label)
        ax.bar_label(bars, labels=[fmt(x) for x in values], padding=4, color=color, fontsize=9)
    ax.set(xticks=range(3), xticklabels=["Период", "Жанр", "Переводчик"], ylabel="Macro-F1")
    rows = [d["topic_sensitivity"][0], d["topics"], d["topic_sensitivity"][2]]
    for key, label, dx, color in (
        ("same_verse", "Тот же стих", -0.18, TEAL),
        ("same_version", "Другой стих", 0.18, RUST),
    ):
        values = [r[key] for r in rows]
        bars = bx.bar(np.arange(3) + dx, values, width=0.32, color=color, label=label)
        bx.bar_label(bars, labels=[fmt(x) for x in values], padding=4, color=color, fontsize=9)
    bx.set(xticks=range(3), xticklabels=["5 тем", "10 тем", "20 тем"], ylabel="Дженсен — Шеннон")
    for chart in (ax, bx):
        chart.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    return fig


def noise():
    d = data("c8")["noise"]["systems"]
    labels = {
        "note": "Сноска с номером",
        "cut": "Обрыв на середине",
        "noise": "Помехи · 12%",
        "same_work": "Другая строка",
        "close_length": "Близкая длина",
        "sparse_noise": "Помехи · 3%",
        "note_no_digits": "Сноска без цифр",
        "cut_20pct_period": "Обрыв на 80% с точкой",
    }
    fig = page(
        "C8 · Какие искажения удаётся обнаружить",
        "5 587 строк на условие   ·   У обоих методов одинаковый бюджет в 39 срабатываний на исходных примерах",
        5.9,
    )
    ax = fig.add_axes([0.238, 0.136, 0.536, 0.617])
    grid(ax, "x")
    y = np.arange(len(labels))[::-1]
    ax.set(
        yticks=y, yticklabels=list(labels.values()), xlim=(-1, 73), ylim=(-0.6, 7.6), xticks=range(0, 71, 10)
    )
    ax.set_xlabel("Доля обнаруженных искажений, %")
    ax.tick_params(axis="y", length=0, pad=10)
    ax.spines["left"].set_visible(False)
    for k, color, marker, col, lab in (
        ("e1", RUST, "D", 79, "Длины"),
        ("features", BLUE, "o", 94, "12 признаков"),
    ):
        values = [d[k][key]["recall_same_flag_budget"] * 100 for key in labels]
        ax.scatter(
            values, y + (0.10 if k == "e1" else -0.10), color=color, s=38, marker=marker, zorder=3, label=lab
        )
        ax.text(col, 8.05, lab, ha="center", color=color, fontsize=9, weight="bold")
        for value, vertical in zip(values, y, strict=True):
            ax.text(col, vertical, fmt(value), ha="center", va="center", color=color, fontsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.007), ncol=2)
    return fig


def voice():
    d = data("c4c")
    fig = page(
        "C4c · Когда правильный ответ начинается с объекта",
        "720 событий   ·   Эталон в активном залоге   ·   Выбор между двумя предложениями с перестановкой участников",
        5.55,
    )
    keys = ("chrf", "chrfpp", "bleu", "e5")
    for x, voice, table, label in (
        (0.117, "active", "role_test", "Активный залог"),
        (0.412, "passive", "role_test", "Пассивный залог"),
        (0.707, "passive", "role_test_plain", "Пассивный, без регистра и точки"),
    ):
        ax = fig.add_axes([x, 0.255, 0.252, 0.44])
        ax.set_title(label, fontsize=11)
        y = np.arange(len(keys))[::-1]
        bottom = np.zeros(len(keys))
        for field, lab, color in (
            ("correct", "Верный выбор", TEAL),
            ("ties", "Ничья", "#CCD6E7"),
            ("reversed", "Перепутанные роли", RUST),
        ):
            values = np.array([100 * d[table][k][voice][field] / d[table][k][voice]["n"] for k in keys])
            ax.barh(y, values, height=0.56, left=bottom, color=color, label=lab)
            for yi, w, start in zip(y, values, bottom, strict=True):
                if w >= 19:
                    ax.text(
                        start + w / 2,
                        yi,
                        fmt(w, 1) + "%",
                        ha="center",
                        va="center",
                        color=INK if field == "ties" else "white",
                        weight="bold",
                        fontsize=9,
                    )
            bottom += values
        ax.set(
            yticks=y,
            yticklabels=["chrF2", "chrF++", "BLEU", "E5"] if x < 0.2 else [""] * 4,
            xlim=(0, 100),
            ylim=(-0.6, 3.55),
            xticks=range(0, 101, 25),
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}%"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.096), bbox_transform=fig.transFigure, ncol=3)
    fig.text(
        0.055,
        0.048,
        "В третьем условии эталон и оба варианта приведены к нижнему регистру, конечные точки удалены.",
        color=SECONDARY,
        fontsize=9,
    )
    return fig


def script():
    d = data("c1")["script"]
    systems = d["systems"]
    fig = page(
        "C1 · Письменность и перевод",
        "Один E1 шага 384   ·   По 30 строк IAST из каждого из 12 файлов validation   ·   Greedy на CPU",
        5.3,
    )
    keys = ("deva", "iast", "ascii")
    for x, title, field, ylabel in (
        (0.085, "Средний размер входа", "avg_input_tokens", "Токенов на строку"),
        (0.565, "Качество перевода", "chrf", "Corpus chrF2"),
    ):
        ax = fig.add_axes([x, 0.21, 0.39, 0.50])
        grid(ax)
        ax.set_title(title, fontsize=12)
        vals = [systems[k][field] for k in keys]
        bars = ax.bar(range(3), vals, color=[BLUE, TEAL, RUST], width=0.58)
        ax.bar_label(bars, labels=[fmt(v) for v in vals], padding=4)
        ax.set(
            xticks=range(3),
            xticklabels=["Деванагари", "IAST", "Без диакритики"],
            ylabel=ylabel,
            ylim=(0, max(vals) * 1.18),
        )
    fig.text(
        0.055,
        0.05,
        "Во всех трёх условиях неизменны исходные ID, языковой тег санскрита и английский эталон.",
        color=SECONDARY,
        fontsize=9,
    )
    return fig


def matching():
    d = data("c2")["matches"]
    fig = page(
        "C2 · Поиск английского соответствия",
        "5 587 строк validation   ·   Деванагари   ·   Для центрирования по другим книгам исключено произведение запроса",
        5.6,
    )
    keys = ["length", "letters", "nllb_deva", "nllb_deva_other_works", "e5_deva", "e5_deva_other_works"]
    labels = ["Длина", "Сочетания букв", "NLLB", "NLLB с центрированием", "E5", "E5 с центрированием"]
    ax = fig.add_axes([0.245, 0.15, 0.678, 0.57])
    grid(ax, "x")
    y = np.arange(len(keys))[::-1]
    xmax = max(d[k][scope]["recall1"] * 100 for k in keys for scope in ("global", "local"))
    for scope, color, label, dy in (
        ("global", BLUE, "Все произведения", 0.17),
        ("local", TEAL, "Одна книга", -0.17),
    ):
        values = [d[k][scope]["recall1"] * 100 for k in keys]
        bars = ax.barh(y + dy, values, color=color, label=label, height=0.31)
        ax.bar_label(bars, labels=[fmt(v, 2) for v in values], padding=5, color=color, fontsize=9)
    ax.set(yticks=y, yticklabels=labels, xlim=(0, xmax * 1.14), ylim=(-0.62, 5.62))
    ax.set_xlabel("Верная строка на первом месте, %")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2)
    return fig


def roles():
    d = data("c5")
    fig = page(
        "C5 · Роли участников при двух порядках слов",
        "Выбор между двумя английскими вариантами   ·   720 шаблонных событий и 46 отрывков из корпуса на систему",
        5.5,
    )
    for x, title, labels, fields, is_natural in (
        (0.077, "Шаблоны", ("Субъект первым", "Объект первым", "Среднее"), ("sov", "osv", "average"), False),
        (
            0.56,
            "Фрагменты корпуса",
            ("Глагол", "Полный текст", "Среднее"),
            ("verb_only", "original", "average"),
            True,
        ),
    ):
        ax = fig.add_axes([x, 0.22, 0.4, 0.49])
        grid(ax)
        ax.set_title(title, fontsize=12)
        for key, color, dx in (("b0", GRAY, -0.25), ("e1", BLUE, 0), ("e2", TEAL, 0.25)):
            samples = [v for k, v in d[key]["forced"].items() if (k == "natural") == is_natural]
            heights = [
                100 * sum(r[f]["correct"] for r in samples) / sum(r["n"] for r in samples) for f in fields
            ]
            bars = ax.bar(np.arange(3) + dx, heights, width=0.232, label=key.upper(), color=color)
            ax.bar_label(bars, labels=[fmt(q, 1) for q in heights], padding=4, color=color, fontsize=8)
        ax.set(ylim=(0, 115), yticks=range(0, 101, 25), xticks=range(3), xticklabels=labels)
        if not is_natural:
            ax.set_ylabel("Верный выбор, %")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.05), bbox_transform=fig.transFigure, ncol=3)
    return fig


def orders():
    d = data("c3e")
    changes = d["p20_minus_p0"]["by_first"]
    names = sorted(changes, key=lambda k: changes[k]["median"])
    fig = page(
        "C3e · Когда помогает порог 20% вместо 0%",
        "Все 40 320 порядков   ·   5 040 перестановок при каждом первом кандидате   ·   5 587 строк validation",
        5.9,
    )
    ax = fig.add_axes([0.175, 0.2, 0.73, 0.551])
    grid(ax, "x")
    ax.axvline(0, color=SECONDARY, lw=1)
    y = np.arange(len(names))
    for k, i in zip(names, y, strict=True):
        r = changes[k]
        color = TEAL if r["median"] > 0 else RUST
        ax.hlines(i, r["p05"], r["p95"], color=color, lw=2.3)
        ax.scatter(r["median"], i, s=44, color=color, zorder=3)
        ax.annotate(
            ("+" if r["median"] > 0 else "") + fmt(r["median"], 3),
            (r["p95"], i),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=9,
        )
    ax.set(yticks=y, yticklabels=[k.replace("_", " / ").upper() for k in names], ylim=(-0.6, len(y) - 0.4))
    ax.set_xlabel("Разница corpus chrF2 при неизменном порядке кандидатов")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    fig.text(0.055, 0.8, "Первый ответ", color=SECONDARY, fontsize=9)
    fig.text(
        0.055,
        0.044,
        "Точка — медиана разницы. Отрезок охватывает центральные 90% порядков. Разброс описывает чувствительность к порядку.",
        color=SECONDARY,
        fontsize=9,
    )
    return fig


def boundaries():
    d = data("c1b")
    fig = page(
        "C1b · Как меняется chrF2 от одних пробелов",
        "143 стиха   ·   250 переносимых границ   ·   Фиксированное написание   ·   Парные 95%-е интервалы по стихам и главам",
        5.5,
    )
    ax = fig.add_axes([0.32, 0.155, 0.593, 0.532])
    grid(ax, "x")
    ax.axvline(0, color=SECONDARY, lw=1)
    y = np.arange(4)[::-1]
    keys = (
        "insert_minus_joined",
        "insert_minus_insert_random",
        "remove_minus_split",
        "remove_minus_remove_random",
    )
    for dy, unit, color, name, mark in (
        (0.13, "verse", BLUE, "По стихам", "o"),
        (-0.13, "chapter", RUST, "По главам", "D"),
    ):
        rows = [d["comparisons"][k][unit] for k in keys]
        v = np.array([r["delta"] for r in rows])
        low, high = np.array([r["ci95"] for r in rows]).T
        ax.hlines(y + dy, low, high, color=color, lw=2)
        ax.scatter(v, y + dy, s=37, marker=mark, color=color, label=name, zorder=3)
    ax.set(
        yticks=y,
        yticklabels=[
            "Вставка против исходника",
            "Против случайной вставки",
            "Удаление против исходника",
            "Против случайного удаления",
        ],
        ylim=(-0.6, 3.6),
    )
    ax.set_xlabel("Изменение corpus chrF2 в пунктах")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2)
    return fig


def unknown():
    results = data("c1c")
    d = results["systems"]
    labels = ("Greedy", "Запрет <unk>", "Запрет повторов")
    systems = ("greedy", "suppress", "block")
    fig = page(
        "C1c · Что меняется при запретах в декодере",
        "Одни и те же 360 входов IAST   ·   E1, шаг 384   ·   12 произведений   ·   До 256 новых токенов",
        5.2,
    )
    left = fig.add_axes([0.153, 0.245, 0.311, 0.44])
    right = fig.add_axes([0.56, 0.245, 0.35, 0.44])
    y = np.arange(3)[::-1]
    for ax in [left, right]:
        grid(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.set_yticks(y, labels if ax is left else [""] * len(y))
        ax.set_ylim(-0.5, 2.5)
    for offset, key, c, label in [(0.165, "empty", BLUE, "Пустые"), (-0.165, "capped", RUST, "Без EOS")]:
        n = [d[k][key] for k in systems]
        left.barh(y + offset, n, height=0.235, color=c, label=label)
        for i, v in zip(y, n, strict=True):
            left.text(v + 7, i + offset, str(v), ha="left", va="center", color=c, fontsize=9)
    left.set_xlim(0, 390)
    left.set_xlabel("Число выходов из 360")
    left.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.005), borderaxespad=0)
    for offset, key, c, label in [
        (0.165, "chrf", BLUE, "Без обработки"),
        (-0.165, "chrf_collapse", TEAL, "После свёртки"),
    ]:
        values = [d[k][key] for k in systems]
        right.barh(y + offset, values, height=0.235, color=c, label=label)
        for i, v in zip(y, values, strict=True):
            right.text(v + 0.25, i + offset, fmt(v, 2), ha="left", va="center", color=c, fontsize=9)
    right.set_xlim(0, max(d[k]["chrf_collapse"] for k in systems) + 2.5)
    right.set_xlabel("Corpus chrF2")
    right.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.005), borderaxespad=0)
    fig.text(
        0.055,
        0.055,
        "Пустой ответ может одновременно не иметь EOS. Запрет повторов относится к тройкам токенов.",
        color=SECONDARY,
        fontsize=9,
    )
    return fig


def directions():
    d = data("c5d")
    fig = page(
        "C5d · Кого удалось узнать в самостоятельном переводе",
        "Шаблоны   ·   96 событий на строку   ·   Оценка ИИ с закрытым ключом   ·   Одинаковые фразы оценены один раз",
        6.1,
    )
    ax = fig.add_axes([0.257, 0.187, 0.677, 0.55])
    offsets = [6.5, 5.5, 4.0, 3.0, 1.5, 0.5]
    labels = []
    for i, system in enumerate(("b0", "e1", "e2")):
        for j, order in enumerate(("sov", "osv")):
            item = d["systems"][system][order]
            left = 0
            y = offsets[i * 2 + j]
            labels.append(system.upper() + ("   ·   Субъект первым" if j == 0 else "   ·   Объект первым"))
            for k, legend, color, fg in (
                ("preserved", "Роли сохранены", TEAL, "white"),
                ("reversed", "Перепутаны", RUST, "white"),
                ("missing", "Участник не распознан", "#B9C9DE", INK),
                ("unclear", "Неясно", "#E9EDF4", INK),
            ):
                value = item["counts"][k]
                ax.barh(
                    y, value, left=left, height=0.76, color=color, label=legend if i == 0 and j == 0 else None
                )
                if value:
                    ax.text(
                        left + value / 2,
                        y,
                        str(value),
                        ha="center",
                        va="center",
                        color=fg,
                        weight="bold",
                        fontsize=10,
                    )
                left += value
    ax.set(yticks=offsets, yticklabels=labels, xticks=[], xlim=(0, 96), ylim=(-0.1, 7.1))
    ax.tick_params(axis="y", length=0, pad=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.35, 1.04),
        ncol=4,
        handlelength=1.6,
        columnspacing=2,
        borderaxespad=0,
    )
    full = d["corpus"]["counts"]
    fig.text(
        0.055,
        0.108,
        "На 138 переводах полных фрагментов направление действия установить не удалось.",
        weight="bold",
    )
    fig.text(
        0.055,
        0.059,
        f"Хотя бы один участник не распознан в {full['missing']} ответах, в остальных {full['unclear']} связь неясна. Нужна оценка специалиста.",
        color=SECONDARY,
    )
    return fig


def cases():
    x, y = data("c5f"), data("c5g")
    fig = page(
        "Смена окончаний помогает на шаблонах",
        "E1, шаг 384  ·  Выбор из двух готовых переводов  ·  В каждом столбце доля верных решений",
        5.5,
    )
    keys = ("base", "stripped", "exchange")
    colors = (GRAY, BLUE, TEAL)
    for i, (title, rows, labels) in enumerate(
        (
            ("Шаблоны", [x["e1"]["all"][k] for k in ("sov", "osv")], ("Сначала субъект", "Сначала объект")),
            (
                "События из корпуса",
                [y["e1"]["slices"][k] for k in ("all", "object_first")],
                ("Все", "Объект до субъекта"),
            ),
        )
    ):
        ax = fig.add_axes((0.075 + 0.485 * i, 0.235, 0.395, 0.485))
        grid(ax)
        ax.set_title(title, fontsize=12)
        for j, (k, c) in enumerate(zip(keys, colors, strict=True)):
            pos = np.arange(2) + 0.238 * (j - 1)
            values = [100 * r["correct"][k] / r["n"] for r in rows]
            ax.bar(pos, values, color=c, width=0.214)
            for u, v, r in zip(pos, values, rows, strict=True):
                ax.text(u, v + 2.2, str(r["correct"][k]), ha="center", size=10, weight="bold", color=c)
        ax.set_ylim(0, 116)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.set_xticks([0, 1], [f"{k}\nиз {r['n']}" for k, r in zip(labels, rows, strict=True)])
    for u, c, t in zip(
        (0.055, 0.255, 0.595),
        colors,
        ("Исходный выбор", "Вычесть оценку без окончаний", "Сравнить с обменом окончаний"),
        strict=True,
    ):
        fig.text(u, 0.79, "■  " + t, color=c, size=10, weight="bold")
    fig.text(
        0.055,
        0.058,
        "Числа над столбцами — верные решения. Обмен применим к 16 из 46 событий, в остальных сохранён исходный выбор.",
        color=SECONDARY,
        size=9.4,
    )
    return fig


def refcost():
    source = data("c4f")["evaluation"]
    transfer = data("c4g")
    fig = page(
        "Кому нужен второй эталон",
        "Слева проверяем номер стиха. Справа сравниваем выбор E1 или E2 с решением по трём остальным версиям.",
        5.5,
    )
    ax = fig.add_axes((0.075, 0.238, 0.37, 0.46))
    grid(ax)
    ax.set_title("204 пары стихов  ·  доля ошибок, %", fontsize=11.5)
    f = source["fixed"]
    rows = list(source["selective"].values())
    pos = [0] + [r["extra"] * 100 for r in rows] + [100]
    for k, c, caption in (("random_rate", GRAY, "Случайно"), ("rate", TEAL, "По разнице баллов")):
        values = [f["one"]["rate"] * 100] + [r[k] * 100 for r in rows] + [f["two"]["rate"] * 100]
        ax.plot(pos, values, color=c, label=caption, marker="o", lw=2, ms=5)
        ax.text(pos[2] + 3.5, values[2] + 0.08, fmt(values[2]) + "%", color=c, weight="bold")
    ax.set(xlim=(-2, 102), ylim=(2.65, 4.92), xlabel="Вторая версия запрошена, % решений")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=1)
    ax = fig.add_axes((0.57, 0.238, 0.365, 0.46))
    grid(ax, "x")
    ax.set_title("E1 и E2  ·  разница со случайным отбором", fontsize=11.5)
    ax.axvline(0, color=INK, lw=1)
    for i, (k, r) in enumerate(transfer.items()):
        s = r["clean"]["policies"]["rank25"]["reranked"]["i"]["vs_random"]
        lo, hi = np.array(s["ci95"]) * 100
        x = 100 * s["delta"]
        c = TEAL if k == "384" else BLUE
        ax.plot([lo, hi], [i, i], color=c, lw=2.4, solid_capstyle="round")
        ax.scatter(x, i, color=c, s=45, zorder=3)
        ax.text(x, i - 0.18, fmt(x), ha="center", va="bottom", fontsize=9.6, color=c, weight="bold")
    ax.set_yticks(range(4), ["Шаг " + k for k in transfer])
    ax.set(ylim=(3.45, -0.75), xlim=(-2.65, 0.6), xlabel="Изменение доли расхождений, п. п.")
    fig.text(
        0.055,
        0.058,
        "Справа второй эталон получают 25% сравнений. Отрезки показывают 95%-е интервалы при пересборке стихов и новом отборе.",
        color=SECONDARY,
        size=9.2,
    )
    return fig


def triage():
    r = data("c6e")["all"]
    fig = page(
        "Что находит очередь из 67 слов",
        "959 слов из 26 произведений  ·  125 строгих расхождений  ·  В каждом блоке методы получают одинаковое число мест",
        5.65,
    )
    left = fig.add_axes((0.20, 0.255, 0.33, 0.47))
    grid(left, "x")
    names = ("conf", "c6", "support_alt", "vote_fit", "structure", "full")
    vals = [r["budgets"]["67"][k]["error"] for k in names]
    left.barh(range(6), vals, color=[GRAY, GRAY, BLUE, BLUE, TEAL, TEAL], height=0.62)
    for i, x in enumerate(vals):
        left.text(x + 0.6, i, fmt(x, 0 if x.is_integer() else 2), va="center", size=9.7, weight="bold")
    left.set_yticks(
        range(6),
        (
            "Уверенность",
            "Только непустые",
            "Голоса и альтернатива",
            "Модель по голосам",
            "+ структура разметки",
            "+ уверенность",
        ),
    )
    left.set(xlim=(0, 43), ylim=(5.6, -0.6), xlabel="Найдено расхождений из 125")
    left.set_title("Основное разбиение", fontsize=11.6)
    right = fig.add_axes((0.625, 0.255, 0.31, 0.47))
    grid(right)
    a = np.array([v["support_alt"] for v in r["replicates"]])
    b = np.array([v["full"] for v in r["replicates"]])
    for x, y in zip(a, b, strict=True):
        right.plot([0, 1], [x, y], color=GRAY, alpha=0.45, lw=1.3)
    for i, v, c in ((0, a, BLUE), (1, b, TEAL)):
        right.scatter(np.repeat(i, len(v)), v, s=24, color=c, zorder=3)
        right.text(
            i + (0.045 if i else -0.045),
            v.mean(),
            fmt(v.mean()),
            ha="left" if i else "right",
            va="center",
            color=c,
            weight="bold",
        )
    right.set(
        xticks=[0, 1],
        xticklabels=["Правило", "Модель"],
        xlim=(-0.43, 1.43),
        ylim=(23, 41),
        xlabel="Средние отмечены цветом",
    )
    right.set_title("20 повторных разбиений", fontsize=11.6)
    fig.text(
        0.055,
        0.058,
        "Каждая линия соединяет два результата на одном разбиении. Все повторы используют те же произведения.",
        color=SECONDARY,
        size=9.4,
    )
    return fig


def restored():
    canonical = data("c5i")["systems"]
    restored = data("c5j")["systems"]
    fig = page(
        "Имена помогают, если известны их соответствия",
        "Строгая оценка направления действия по ответам ИИ  ·  Слева четыре назначения имён, справа один ответ на событие",
        5.65,
    )
    left = fig.add_axes((0.055, 0.255, 0.425, 0.465))
    right = fig.add_axes((0.595, 0.255, 0.34, 0.465))
    left.axis("off")
    left.set_title("После перестановки, 11 событий с ранним объектом", fontsize=11.2)
    for j, k in enumerate(("b0", "e1", "e2")):
        x = canonical[k]["object_first"]
        by_event = {
            e["row"]: e["canonical"].count("preserved") for e in canonical[k]["events"] if e["first"] == "O"
        }
        y = 0.76 - 0.28 * j
        left.text(0.00, y, k.upper(), fontsize=11, weight="bold", va="center")
        counts = [by_event[i] for i in sorted(by_event)]
        for i, v in enumerate(counts):
            for m in range(4):
                left.add_patch(
                    mpl.patches.Rectangle(
                        (0.1 + 0.071 * i + 0.031 * (m % 2), y + 0.005 - 0.057 * (m // 2)),
                        0.026,
                        0.049,
                        color=TEAL if v > m else GRID,
                        lw=0,
                    )
                )
        left.text(
            0.905,
            y,
            str(x["canonical"]["strict"]["preserved"]) + "/44",
            weight="bold",
            va="center",
            ha="left",
        )
    left.text(
        0.00, -0.025, "Один блок — событие, цвет — число успехов из четырёх.", size=9.4, color=SECONDARY
    )
    right.set_title("46 событий после возврата имён", fontsize=11.4)
    grid(right)
    for j, k in enumerate(("other_events", "cross_pair")):
        xs = np.arange(3) + 0.165 * (2 * j - 1)
        vals = [restored[s][k]["all"]["strict"]["preserved"] for s in ("b0", "e1", "e2")]
        color = (GRAY, TEAL)[j]
        right.bar(xs, vals, 0.29, color=color, label=("Словарь остальных строк", "Готовый словарь")[j])
        for a, b in zip(xs, vals, strict=True):
            right.text(a, b + 0.35, str(b), color=color, ha="center", weight="bold")
    right.set_xticks(range(3), ["B0", "E1", "E2"])
    right.set_ylim(0, 16.5)
    right.set_yticks([0, 3, 6, 9, 12, 15])
    right.legend(loc="upper left", fontsize=9)
    fig.text(
        0.055,
        0.058,
        "В исходном порядке слева все три системы получили 0 из 44. В остальных строках не нашлось готовых пар для возврата обоих имён.",
        size=9.1,
        color=SECONDARY,
    )
    return fig


def collisions():
    s = data("c6i")["annotation"]
    fig = page(
        "Четыре предложения меняют вывод об очереди",
        "Находки за 67 проверок  ·  Пять блоков произведений  ·  Модель переобучена после исключения спорных предложений",
        5.5,
    )
    ax = fig.add_axes((0.11, 0.22, 0.46, 0.49))
    grid(ax)
    for i, (k, label, c) in enumerate((("rule", "Правило", BLUE), ("full", "Регрессия", TEAL))):
        values = [s[j][k] for j in ("regression", "regression_without")]
        pos = np.arange(2) + 0.16 * (2 * i - 1)
        ax.bar(pos, values, width=0.285, label=label, color=c)
        for x, v in zip(pos, values, strict=True):
            ax.text(x, v + 0.8, fmt(v, 0 if v.is_integer() else 2), ha="center", color=c, weight="bold")
    ax.set_xticks([0, 1], ["Все 959 слов", "Остальные 913 слов"])
    ax.set_ylim(0, 43)
    ax.set_ylabel("Строгие расхождения")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2)
    ax = fig.add_axes((0.635, 0.212, 0.31, 0.49))
    ax.axis("off")
    ax.set_title("Семь пар с пересечением", size=11.4)
    for i, label in enumerate(("GV05chupsau", "Kv", "T09hjatm", "GSD36visnu")):
        chosen = [r for r in s["components"] if r["file"] == label]
        y = 0.87 - i * 0.216
        ax.text(0, y, label, va="center", fontsize=10)
        for j, r in enumerate(chosen):
            for m in range(2):
                ax.scatter(
                    0.47 + j * 0.19 + m * 0.074,
                    y,
                    s=131,
                    c=RUST if m < r["disagreements"] else GRID,
                    marker="s",
                    edgecolors="none",
                )
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.text(0, 0.00, "■  13 из 14 слов без подтверждения", color=RUST, fontsize=9.6, weight="bold")
    fig.text(
        0.055,
        0.058,
        "Справа указаны четыре произведения. Одна пара объединяет два слова с пересекающимися английскими позициями.",
        color=SECONDARY,
        size=9.4,
    )
    return fig


def reserve():
    d = data("c6j")
    chosen = d["all"]["67"]
    fig = page(
        "Сколько мест оставить для пропусков",
        "Карточка 03    ·    67 проверок из 959 слов    ·    28 мест для пустых ответов выделены пропорционально их доле",
        5.9,
    )
    ax = fig.add_axes((0.075, 0.245, 0.48, 0.48))
    right = fig.add_axes((0.65, 0.244, 0.302, 0.48))
    grid(ax)
    xs = np.arange(68)
    ax.axvline(chosen["empty"], c=GRAY, lw=1.2, ls="--")
    for k, color, title in (
        ("error", BLUE, "Все расхождения"),
        ("offered_error", RUST, "Непустые"),
        ("omission", TEAL, "Пропуски"),
    ):
        ys = np.array([chosen["curve"][str(x)][k] for x in xs])
        ax.plot(xs, ys, lw=2.3, color=color, label=title)
        x = chosen["empty"]
        ax.scatter(x, ys[x], c=color, s=53, zorder=3, edgecolors="white")
    ax.set_xticks([0, 10, 20, 28, 40, 50, 60, 67])
    ax.set(xlim=(0, 67), ylim=(0, 41), yticks=[0, 10, 20, 30, 40])
    ax.set_xlabel("Число мест для пустых ответов")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.016),
        ncol=3,
        fontsize=9.4,
        columnspacing=1.1,
        handlelength=1.6,
    )
    grid(right)
    right.set_title("Расхождения за те же 67 проверок", size=10.6)
    for i, (k, label, color) in enumerate(
        (("ordinary", "Голоса", GRAY), ("protected", "С резервом и пересечениями", BLUE))
    ):
        x = np.arange(2) + 0.17 * (2 * i - 1)
        vals = [d[s]["67"][k]["error"] for s in ("all", "without")]
        right.bar(x, vals, width=0.298, color=color, label=label)
        for j, y in zip(x, vals, strict=True):
            right.text(j, y + 0.81, fmt(y), ha="center", size=9.6, color=color, weight="bold")
    right.set_xticks([0, 1], ["Все слова", "Без четырёх\nпредложений"])
    right.set(ylim=(0, 47), yticks=[0, 10, 20, 30, 40])
    right.legend(
        loc="upper left", ncol=2, fontsize=8.5, handlelength=1.15, columnspacing=0.9, borderaxespad=0.45
    )
    fig.text(
        0.055,
        0.078,
        "Из 36,07 ожидаемых расхождений 25,50 относятся к непустым ответам, 10,29 — к подтверждённым пропускам.",
        fontsize=9.4,
        color=SECONDARY,
    )
    fig.text(
        0.055,
        0.041,
        "Ещё 0,29 приходится на пустые ответы без большинства экспертов. При равном приоритете показано среднее по всем порядкам.",
        fontsize=9.4,
        color=SECONDARY,
    )
    return fig


def third():
    d = data("c4k")
    g = data("c4l")["steps"]
    fig = page(
        "Когда стоит запросить третий перевод",
        "Карточка 01   ·   Разница доли ошибок в процентных пунктах   ·   Слева от нуля лучше   ·   95%-е интервалы по парам и стихам",
        5.5,
    )
    ax = fig.add_axes((0.275, 0.226, 0.565, 0.532))
    left = ["Номер стиха, chrF2", "Номер стиха, chrF++", "Выходы E1 и E2, шаг 384"]
    rows = [d[v]["paired"]["unit"]["staged_minus"]["flat"] for v in ("chrf", "chrfpp", "e1_e2")]
    rows += [g["384"]["paired"]["unit"][v] for v in ("vs_staged", "vs_flat")]
    y = [4, 3, 2, 0.48, -0.52]
    labels = [*left, "С отсрочкой к 20 + 5", "С отсрочкой к 25 + 0"]
    grid(ax, "x")
    ax.axvline(0, color=SECONDARY, lw=1.2)
    ax.axhline(1.24, color=GRID, lw=1)
    for i, (r, h) in enumerate(zip(rows, y, strict=True)):
        lo, hi = np.array(r["ci95"]) * 100
        x = r["delta"] * 100
        color = TEAL if hi < 0 else RUST if lo > 0 else BLUE
        ax.hlines(h, lo, hi, color=color, lw=2.2)
        ax.scatter(x, h, c=color, s=64, edgecolors="white", zorder=3)
        ax.text(1.10, h, ("+" if x > 0 else "") + fmt(x) + " п. п.", weight="bold", va="center", color=color)
    ax.set_yticks(y, labels)
    ax.set_xticks(np.arange(-0.75, 1.01, 0.25))
    ax.set(xlim=(-0.825, 1.04), ylim=(-1.05, 4.52))
    ax.tick_params(axis="y", length=0, pad=12)
    ax.spines["left"].set_visible(False)
    fig.text(0.055, 0.820, "20 вторых и 5 третьих вместо 25 вторых на 100 решений", weight="bold", size=11.4)
    fig.text(
        0.055,
        0.080,
        "В двух нижних строках третий запрос отложен, если обе предыдущие разницы E1 и E2 равны нулю. Использован шаг 384.",
        size=9.4,
        color=SECONDARY,
    )
    fig.text(
        0.055,
        0.040,
        "Выбор стиха проверен по его номеру. На переводах E1 и E2 проверено согласие с двумя другими версиями.",
        size=9.4,
        color=SECONDARY,
    )
    return fig


def lexicon():
    d = data("c5n")["systems"]
    earlier = data("c5m")["systems"]["e1"]["dice"]
    fig = page(
        "Почему правильных имён недостаточно",
        "Карточка 02   ·   46 коротких событий   ·   Изменённые ответы E1 и строгая оценка направления по всем 46 фразам",
        5.9,
    )
    ax = fig.add_axes((0.267, 0.22, 0.33, 0.525))
    right = fig.add_axes((0.69, 0.22, 0.26, 0.525))
    grid(ax, "x")
    grid(right)
    first = d["e1"]["plurality"]["all"]["baseline_strict"]["preserved"]
    rows = [None, earlier, d["e1"]["plurality"], d["e1"]["supported"], d["e1"]["supplied"]]
    colors = [GRAY, BLUE, BLUE, TEAL, RUST]
    y = np.arange(4, -1, -1)
    names = [
        "Исходный ответ",
        "Совпадение двух пар",
        "Свободный выбор",
        "Проверка обозначений",
        "Известны оба слова",
    ]
    vals = [0] + [r["all"]["active"] for r in rows[1:]]
    exact = [0] + [r["all"]["terms_correct"]["2"] for r in rows[1:]]
    solved = [first] + [r["all"]["strict"]["preserved"] for r in rows[1:]]
    ax.barh(y, vals, height=0.51, color=GRID)
    ax.barh(y, exact, height=0.51, color=colors)
    ax.set_yticks(y, names)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set(xlim=(0, 52), ylim=(-0.56, 4.55))
    ax.set_title("Оба слова точны / все замены", fontsize=11.2)
    for yy, e, v, c in zip(y, exact, vals, colors, strict=True):
        ax.text(
            v + 0.8, yy, f"{e} / {v}" if v else "Без замен", va="center", weight="bold", color=c, fontsize=9.4
        )
    right.barh(y, solved, height=0.51, color=colors)
    right.set(xlim=(0, 17), ylim=(-0.56, 4.55), yticks=[], xticks=[0, 5, 10, 15])
    right.set_title("Сохранено из 46", fontsize=11.2)
    grid(right, "x")
    for yy, v, c in zip(y, solved, colors, strict=True):
        right.text(v + 0.35, yy, str(v), va="center", weight="bold", color=c)
    for a in ax, right:
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0, pad=12)
        a.axhline(0.5, color=GRID, lw=1)
    fig.text(
        0.055,
        0.078,
        "Слева — точные совпадения с ключом среди замен. Справа — все уверенные сохранения по оценке ИИ, включая прежние ответы.",
        fontsize=9.4,
        color=SECONDARY,
    )
    fig.text(
        0.055,
        0.041,
        "Последняя строка использует оба английских обозначения из ключа. Во второй, третьей и четвёртой строках словарь построен на train.",
        fontsize=9.4,
        color=SECONDARY,
    )
    return fig


def priorities():
    d = data("c4m")["evaluation"]["rates"]
    g = data("c4n")["steps"]
    fig = page(
        "Как выбрать один перевод и когда запросить второй",
        "Карточка 01   ·   Слева ошибка определения стиха   ·   Справа изменение расхождений с тремя контрольными версиями",
        5.9,
    )
    ax = fig.add_axes((0.225, 0.22, 0.256, 0.50))
    other = fig.add_axes((0.64, 0.22, 0.245, 0.50))
    grid(ax, "x")
    grid(other, "x")
    y = [4.2, 3.2, 2.2, 0.8, -0.2]
    items = ["last", "random", "first", "random_two", "first_two"]
    names = ["Последний в списке", "Один случайный", "Первый в списке", "Два случайных", "Два первых"]
    points = [100 * d[k] for k in items]
    colors = [RUST, GRAY, TEAL, GRAY, TEAL]
    ax.barh(y, points, height=0.53, color=colors)
    ax.set_yticks(y, names)
    ax.set(xlim=(0, 7.85), xticks=[0, 2, 4, 6], ylim=(-0.82, 4.85))
    ax.axhline(1.5, color=GRID, lw=1)
    for h, v, c in zip(y, points, colors, strict=True):
        ax.text(v + 0.15, h, fmt(v) + "%", va="center", weight="bold", color=c, fontsize=9.4)
    other.axvline(0, color=SECONDARY, lw=1.2)
    steps = ["128", "256", "384", "512"]
    for h, k in zip(range(3, -1, -1), steps, strict=True):
        row = g[k]["paired"]["i"]
        lo, hi = np.array(row["ci95"]) * 100
        x = row["delta"] * 100
        c = RUST if k == "384" else BLUE
        other.hlines(h, lo, hi, color=c, lw=2.2)
        other.scatter(x, h, c=c, s=62, edgecolors="white", zorder=3)
        other.text(1.14, h, ("+" if x > 0 else "") + fmt(x), va="center", weight="bold", color=c)
    other.set(
        yticks=[3, 2, 1, 0],
        yticklabels=["Шаг " + k for k in steps],
        xlim=(-2, 1),
        ylim=(-0.5, 3.5),
        xticks=[-2, -1, 0, 1],
    )
    other.get_yticklabels()[2].set_weight("bold")
    for a in ax, other:
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0, pad=10)
    fig.text(0.055, 0.784, "Выбор версии по другим главам", weight="bold", size=11.4)
    fig.text(0.551, 0.784, "Поправка на сходство E1 и E2, п. п.", weight="bold", size=11.4)
    fig.text(
        0.055,
        0.08,
        "Первый и последний — доступные эталоны по рейтингу глав 5–11. Их проверили на 204 парах стихов в 11 других главах.",
        size=9.4,
        color=SECONDARY,
    )
    fig.text(
        0.055,
        0.041,
        "Справа сравниваем две очереди при 25 вторых эталонах на 100 решений. 95%-е интервалы получены при пересборке стихов.",
        size=9.4,
        color=SECONDARY,
    )
    return fig


def polarity():
    d = data("c4o")
    fig = page(
        "Вставку отрицания стало легче заметить, потерю — сложнее",
        "Карточка 01   ·   Ошибочный выбор изменённой фразы, %   ·   Те же варианты при двух внешних эталонах",
        5.55,
    )
    names = ["Два chrF2", "Два сигнала в английском", "С учётом санскрита"]
    methods = ["two", "english", "joint"]
    labels = ["Вставка not", "Удаление not", "Среднее поровну"]
    stats = [d["insert"]["rates"], d["delete"]["rates"], d["balanced"]]
    colors = [GRAY, BLUE, TEAL]
    for i, (label, values) in enumerate(zip(labels, stats, strict=True)):
        ax = fig.add_axes((0.267 + 0.246 * i, 0.234, 0.191, 0.47))
        grid(ax, "x")
        ax.set_title(label, size=11.2)
        y = [2, 1, 0]
        rates = [values[k] * 100 for k in methods]
        ax.barh(y, rates, height=0.47, color=colors)
        for h, x, c in zip(y, rates, colors, strict=True):
            ax.text(x + 0.75, h, fmt(x) + "%", color=c, weight="bold", va="center", size=9.6)
        ax.set(
            yticks=y,
            yticklabels=names if i == 0 else [""] * 3,
            xlim=(0, 43.5),
            xticks=[0, 10, 20, 30, 40],
            ylim=(-0.53, 2.54),
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=12)
    fig.text(
        0.055,
        0.078,
        "Из 2 178 вставок правило с санскритом исправило 641 выбор и испортило 3. Из 300 удалений оно добавило 9 ошибок.",
        color=SECONDARY,
        size=9.6,
    )
    fig.text(
        0.055,
        0.037,
        "Две стороны имеют равный вес. В 193 стихах использовано 413 исходных фраз, каждую сравнили с шестью парами версий.",
        color=SECONDARY,
        size=9.6,
    )
    return fig


def rotation():
    d = data("c6m")["models"]
    names = [
        "Gemma 2 9B",
        "Qwen 9B · 1 эпоха",
        "Qwen 9B · 3 эпохи",
        "Qwen 2B · 1 эпоха",
        "Qwen 2B · 3 эпохи",
        "Qwen 9B · без MITRA",
    ]
    keys = [
        "gemma2-9b-mitra",
        "qwen35-9b-mitra",
        "qwen35-9b-mitra-3ep",
        "qwen35-2b-mitra",
        "qwen35-2b-mitra-3ep",
        "qwen35-9b-vanilla",
    ]
    fig = page(
        "Пересечения помогают очереди по-разному",
        "Карточка 03   ·   Изменение числа находок за 67 проверок при переходе от голосов к резерву и приоритету пересечений",
        6.2,
    )
    ax = fig.add_axes((0.257, 0.205, 0.48, 0.54))
    grid(ax, "x")
    ax.axvline(0, color=SECONDARY, lw=1.1)
    y = list(range(5, -1, -1))
    for j, key in zip(y, keys, strict=True):
        row = d[key]["all"]["budgets"]["67"]["paired"]["error"]
        smaller = d[key]["without"]["budgets"]["67"]
        v = smaller["protected"]["error"] - smaller["ordinary"]["error"]
        x = row["delta"]
        c = TEAL if row["ci95"][0] > 0 else BLUE
        ax.hlines(j, *row["ci95"], color=c, lw=2.3)
        ax.scatter(x, j, c=c, s=62, edgecolors="white", zorder=3)
        for h, tx, color in ((x, 18.3, c), (v, 25.7, RUST if v < 0 else SECONDARY)):
            ax.text(
                tx, j, ("+" if h > 0 else "") + fmt(h), va="center", ha="right", weight="bold", color=color
            )
    ax.set(yticks=y, yticklabels=names, xlim=(-5, 16), xticks=[-4, 0, 4, 8, 12, 16], ylim=(-0.45, 5.55))
    ax.get_yticklabels()[0].set_weight("bold")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    fig.text(0.055, 0.788, "Основная система", weight="bold")
    fig.text(0.258, 0.788, "Разность и 95%-й интервал", weight="bold")
    fig.text(0.79, 0.788, "Все", ha="right", weight="bold")
    fig.text(0.96, 0.788, "Без пересечений", ha="right", weight="bold")
    fig.text(
        0.055,
        0.075,
        "В последней колонке очередь составлена заново после исключения целых предложений с пересечениями у основной системы.",
        size=9.4,
        color=SECONDARY,
    )
    fig.text(
        0.055,
        0.036,
        "Основное сравнение выбрано для Gemma. У разных систем различаются доступные предложения и исходное число расхождений.",
        size=9.4,
        color=SECONDARY,
    )
    return fig


def ballots():
    d = data("c6n")["thresholds"]
    g = data("c6o")["budgets"]["67"]
    fig = page(
        "Чем различаются отбор для эксперта и автозамена",
        "Карточка 03   ·   959 слов MITRA из 80 предложений train   ·   Qwen 9B MITRA после одной эпохи",
        5.9,
    )
    ax = fig.add_axes((0.206, 0.23, 0.277, 0.46))
    other = fig.add_axes((0.68, 0.23, 0.245, 0.46))
    grid(ax, "x")
    grid(other, "x")
    keys = ["two", "staged", "five"]
    y = [2, 1, 0]
    for h, k, c in zip(y, keys, [GRAY, TEAL, BLUE], strict=True):
        v = g[k]["error"]
        ax.barh(h, v, 0.47, color=c)
        ax.text(v + 0.75, h, fmt(v), va="center", weight="bold", color=c, size=9.7)
    ax.set(
        yticks=y,
        yticklabels=["2 голоса", "2 или 5", "5 голосов"],
        xticks=[0, 10, 20, 30, 40],
        xlim=(0, 49),
        ylim=(-0.55, 2.55),
    )
    for h, k in zip(y, ("3", "4", "5"), strict=True):
        r = d[k]["all"]
        x, z = r["fixed"], r["damaged"]
        other.barh(h, -z, 0.47, color=RUST)
        other.barh(h, x, 0.47, color=TEAL)
        other.text(-z - 1.6, h, str(z), color=RUST, va="center", ha="right", weight="bold")
        other.text(x + 1.6, h, str(x), color=TEAL, va="center", weight="bold")
    other.set(
        yticks=y,
        yticklabels=["≥ 3 из 5", "≥ 4 из 5", "5 из 5"],
        xticks=[-30, -20, -10, 0, 10, 20],
        xlim=(-42, 30),
        ylim=(-0.55, 2.55),
    )
    other.set_xticklabels(["30", "20", "10", "0", "10", "20"])
    other.axvline(0, color=SECONDARY, lw=1)
    for a in ax, other:
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0, pad=11)
    fig.text(0.055, 0.788, "Находки за 67 проверок", size=11.4, weight="bold")
    fig.text(0.055, 0.733, "160, 220 или 400 ответов других моделей", size=9.5, color=SECONDARY)
    fig.text(0.553, 0.788, "Итог автоматических замен", size=11.4, weight="bold")
    fig.text(0.681, 0.733, "Потери", size=9.8, color=RUST, weight="bold")
    fig.text(0.926, 0.733, "Исправления", size=9.8, color=TEAL, weight="bold", ha="right")
    fig.text(
        0.055,
        0.078,
        "Слева три дополнительных голоса запрошены для 20 из 80 предложений. Выигрыш к двум голосам неустойчив по произведениям.",
        color=SECONDARY,
        size=9.4,
    )
    fig.text(
        0.055,
        0.039,
        "Справа при пороге 3 из 5 ещё пять замен оставили ответ неподтверждённым. Реальные исправления в корпус не вносились.",
        color=SECONDARY,
        size=9.4,
    )
    return fig


def mixed():
    a, b = [data(k)["systems"] for k in ("c5o", "c5p")]
    fig = page(
        "Что помогает выбрать направление действия",
        "Карточка 02   ·   Одно имя и одно нарицательное   ·   36 пар слов, шесть глаголов и два направления",
        6.4,
    )
    methods = [
        (a, "active", "Только актив", GRAY),
        (b, "mixed", "Сумма по двум залогам", BLUE),
        (a, "exchange", "Обмен окончаниями", TEAL),
    ]
    systems = ["b0", "e1", "e2"]
    for ix, (group, title, sub, ticks) in enumerate(
        (
            ("early", "Объект перед субъектом", "Верных выборов из 1 296", [0, 300, 600, 900, 1200]),
            (
                "perfect",
                "Без ошибок в обе стороны",
                "Групп со всеми 12 верными выборами из 216",
                [0, 50, 100, 150, 200],
            ),
        )
    ):
        left = 0.055 + ix * 0.475
        fig.text(left, 0.744, title, weight="bold", size=11.6)
        fig.text(left, 0.698, sub, color=SECONDARY, size=9.7)
        ax = fig.add_axes((left + 0.044, 0.20, 0.36, 0.46))
        grid(ax, "x")
        y = np.array([2, 1, 0])
        for offset, (table, k, label, c) in zip([0.245, 0, -0.245], methods, strict=True):
            values = [table[s][group]["correct"][k] for s in systems]
            ax.barh(y + offset, values, height=0.20, label=label, color=c)
            for h, n in zip(y + offset, values, strict=True):
                ax.text(
                    n + ticks[-1] * 0.02,
                    h,
                    f"{n:,}".replace(",", " "),
                    size=9.1,
                    weight="bold",
                    va="center",
                    color=c,
                )
        ax.set(
            yticks=y,
            yticklabels=[s.upper() for s in systems],
            xticks=ticks,
            xlim=(0, ticks[-1] * 1.24),
            ylim=(-0.50, 2.50),
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=10)
        if ix == 0:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="center left",
                bbox_to_anchor=(0.045, 0.82),
                ncol=3,
                fontsize=10,
            )
    fig.text(
        0.055,
        0.073,
        "Слева считаем три порядка с ранним объектом. Справа для каждой пары слов и глагола проверяем все шесть порядков в обе стороны.",
        size=9.3,
        color=SECONDARY,
    )
    fig.text(
        0.055,
        0.033,
        "Выбор между готовыми фразами. Для проверки окончаний нужен второй вход, для суммы по залогам — две дополнительные фразы.",
        size=9.3,
        color=SECONDARY,
    )
    return fig


def agreement():
    systems = data("c5q")["systems"]
    fig = page(
        "Что меняется при самостоятельном переводе",
        "Карточка 02   ·   По 1 296 пар входов на систему   ·   Существительные меняются местами, глагол остаётся на месте",
        6.05,
    )
    ax = fig.add_axes((0.226, 0.22, 0.386, 0.487))
    grid(ax, "x")
    y = [5.4, 4.4, 3.2, 2.2, 1.0, 0]
    labels = []
    cols = ("correct", "reversed", "unknown")
    colors = (TEAL, RUST, GRAY)
    positions = [0.714, 0.812, 0.925]
    for j, k in enumerate(("b0", "e1", "e2")):
        d = systems[k]["early"]
        for ix, row in enumerate((d, d["after"])):
            i = 2 * j + ix
            left = 0
            labels.append(k.upper() + ("    O раньше S" if not ix else "    S раньше O"))
            for key, color, x in zip(cols, colors, positions, strict=True):
                value = row["strict"][key]
                ax.barh(y[i], value, left=left, height=0.58, color=color)
                left += value
                ax.text(
                    x,
                    y[i],
                    f"{value:,}".replace(",", " "),
                    va="center",
                    ha="right",
                    transform=mpl.transforms.blended_transform_factory(fig.transFigure, ax.transData),
                    size=11,
                    color=color,
                    weight="bold",
                )
            if left != 1296:
                raise ValueError("Missing or repeated role outcome")
    ax.set(yticks=y, yticklabels=labels, xticks=[0, 300, 600, 900, 1200], xlim=(0, 1296), ylim=(-0.6, 6))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=11)
    fig.text(0.055, 0.76, "Порядок участников в исходнике", weight="bold", size=11.4)
    for label, color, x in zip(("Верно", "Наоборот", "Вне правил"), colors, positions, strict=True):
        fig.text(x, 0.76, label, ha="right", weight="bold", size=9.6, color=color)
    fig.text(
        0.055,
        0.078,
        "O — объект, S — субъект. В каждой паре первая строка показывает исходный порядок, вторая — после перестановки.",
        size=9.4,
        color=SECONDARY,
    )
    fig.text(
        0.055,
        0.039,
        "Грамматика распознаёт полный актив или пассив. Допустимые синонимы могут оказаться вне правил. Все выходы входят в расчёт.",
        size=9.4,
        color=SECONDARY,
    )
    return fig


def shortlist():
    d = data("c5r")
    fig = page(
        "Есть ли в списке оба нужных слова",
        "Карточка 02   ·   46 событий и 92 обозначения участников   ·   Кандидаты по частотам совместной встречаемости в train",
        6.05,
    )
    left = fig.add_axes((0.092, 0.235, 0.347, 0.45))
    right = fig.add_axes((0.638, 0.235, 0.275, 0.45))
    grid(left)
    grid(right, "x")
    x = np.arange(1, 6)
    for k, color, marker, shift in (
        ("oracle_without_article", GRAY, "s", 1.15),
        ("oracle", BLUE, "o", -1.25),
    ):
        counts = [d[k][str(j)]["pairs"] for j in x]
        left.plot(
            x,
            counts,
            lw=2,
            marker=marker,
            color=color,
            markersize=7,
            ls="--" if k.endswith("article") else "-",
        )
        for a, b in zip(x, counts, strict=True):
            left.text(a, b + shift, str(b), size=9.6, weight="bold", ha="center", va="center", color=color)
    y = [3, 2, 1, 0]
    policies = d["systems"]["e1"]
    values = [policies[k]["coverage"]["both"] for k in ("dice", "direct", "contrast")] + [
        d["oracle"]["5"]["pairs"]
    ]
    for h, v, c in zip(y, values, [GRAY, RUST, TEAL, BLUE], strict=True):
        right.barh(h, v, 0.54, color=c)
        right.text(v + 0.65, h, str(v), size=10.4, va="center", color=c, weight="bold")
    left.set(
        xticks=x,
        xlim=(0.7, 5.3),
        ylim=(0, 20),
        yticks=[0, 5, 10, 15, 20],
        xlabel="Число вариантов на одного участника",
    )
    right.set(
        yticks=y,
        yticklabels=["По Дайсу", "По вероятности", "С вычитанием", "Предел списка"],
        xticks=[0, 5, 10, 15, 20],
        xlim=(0, 20),
        ylim=(-0.6, 3.6),
    )
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", length=0, pad=10)
    fig.text(0.055, 0.782, "Обе формы доступны в списках", weight="bold", size=11.4)
    fig.text(0.055, 0.73, "Точное совпадение", weight="bold", size=9.4, color=BLUE)
    fig.text(0.257, 0.73, "Без учёта артикля", weight="bold", size=9.4, color=GRAY)
    fig.text(0.527, 0.782, "Обе формы выбраны верно у E1", weight="bold", size=11.4)
    fig.text(0.527, 0.73, "Из 46 событий, до пяти вариантов на слово", size=9.4, color=SECONDARY)
    fig.text(
        0.055,
        0.069,
        "Предел списка показывает, сколько пар можно было бы восстановить, заранее зная правильные английские формы.",
        color=SECONDARY,
        size=9.4,
    )
    fig.text(
        0.055,
        0.03,
        "Методы выбора работают без английского ключа. Совпадение обоих слов ещё не гарантирует верной передачи действия.",
        color=SECONDARY,
        size=9.4,
    )
    return fig


CHARTS = {
    fn.__name__: fn
    for fn in (
        routing,
        budget,
        references,
        review,
        books,
        noise,
        voice,
        script,
        matching,
        roles,
        orders,
        boundaries,
        unknown,
        directions,
        cases,
        refcost,
        triage,
        restored,
        collisions,
        reserve,
        third,
        lexicon,
        priorities,
        polarity,
        rotation,
        ballots,
        mixed,
        agreement,
        shortlist,
    )
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HISTORY / "figures")
    parser.add_argument("--dpi", type=int, default=175)
    parser.add_argument("--only", nargs="+", choices=list(CHARTS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only or CHARTS:
        fig = CHARTS[name]()
        fig.savefig(args.out / f"cpu-{name}.png", dpi=args.dpi, metadata={"Title": fig.texts[0].get_text()})
        plt.close(fig)


if __name__ == "__main__":
    main()
