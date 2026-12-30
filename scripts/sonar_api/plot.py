"""Plot measured paired BLEURT differences using the saved confidence intervals."""

import csv
from pathlib import Path
import argparse

from .analyze import ROOT

LABELS = {
    "all": "Вся выборка",
    "epic": "Эпос",
    "poetry": "Поэзия",
    "purana": "Пураны",
    "religious": "Религиозные тексты",
    "treatise": "Трактаты",
    "vedic": "Ведийские тексты",
}


def plot(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, FuncFormatter

    def read(name):
        with (folder / name).open(encoding="utf-8", newline="") as src:
            return [r for r in csv.DictReader(src) if r["metric"] == "bleurt"]

    def num(value, signed=False):
        fmt = "+.3f" if signed else ".3f"
        return format(float(value), fmt).replace(".", ",").replace("-", "−")

    rows = read("summary.csv")[:1] + sorted(
        read("by_genre.csv"), key=lambda row: -float(row["delta"])
    )
    fig = plt.figure(figsize=(11.6, 4.85), facecolor="white")
    ax = fig.add_axes([0.544, 0.191, 0.421, 0.598])
    body = fig.add_axes([0.03, 0.191, 0.495, 0.598])
    for panel in [ax, body]:
        panel.set_ylim(-0.5, len(rows) - 0.5)
        panel.axhline(5.5, color="#888888", lw=0.8)
        panel.set_yticks([])
    body.axis("off")
    for x, label, align in [
        (0, "Фрагменты", "left"),
        (0.445, "N", "right"),
        (0.625, "Qwen3", "right"),
        (0.805, "Qwen4", "right"),
        (0.99, "Разность", "right"),
    ]:
        body.text(x, 6.78, label, fontweight="bold", size=10, ha=align, va="center")
    for i, r in enumerate(rows):
        y = len(rows) - i - 1
        weight = "bold" if i == 0 else "normal"
        body.text(
            0, y, LABELS[r["group"]], size=11, weight=weight, ha="left", va="center"
        )
        for x, v in [
            (0.445, r["n"]),
            (0.625, num(r["qwen3"])),
            (0.805, num(r["qwen4"])),
            (0.99, num(r["delta"], True)),
        ]:
            body.text(x, y, v, size=10.7, weight=weight, ha="right", va="center")
        lo, hi, d = [float(r[k]) for k in ("ci95_low", "ci95_high", "delta")]
        ax.hlines(y, lo, hi, color="black", lw=2 if i == 0 else 1.4)
        ax.vlines([lo, hi], y - 0.09, y + 0.09, color="black", lw=1.2)
        ax.scatter(
            d,
            y,
            s=59 if i == 0 else 42,
            c="black" if i == 0 else "white",
            marker="D" if i == 0 else "o",
            edgecolors="black",
            linewidths=1.5,
            zorder=4,
        )
    ax.axvline(0, color="#484848", ls="--", lw=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", c="#dedede", lw=0.7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda x, pos: (
                f"{x:+.2f}".replace(".", ",").replace("-", "−")
                if abs(x) > 0.0001
                else "0"
            )
        )
    )
    for s in ("top", "left", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(axis="x", labelsize=9, length=3, pad=5)
    fig.text(
        0.03,
        0.935,
        "BLEURT-20 при замене Qwen3-4B на Qwen4-35B-A3B",
        weight="bold",
        size=17,
    )
    fig.text(
        0.03,
        0.881,
        "SONAR · E1S · до 10 примеров на запрос · 300 пар переводов",
        size=11,
        color="#3b3b3b",
    )
    ax.text(
        0.5,
        6.78,
        "Qwen4 минус Qwen3, 95%-й интервал",
        transform=ax.get_yaxis_transform(),
        size=10,
        weight="bold",
        ha="center",
        va="center",
    )
    fig.text(
        0.03,
        0.055,
        "Интервалы рассчитаны по 1 000 парных бутстрэп-выборок. Пунктир обозначает равенство средних.",
        size=10,
    )
    fig.savefig(folder / "bleurt-by-genre.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT)
    plot(parser.parse_args().folder)
