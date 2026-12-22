"""Rebuild the December retrospective and the separate ZIP reader from public results."""

from datetime import datetime
import json
from pathlib import Path
import re

from ..config import read_json
from .card_index import TITLES, CODES
from .card_tables import CARDS, ROOT, table
from .outcomes import OBSERVATIONS
from .ten_results import amount, range_text, signed, summary

ORIGINAL = {
    "ff90d9": ("MLflow", "Проверка локального журнала"),
    "db1f99": ("Данные", "Аудит данных и исключение пересечений"),
    "eeb079": ("Лексика", "15 многозначных лемм для проверки"),
    "4745cc": ("B1", "Проверка ресурсов, обучение не начато"),
    "74719e": ("Данные", "Произведения для валидации и теста"),
    "de718b": ("B0", "Первая генерация на 32 сегментах"),
    "268444": ("Данные", "Первая попытка привязки обучения, прервана"),
    "f5e88c": ("Данные", "Привязка обучающей части к произведениям"),
    "8d42c6": ("Данные", "Повтор аудита в облачной среде"),
    "362f83": ("B1", "Четыре шага обучения всех параметров на 128 парах"),
    "132e84": ("E1", "Адаптер с фильтрацией по отношению длин"),
    "051e74": ("E2", "Адаптер с повышенной долей редких жанров"),
}
CATEGORIES = {
    "01": "Эталоны",
    "02": "Роли",
    "03": "Эксперт",
    "00": "Остальные CPU",
    "base": "Начало и обучение",
}
HERE = Path(__file__).parent


def study(code):
    return read_json(ROOT / "cpu" / (code + ".json"))


def journal(cards=False):
    manifest = read_json(ROOT / "cpu" / "manifest.json")
    lookup = {r["run_id"]: code for code, r in manifest.items()}
    rows = []
    for path in sorted((ROOT / "runs").glob("*.md")):
        run = path.stem
        k = lookup.get(run)
        if cards and k not in CODES:
            continue
        note = path.read_text(encoding="utf-8")
        if k:
            group = "0" + str(int(k[1]) - 3) if k in CODES else "00"
            short = k[:2].upper() + k[2:]
            title = (
                TITLES.get(k)
                or (ROOT / "cpu" / (k + ".md")).read_text(encoding="utf-8").splitlines()[0].split(" · ", 1)[1]
            )
        elif run[:6] in ORIGINAL:
            group = "base"
            short, title = ORIGINAL[run[:6]]
        else:
            continue
        at = re.search(r"^- Начало .([^\n]+).$", note, re.M)[1]
        if run not in note or not datetime.fromisoformat(at).tzinfo:
            raise ValueError(f"Unknown record: {run}")
        rows.append(
            dict(
                start_utc=at,
                series=CATEGORIES[group],
                code=short,
                question=title,
                result=OBSERVATIONS[k or run[:6]],
                run_id=run,
                note="runs/" + run + ".md",
                report=("cpu/" + k + ".md") if k else "runs/" + run + ".md",
            )
        )
    return sorted(rows, key=lambda x: (x["start_utc"], x["code"]))


def comparisons():
    raw = study("c3")["384"]["e1"]
    follow = study("c3e")
    works = []
    for work, d in follow["folds"].items():
        joint, fixed = d["joint"], d["fixed"]
        baseline = raw["work"][work]
        works.append(
            dict(
                work=work,
                n=d["held_out_n"],
                e1_384=round(baseline, 6),
                fixed=round(fixed["chrf"], 6),
                selected=round(joint["chrf"], 6),
                vs_e1=round(joint["chrf"] - baseline, 6),
                vs_fixed=round(joint["chrf"] - fixed["chrf"], 6),
                fixed_calls=fixed["calls"],
                selected_calls=joint["calls"],
                threshold=joint["calibration"]["threshold"],
                order=" ".join(joint["calibration"]["order"]),
            )
        )
    if (
        sum(r["n"] for r in works) != follow["n"]
        or sum(r["selected_calls"] for r in works) != follow["held_out"]["joint"]["calls"]
    ):
        raise ValueError("Check work assignments")
    return works


def translation():
    c3b, c3c, c3e = study("c3b"), study("c3c"), study("c3e")
    n = c3b["n"]
    curve = c3c["policies"]
    best = c3e["held_out"]["joint"]
    base = c3b["reference_e1_384"]
    scores = [
        ("Один перевод E1", base, n),
        ("E1 без циклов", curve["n1_p0"]["chrf"], n),
        ("Выбор из двух", c3b["systems"]["repeat_2"]["chrf"], n * 2),
        ("Все восемь", c3b["systems"]["repeat_8"]["chrf"], n * 8),
        ("Ранняя остановка", curve["n8_p20"]["chrf"], curve["n8_p20"]["calls"]),
        ("Подбор на других книгах", best["chrf"], best["calls"]),
    ]
    return [
        dict(method=k, chrf2=round(x, 6), vs_e1=round(x - base, 6), calls=calls, n=n)
        for k, x, calls in scores
    ]


def card_data():
    stages = {}
    for panel, d in study("c4k").items():
        stages[panel] = dict(
            n=d["n"],
            ties=d["target_ties"],
            one=d["fixed"]["one"],
            two=d["fixed"]["two"],
            three=d["fixed"]["three"],
            cost=d["policies"]["flat"]["spent"],
            policies=[
                [r["errors"], r["rate"]] for r in (d["policies"][k] for k in ("flat", "staged", "deeper"))
            ],
            interval=d["paired"]["unit"]["staged_minus"]["flat"]["ci95"],
        )
    cases, restore = {}, {}
    short, actual, answers = study("c5f"), study("c5g"), study("c5n")["systems"]
    for s in ("b0", "e1", "e2"):
        cases[s] = {}
        for order in ("osv", "sov", "all", "natural"):
            r = actual[s]["slices"]["all"] if order == "natural" else short[s]["all"][order]
            cases[s][order] = dict(
                n=r["n"], correct=[r["correct"][k] for k in ("base", "stripped", "exchange")]
            )
        restore[s] = {}
        for method, d in answers[s].items():
            r = d["all"]
            restore[s][method] = dict(
                n=r["n"],
                base=r["baseline_strict"]["preserved"],
                **r["strict"],
                changes=r["active"],
                gains=r["gains"],
                losses=r["losses"],
                interval=r["vs_base"]["ci95"],
            )
    review = {}
    d = study("c6j")
    for budget, v in d["all"].items():

        def hits(row):
            return [round(row[k], 6) for k in ("error", "offered_error", "omission", "unresolved_empty")]

        small = d["without"][budget]
        review[budget] = dict(
            q=v["empty"],
            base=hits(v["ordinary"]),
            priority=hits(v["priority"]),
            curve=[hits(v["curve"][str(i)]) for i in range(int(budget) + 1)],
            removed=[hits(small[k]) for k in ("ordinary", "protected")],
            interval=v["paired"]["vs"]["ordinary"]["ci95"]["error"],
        )
    return dict(stages=stages, cases=cases, restore=restore, review=review)


def current_panels():
    polarity = study("c4o")
    budgets = study("c6o")["budgets"]
    panels = {}
    for budget, d in budgets.items():
        panels[budget] = {
            k: dict(
                counts=[d["two"][k], d["paired"]["random"][k]["mean"], d["staged"][k], d["five"][k]],
                interval=d["paired"]["two"][k]["ci95"],
            )
            for k in ("error", "omission")
        }
    a, b, c = (study(k)["systems"] for k in ("c5o", "c5p", "c5q"))
    mixed = {}
    for s, d in c.items():
        mixed[s] = {}
        for key, row in d.items():
            if "after" not in row:
                continue
            original, voice = a[s][key]["correct"], b[s][key]["correct"]
            if (
                row["forced"] != original["active"]
                or row["forced"] != voice["active"]
                or row["n"] != row["after"]["n"]
            ):
                raise ValueError("Mixed inputs or reference labels changed")
            mixed[s][key] = dict(
                n=row["n"],
                ready=[original["active"], voice["mixed"], original["exchange"]],
                generated=[x["strict"] for x in (row, row["after"])],
                both=row["forced_and_generated"],
            )
    return dict(
        polarity={key: polarity[key]["rates"] for key in ("insert", "delete")},
        panels=panels,
        mixed=mixed,
    )


def inline_font():
    import base64
    from io import BytesIO
    import logging
    import matplotlib
    from fontTools import subset
    from fontTools.ttLib import TTFont

    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    font = TTFont(fonts / "DejaVuSerif-Bold.ttf", recalcTimestamp=False)
    subsetter = subset.Subsetter()
    subsetter.populate(
        unicodes=set(range(32, 127))
        | set(range(0x400, 0x460))
        | {0x2013, 0x2014, 0x2192, 0xA0, 0x202F, 0xAB, 0xBB}
    )
    logging.getLogger("fontTools.subset").setLevel(logging.ERROR)
    subsetter.subset(font)
    font.flavor = "woff"
    buf = BytesIO()
    font.save(buf)
    return base64.b64encode(buf.getvalue()).decode(), (fonts / "LICENSE_DEJAVU").read_text(encoding="utf-8")


def render(cards, font):
    from jinja2 import Environment, StrictUndefined

    env = Environment(autoescape=True, undefined=StrictUndefined)
    tpl = env.from_string((HERE / "report.html.jinja").read_text(encoding="utf-8"))
    data = card_data()
    data["ten"] = summary()
    data.update(current_panels())
    if not cards:
        data.update(works=comparisons(), translation=translation())
    rows = journal(cards)
    return (
        tpl.render(
            cards=cards,
            local="" if cards else "cards/",
            root="../" if cards else "",
            journal=rows,
            ten=data["ten"],
            amount=amount,
            signed=signed,
            range_text=range_text,
            labels=dict(gain="Улучшение", loss="Ухудшение", uncertain="Неясно"),
            groups=list(dict.fromkeys(r["series"] for r in rows)),
            figures=json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c"),
            font=font[0],
            license="\n".join(line.rstrip() for line in font[1].splitlines()),
            script=(HERE / "report.js").read_text(encoding="utf-8"),
            css=(HERE / "report.css").read_text(encoding="utf-8"),
        ).strip()
        + "\n"
    )


def main():
    font = inline_font()
    for path, body in {
        ROOT / "project-runs.csv": table(journal()),
        ROOT / "project-works.csv": table(comparisons()),
        ROOT / "project-methods.csv": table(translation()),
        ROOT / "report.html": render(False, font),
        CARDS / "report.html": render(True, font),
    }.items():
        path.write_text(body, encoding="utf-8")
        print(path.relative_to(ROOT), len(body.encode()), "bytes")


if __name__ == "__main__":
    main()
