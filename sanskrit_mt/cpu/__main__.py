"""Measure one study and save local MLflow artifacts. No external inference services."""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.request import urlopen

from ..config import DEFAULT_CONFIG, DEFAULT_WORK_DIR, file_sha256, load_config, read_json, write_json
from .common import SOURCES, Study, check

STUDIES = {
    "c1": ("scripts", "Письменность и разбиение слов"),
    "c1b": ("boundaries", "Только пробелы в двух санскритских чтениях"),
    "c1c": ("unknown", "Пустые переводы на латинице"),
    "c1d": ("interaction", "Влияние декодирования на разрыв между письменностями"),
    "c2": ("matching", "Токенизация и сопоставление предложений"),
    "c3": ("routing", "Трудные строки и повторяющиеся переводы"),
    "c3b": ("ensemble", "Чувствительность к числу переводов"),
    "c3c": ("cascade", "Сколько переводов понадобится"),
    "c3d": ("blocking", "Запрет повторных троек токенов"),
    "c3e": ("orders", "Влияние порядка запросов и перенос правила остановки"),
    "c3f": ("transfer", "Декодирование исходной NLLB без адаптеров"),
    "c3g": ("transfer", "Перенос запрета повторов на E2"),
    "c4": ("references", "Зависимость метрики от эталона"),
    "c4b": ("duplicate_refs", "Проверка совпадающих эталонов"),
    "c4c": ("content", "Имена, отрицания и проверка метрик"),
    "c4d": ("quality", "Сопоставление трёх моделей после запрета повторов"),
    "c4e": ("verse_audit", "Карточка 01 · Границы стихов и совместный контроль эталонов"),
    "c4f": ("reference_budget", "Карточка 01 · Когда запрашивать второй эталон"),
    "c4g": ("reference_transfer", "Карточка 01 · Устойчивость выбора между переводами E1 и E2"),
    "c4h": ("reference_reuse", "Карточка 01 · Один второй эталон на четыре сравнения"),
    "c4i": ("reference_weight", "Карточка 01 · Сколько дают редкие слова при одном эталоне"),
    "c4j": ("negation_guard", "Карточка 01 · Вставка и потеря отрицания"),
    "c4k": ("reference_stages", "Карточка 01 · Сколько третьих эталонов стоит запрашивать"),
    "c4l": ("reference_ties", "Карточка 01 · Как распределить запросы после двух нулевых разниц"),
    "c4m": ("reference_choice", "Карточка 01 · Выбор одной версии по другим главам"),
    "c4n": ("reference_distance", "Карточка 01 · Повторная оценка с поправкой на сходство E1 и E2"),
    "c4o": ("negation_source", "Карточка 01 · Отрицание в санскрите и согласие двух эталонов"),
    "c5": ("roles", "Порядок слов и роли участников"),
    "c5b": ("voice", "Пассивный залог и порядок упоминаний"),
    "c5c": ("frame_order", "Карточка 02 · Порядок трёх компонентов в корпусных событиях"),
    "c5d": ("role_panel", "Карточка 02 · Направление действия в самостоятельных переводах"),
    "c5e": ("short_roles", "Карточка 02 · Самостоятельный перевод 46 событий в шести порядках"),
    "c5f": ("case_controls", "Карточка 02 · Выбор ролей после вычитания предпочтений модели"),
    "c5g": ("case_transfer", "Карточка 02 · Контроль окончаний на корпусных событиях"),
    "c5h": ("case_decoding", "Карточка 02 · Направление в самостоятельном переводе с подстановкой имён"),
    "c5i": ("canonical_roles", "Карточка 02 · Нормализация порядка при двух парах имён"),
    "c5j": ("restoration", "Карточка 02 · Возврат исходных участников после генерации"),
    "c5k": ("rendered_roles", "Карточка 02 · Восстановление исходных слов без английского словаря"),
    "c5l": ("isolated_roles", "Карточка 02 · Перевод обозначений участников без контекста"),
    "c5m": ("term_roles", "Карточка 02 · Словарь участников по частотам в train"),
    "c5n": ("relaxed_roles", "Карточка 02 · Сколько удаётся вернуть при ослаблении отбора фраз"),
    "c5o": ("mixed_cases", "Карточка 02 · Падежи в шести порядках с именем и нарицательным"),
    "c5p": ("mixed_voice", "Карточка 02 · Два английских залога при выборе направления действия"),
    "c5q": ("mixed_free", "Карточка 02 · Самостоятельный перевод при перестановке участников"),
    "c5r": ("term_rerank", "Карточка 02 · Выбор английского слова из пяти вариантов по оценкам NLLB"),
    "c6": ("review", "Очередь эксперта и проекция имён"),
    "c6b": ("entities", "Имена и перенос выравниваний"),
    "c6c": ("expert_cases", "Карточка 03 · Устойчивость очереди и расхождения при единогласии"),
    "c6d": ("review_empty", "Карточка 03 · Как находить пропуски в той же очереди"),
    "c6e": ("review_fit", "Карточка 03 · Отбор на произведениях вне обучения"),
    "c6f": ("review_cost", "Карточка 03 · Цена чтения предложения перед проверкой слова"),
    "c6g": ("review_refit", "Карточка 03 · Повторное обучение при пересборке произведений"),
    "c6h": ("review_collision", "Карточка 03 · Пересекающиеся границы без обучения"),
    "c6i": ("review_concentration", "Карточка 03 · Очередь без четырёх предложений с пересечениями"),
    "c6j": ("review_reserve", "Карточка 03 · Отдельные места для пропусков в очереди"),
    "c6k": ("review_matched", "Карточка 03 · Нужна ли регрессия при одинаковых квотах"),
    "c6l": ("review_allocation", "Карточка 03 · Число пустых мест и порядок слов в очереди"),
    "c6m": ("review_rotation", "Карточка 03 · Перенос очереди на другую основную модель"),
    "c6n": ("review_repair", "Карточка 03 · Совместное решение моделей как предложение исправления"),
    "c6o": ("review_stages", "Карточка 03 · Когда стоит запрашивать ещё три голоса"),
    "c7": ("genres", "Период, жанр, переводчик и темы"),
    "c7b": ("layout", "Признаки издания и метки каталога"),
    "c8": ("audit", "Близкие места и искусственные искажения"),
}


def fetch(work, selected):
    if "nllb" in selected:
        from ..nllb import pinned_model

        pinned_model(load_config(DEFAULT_CONFIG), work)
    for name, info in read_json(SOURCES)["public"].items():
        if not any(name.startswith(prefix) for prefix in selected):
            continue
        path = work / "cpu" / "sources" / name
        if not path.exists():
            print(f"Downloading {name}", flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            with (
                NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp,
                urlopen(info["url"], timeout=180) as response,
            ):
                copyfileobj(response, tmp)
                tmp.close()
                check(Path(tmp.name), info["sha256"]).replace(path)
        check(path, info["sha256"])


def measure(study, run):
    start = monotonic()
    report = run(study)
    # A missing or non-finite measurement must be handled explicitly by the study.
    json.dumps(report, allow_nan=False)
    write_json(study.out / "summary.json", report)
    manifest = {
        "params": study.params,
        "inputs": study.inputs,
        "metrics": study.metrics,
        "elapsed_seconds": monotonic() - start,
        "sources_sha256": file_sha256(SOURCES),
    }
    write_json(study.out / "measurement.json", manifest)
    print(json.dumps(study.metrics, ensure_ascii=False))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["fetch", *STUDIES])
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--sources", nargs="+", choices=["gita", "lex", "ner", "e5", "nllb"], default=["gita", "lex"]
    )
    parser.add_argument("--preview", action="store_true", help="Run without adding an MLflow record")
    args = parser.parse_args()
    if args.study == "fetch":
        fetch(args.work_dir, args.sources)
        return
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    study = Study(args.work_dir, args.study)
    module, title = STUDIES[args.study]
    run = import_module("." + module, __package__).run
    if args.preview:
        measure(study, run)
        return
    from tracking import tracked_run
    import mlflow

    label = args.study.upper()
    config = {**study.params, "study": label, "source_lock": file_sha256(SOURCES)}
    if args.study in {"c3c", "c3d"}:
        plan = "0007-cpu-routing"
    elif args.study in {"c4c", "c5"}:
        plan = "0008-cpu-controls"
    elif args.study == "c1b":
        plan = "0009-cpu-boundaries"
    elif args.study == "c1c":
        plan = "0010-cpu-unknown"
    elif args.study == "c5b":
        plan = "0011-cpu-voice"
    elif args.study == "c3e":
        plan = "0012-cpu-order"
    elif args.study == "c1d":
        plan = "0013-cpu-interaction"
    elif args.study in {"c3f", "c3g", "c4d"}:
        plan = "0014-cpu-transfer"
    elif args.study in {"c5f", "c5g", "c4f", "c4g", "c6d", "c6e"}:
        plan = "0019-card-extension"
    elif args.study in {"c4h", "c6f", "c5h", "c6g"}:
        plan = "0020-card-budgets"
    elif args.study in {"c4i", "c6h", "c5i"}:
        plan = "0022-card-improvements"
    elif args.study in {"c5j", "c4j", "c6i"}:
        plan = "0024-card-robustness"
    elif args.study in {"c4k", "c5k", "c6j"}:
        plan = "0026-card-tradeoffs"
    elif args.study in {"c4l"}:
        plan = "0027-card-tied-scores"
    elif args.study in {"c5l"}:
        plan = "0029-card-isolated-terms"
    elif args.study in {"c6k", "c5m"}:
        plan = "0031-card-transfer"
    elif args.study in {"c5n", "c6l"}:
        plan = "0033-card-bottlenecks"
    elif args.study in {"c4m", "c4n", "c4o", "c5o", "c5p", "c5q", "c5r", "c6m", "c6n", "c6o"}:
        plan = "0035-card-ten"
    elif args.study == "c5e":
        plan = "0017-card-short-input"
    elif args.study in {"c4e", "c5c", "c5d", "c6c"}:
        plan = "0015-research-cards"
    else:
        plan = "0006-cpu"
    with tracked_run(
        f"{label} · {title}",
        stage="cpu-" + args.study,
        config=config,
        rationale=f"[Гипотезы и сравнения](../decisions/{plan}.md) · [Сводка серии](../cpu/README.md)",
    ) as note:
        manifest = measure(study, run)
        mlflow.log_dict(manifest["params"], "parameters.json")
        mlflow.log_params(
            {
                k: v
                for k, v in study.params.items()
                if k not in config and isinstance(v, (int, float, str, bool))
            }
        )
        mlflow.log_artifact(str(SOURCES))
        mlflow.log_metrics({**study.metrics, "elapsed_seconds": manifest["elapsed_seconds"]})
        mlflow.log_artifacts(str(study.out), artifact_path="study")
        with note.open("a", encoding="utf-8") as file:
            file.write(
                "\n## Результат\n\n"
                + "\n\n".join(study.notes)
                + f"\n\n[Метод и ограничения](../cpu/{args.study}.md) · "
                f"[Агрегаты](../cpu/{args.study}.json)\n\n"
                "В MLflow параметры и контрольные суммы записаны в "
                "`study/measurement.json`, детальные результаты — в `study/`.\n"
            )
        print(f"Run ID {note.stem}", flush=True)


if __name__ == "__main__":
    main()
