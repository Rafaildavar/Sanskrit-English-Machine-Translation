"""Card 02, C5m. Test training-only co-occurrence for replacing role placeholders."""

from ..config import PROJECT
from .isolated_roles import LABELS as ISOLATED, RENDERED, PRIOR, assess, coverage
from .roles import SYSTEMS
from .term_counts import POLICIES, prepare

LABELS = PROJECT / "configs/cpu-role-counts-ai.tsv"


def run(study):
    study.params.update(
        draws=5000,
        readout="masked AI, uncertain to unclear",
        primary="e1 dice",
        policies=POLICIES,
        prior="c5i canonical + eligible train word counts",
        fallback="c5e observed",
        minimum=3,
        alternative=10,
    )
    prepared, sizes = prepare(study)
    events, raw, _ = prepared
    result = assess(study, prepared, POLICIES, LABELS, (*PRIOR, RENDERED, ISOLATED))
    result["training"] = sizes
    result["coverage"] = {}
    for k in POLICIES:
        by_model = [
            coverage([r for r in raw if r["system"] == s and r["policy"] == k], events) for s in SYSTEMS
        ]
        if any(v != by_model[0] for v in by_model):
            raise ValueError("A trained dictionary cannot vary by downstream system")
        result["coverage"][k] = by_model[0]
    for s, methods in result["systems"].items():
        core = methods["dice"]["all"]
        outside = methods["other_works"]["all"]
        kept = core["strict"]["preserved"]
        restricted = outside["strict"]["preserved"]
        study.log(
            {
                s + "_preserved": kept,
                s + "_active": core["active"],
                s + "_outside": restricted,
                s + "_short_chrf": core["chrf2"]["prediction"],
            },
            f"{s.upper()}, 46 событий. Частотный словарь и шаблон одновременно доступны для {core['active']} фраз. "
            f"Строгий счёт ИИ при подстановке {kept}, в исходном переводе {core['baseline_strict']['preserved']}, "
            f"без произведений событий в словаре {restricted}.",
        )
    study.metrics.update(
        train_rows=sizes["rows"], other_rows=sizes["other_works"], exact=result["coverage"]["dice"]["exact"]
    )
    return result
