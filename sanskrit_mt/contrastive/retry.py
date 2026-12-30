"""Build a narrow follow-up on the P2 failures, without uploading any output text."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .notebook import CHECK, INSTALL, SETUP, build, cell, frozen_cell, source
from .pilot import digest


def flag_groups(folder):
    """Freeze triggers using only observed output flags, before any new generation."""
    manifest = json.loads((folder / "manifest.json").read_text())
    bundle = json.loads((folder / "neighbors.json").read_text())
    inputs = json.loads((folder / "inputs-private.json").read_text())
    if (
        manifest["smoke"]
        or manifest["prepared_csv"]
        or digest(bundle) != manifest["selection_sha256"]
    ):
        raise ValueError("This audit expects a full run on the public train split")
    if digest(inputs) != manifest["input_sha256"]:
        raise ValueError("Different baseline inputs")
    frame = pd.DataFrame(
        json.loads(line) for line in (folder / "segments-private.jsonl").read_text().splitlines()
    )
    base = frame[(frame.panel == "p2_120") & (frame.arm == "greedy") & (frame.stage == "first")]
    if (
        len(base) != 120
        or len(set(base.id)) != 120
        or set(base.id) != {x["id"] for x in inputs["p2_120"]}
    ):
        raise ValueError("Expected one greedy response per P2 query")
    failed = list(base[base.bad].id)
    capped = list(base[base.capped & ~base.bad].id)
    selected = failed + capped
    if not failed or len(selected) == len(base):
        raise ValueError("No failures or no unaffected examples")
    fields = ["copy", "non_english", "empty", "capped", "BLEURT", "chrF", "seconds"]

    def totals(rows):
        return {key: float(rows[key].sum()) for key in fields}

    return {
        "baseline_sha256": manifest["generation_sha256"],
        "p2_inputs_sha256": digest(inputs["p2_120"]),
        "bad_ids": sorted(failed),
        "extra_cap_ids": sorted(capped),
        "original": totals(base),
        "keep_unflagged": totals(base[~base.bad]),
        "keep_unflagged_uncapped": totals(base[~base.bad & ~base.capped]),
    }


INTRO = """
# Строгий повтор для ошибок greedy

**Дополнительная проверка после основного пилота.** Берём P2 и исходные пять примеров SONAR.
Сначала проверяем повтор только после срабатывания флагов P3 у greedy. Отдельно проверяем
правило, которое также повторяет ответы, достигшие лимита в 256 токенов. Все остальные переводы
и их оценки остаются прежними. Загружать предыдущие тексты и эталоны не требуется.

Сохраняем исходную строку и тексты примеров P2 без очистки. В повторной попытке используем
строгий промпт P3, порядок примеров P3, запрет письменностей P3 и лимит 384 токена.
Берём второй ответ независимо от его качества. Никакого выбора между вариантами по эталону нет.

Результаты описывают несколько ошибок уже изученной выборки. Для вывода о применимости этого
правила нужна новая выборка. Время учитывает сохранённую стоимость исходного greedy и фактически
измеренную стоимость каждого повтора. Запуск на Kaggle с T4 и интернетом.
"""

LOAD_FROZEN = """
import base64, zlib
train_path = TEMP / "train.parquet"
get_parquet(train_path)
selection = json.loads(zlib.decompress(base64.b64decode(FROZEN)))
if digest(selection) != BUNDLE_HASH or selection["train_sha256"] != sha_file(train_path):
    raise ValueError("Frozen example IDs and training file must match the pilot")
query_rows, lookup = select_panels(read_train(train_path))["p2_120"]
records = {"p2_120": build_records("p2_120", query_rows, lookup, selection["panels"]["p2_120"])}
if digest(records["p2_120"]) != PREVIOUS["p2_inputs_sha256"]:
    raise ValueError("P2 inputs have changed")
refs = {("p2_120",x.sentence_id): x.target_text for x in query_rows.itertuples()}
del query_rows, lookup
gc.collect()
print("Сверены 120 запросов и по пять исходных примеров на каждый.")
"""

GENERATE = """
selected = set(PREVIOUS["bad_ids"] + PREVIOUS["extra_cap_ids"])
inputs = {x["id"]: x for x in records["p2_120"] if x["id"] in selected}
if set(inputs) != selected:
    raise ValueError("Frozen trigger does not belong to P2")
banned = forbidden_ids(tok, model.device)
def strict_ids(sid, tokenizer):
    # A single positive prompt, without extra left padding or a contrast branch.
    rec = dict(inputs[sid], panel="p3_60")
    tokenized = tokenize_triplet(tokenizer, rec, retry=True)
    return [{"greedy":tokenized["greedy"]}]
first = strict_ids(sorted(selected)[0], tok)
_ = generate_tokens(model, tok, first, "p3_60", "greedy", 0.0, banned, limit=12)
retry_items = []
for sid in sorted(selected):
    out = generate_tokens(model, tok, strict_ids(sid, tok), "p3_60", "greedy", 0.0, banned)[0]
    flags = output_flags(inputs[sid]["source"], out["text"])
    retry_items.append({"id":sid,"source":inputs[sid]["source"],"translation":out["text"],
                        "seconds":out["seconds"],"tokens":out["tokens"],"capped":out["capped"],**flags})
    dump_atomic(ROOT/"attempts-private.json",retry_items)
    print("Готово",len(retry_items),"из",len(selected),flush=True)
del model, tok
gc.collect()
torch.cuda.empty_cache()
"""

SCORE = """
import pandas as pd
retry_frame = pd.DataFrame(retry_items)
retry_frame["reference"] = [refs["p2_120",sid] for sid in retry_frame.id]
retry_frame["chrF"] = [CHRF_SENT.sentence_score(x.translation,[x.reference]).score
                       for x in retry_frame.itertuples()]
BLEURT_REV = "cebe7e6f996b40910cfaa520a63db47807e3bf5c"
subprocess.run([sys.executable,"-m","pip","install","-q","tf-slim",
                "git+https://github.com/google-research/bleurt.git@"+BLEURT_REV],check=True)
scorer = get_scorer(TEMP,retry_frame)
scored = add_bleurt(retry_frame,scorer,TEMP/"checkpoints")
scored.to_json(ROOT/"scored-private.jsonl",orient="records",lines=True,force_ascii=False,double_precision=15)
meta = {"base_generation_sha256":PREVIOUS["baseline_sha256"],"model":MODEL,
        "revision":MODEL_REV,"selection_sha256":digest(selection),
        "device":torch.cuda.get_device_name(),"torch":str(torch.__version__),
        "transformers":transformers.__version__,"attempts_sha256":digest(retry_items),
        "bleurt_rev":BLEURT_REV,"bleurt_scorer":type(scorer).__name__}
dump_atomic(ROOT/"manifest.json",meta)
"""

REPORT = """
from IPython.display import display
policies = [
    ("greedy", "original", []),
    ("retry_flagged", "keep_unflagged", PREVIOUS["bad_ids"]),
    ("retry_flagged_or_capped", "keep_unflagged_uncapped", sorted(selected)),
]
summary = []
base = PREVIOUS["original"]
for name, key, trigger in policies:
    fresh = scored[scored.id.isin(trigger)]
    assert len(fresh) == len(trigger)
    totals = {f:v + float(fresh[f].sum()) for f,v in PREVIOUS[key].items()}
    row = {"policy":name,"n":120, "retry_n":len(trigger)}
    for f in ("copy","non_english","empty","capped"):
        row[f+"_n"] = int(totals[f])
    for f in ("BLEURT","chrF"):
        row[f] = totals[f] / row["n"]
        row["delta_"+f] = (totals[f] - base[f]) / row["n"]
    row["sec_per_sentence"] = (base["seconds"] + fresh.seconds.sum()) / row["n"]
    row["keep_copy"] = keep_rule(row["copy_n"]-base["copy"],row["delta_BLEURT"],row["delta_chrF"])
    summary.append(row)
summary = pd.DataFrame(summary)
summary.to_csv(ROOT/"retry-summary.tsv",sep="\\t",index=False)
display(summary.round(6))
print("Агрегаты для обсуждения",ROOT/"retry-summary.tsv")
"""


def build_retry(folder):
    folder = Path(folder)
    baseline = flag_groups(folder)
    book = build(folder / "neighbors.json")

    def code(text):
        return cell("code", text)

    setup = (
        SETUP[: SETUP.index("# SMOKE=")]
        + SETUP[SETUP.index("WORK = Path(") : SETUP.index("if not PANELS")]
    )
    setup = setup.replace(
        'ROOT = WORK / ("contrastive-smoke" if SMOKE else "contrastive-pilot")',
        'ROOT = WORK / "contrastive-retry"',
    )
    setup += 'print("Строгий повтор", ROOT)'
    frozen = code(frozen_cell(folder / "neighbors.json"))
    frozen["metadata"] = {"jupyter": {"source_hidden": True}, "tags": ["hide-input"]}
    model = (
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
        + CHECK[CHECK.index("tok = AutoTokenizer") :]
    )
    book["cells"] = [
        cell("markdown", INTRO),
        code(setup),
        code(INSTALL),
        code(source("pilot")),
        frozen,
        code("PREVIOUS = " + repr(baseline)),
        code(source("prompts")),
        code(LOAD_FROZEN),
        code(source("decode")),
        cell("markdown", "## Одна новая попытка по зафиксированному списку ошибок"),
        code(model),
        code(GENERATE),
        cell("markdown", "## Оценка обоих правил на тех же 120 запросах"),
        code(source("evaluate")),
        code(SCORE),
        code(REPORT),
    ]
    return book


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Unpacked contrastive-pilot-audit-private.zip")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(build_retry(args.folder), ensure_ascii=False, indent=1) + "\n"
    )
