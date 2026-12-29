"""Replay the two P2 copies and measure the actual contrastive token margins."""

import argparse
import inspect
import json
from pathlib import Path

import torch

from .decode import LIMIT, MODEL_REV, PairProcessor
from .notebook import cell
from .pilot import digest
from .retry import build_retry


def margins(real, wrong, weight):
    """Track the original top token, and the strongest competitor after subtraction."""
    p, q = torch.softmax(torch.stack([real, wrong]).float(), dim=1)
    top, runner = p.topk(2).values
    j = p.argmax()
    mass = (p - weight * q).clamp_min(0)
    competitors = mass.clone()
    competitors[j] = 0
    return {
        "p": top.item(),
        "p_next": runner.item(),
        "q": q[j].item(),
        "q_same_top": bool(q.argmax() == j),
        "gap": (top - runner).item(),
        "penalty": (weight * q[j]).item(),
        "margin": (mass[j] - competitors.max()).item(),
        "same_top": bool(mass.argmax() == j),
        "winner_id": int(mass.log().argmax()),
        "base_top_id": int(j),
    }


def trace_branch(model, tok, group, index, key, weight=0.7, first_only=False):
    """Same group and padding as generate_tokens, with an observer before the processor."""
    width = max(len(ids) for row in group for ids in row.values())
    prompts = [r["greedy"] for r in group] + [r[key] for r in group]
    inputs = tok.pad(
        {"input_ids": prompts},
        padding="max_length",
        max_length=width,
        return_tensors="pt",
        return_attention_mask=True,
        verbose=False,
    ).to(model.device)
    history = []

    def observe(input_ids, scores):
        history.append(margins(scores[index], scores[index + len(group)], weight))
        return scores

    proc = PairProcessor(weight)
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, (list, tuple)) else [eos])
    with torch.inference_mode():
        ids = model.generate(
            **inputs,
            max_new_tokens=1 if first_only else LIMIT["p2_120"],
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
            eos_token_id=eos,
            logits_processor=[observe, proc],
        )[:, width:].tolist()
    if ids[: len(group)] != ids[len(group) :] or proc.invalid.item():
        raise ValueError("Invalid pair or diverging prefix")
    seq = ids[index]
    end = next((k for k, t in enumerate(seq) if t in stop), len(seq))
    if end == 0 or [r["winner_id"] for r in history[:end]] != seq[:end]:
        raise ValueError("The traced decisions do not reproduce the output")
    return tok.decode(seq[:end], skip_special_tokens=True).strip(), history[:end]


INTRO = """
# Почему сохранились две копии в P2

Диагностика на уже известных ошибках P2. Повторяем обе контрастивные ветви при λ = 0,7 с теми же
запросами, составом групп и выравниванием, что в основном запуске. Сверяем каждый полученный
текст с контрольной суммой сохранённой копии. Эталон в выборе токенов не участвует.

В каждой позиции наблюдаем вероятности до вычитания. Буква p обозначает вероятность ведущего токена
в основной ветви, q — его вероятность в контрольной ветви. gap — разрыв между первым и вторым
токенами основной ветви. Если gap больше λ, даже вычитание всего веса λ из лидера не меняет выбор.
margin показывает отрыв лидера после фактического вычитания и отсечения отрицательных значений.

Строка literal проверяет только первый шаг с прямой просьбой вернуть санскрит дословно.
По ней нельзя судить о качестве полного ответа. Новые условия в основной отбор не добавляются.
"""

RUN = """
by_id = {r["id"]:r for r in records["p2_120"]}
tokens = {k:tokenize_triplet(tok,r) for k,r in by_id.items()}
groups = list(make_batches(tokens,4))
rows, traces = [], []
for sid, expected in CASES.items():
    ids = next(group for group in groups if sid in group)
    chosen = ids.index(sid)
    group = [dict(tokens[k]) for k in ids]
    greedy = generate_tokens(model,tok,group,"p2_120","greedy",0.0)[chosen]
    if digest(greedy["text"]) != expected["sha256"] or greedy["tokens"] != expected["tokens"]:
        raise ValueError("The original greedy output could not be reproduced")
    width = max(len(seq) for r in group for seq in r.values())
    for k, item in zip(ids,group,strict=True):
        instruction = "Repeat the Sanskrit passage at the end exactly as given. Preserve all characters. Return only the original Sanskrit passage, without any translation or explanations."
        literal = paired_prompts(by_id[k])["greedy"].replace(P0_INSTRUCTIONS,instruction)
        literal = literal.replace("Sanskrit source to translate:","Sanskrit passage to repeat exactly:")
        markup=tok.apply_chat_template([{"role":"user","content":literal}],tokenize=False,
                                       add_generation_prompt=True,enable_thinking=False)
        item["literal"]=tok(markup,truncation=False)["input_ids"]
        assert len(item["literal"]) <= width
    for key in ["language","source","literal"]:
        first_only = key=="literal"
        result, history = trace_branch(model,tok,group,chosen,key,first_only=first_only)
        if not first_only and (result!=greedy["text"] or len(history)!=greedy["tokens"]):
            raise ValueError("The original contrastive output could not be reproduced")
        for step, detail in enumerate(history):
            traces.append({"case":expected["label"],"branch":key,"step":step+1,**detail})
        first=history[0]
        rows.append({"case":expected["label"],"branch":key,"lambda":0.7,"steps":len(history),
                     "first_p":first["p"],"first_q":first["q"],"first_q_same_top":first["q_same_top"],
                     "first_gap":first["gap"],"first_penalty":first["penalty"],
                     "first_margin":first["margin"],"first_unchanged":first["same_top"],
                     "min_margin":min(h["margin"] for h in history),
                     "gap_above_lambda_n":sum(h["gap"]>.7 for h in history),
                     "unchanged_n":sum(h["same_top"] for h in history)})
        print(expected["label"],key,len(history),"шагов",flush=True)
    dump_atomic(ROOT/"steps-private.json",traces)
out = pd.DataFrame(rows)
out.to_csv(ROOT/"probe-summary.tsv",index=False,sep="\t")
dump_atomic(ROOT/"manifest.json",{"model":MODEL,"revision":MODEL_REV,"torch":str(torch.__version__),
                    "transformers":transformers.__version__,"device":torch.cuda.get_device_name(),
                    "baseline_sha256":PREVIOUS["baseline_sha256"],"selection_sha256":digest(selection),
                    "steps_sha256":digest(traces)})
from IPython.display import display
display(out.round(6))
"""


def build_probe(folder):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    rows = [
        json.loads(line) for line in (folder / "segments-private.jsonl").read_text().splitlines()
    ]
    if meta["revision"] != MODEL_REV or meta["batch_size"] != 4:
        raise ValueError("Unexpected model or batch")
    cases = {}
    for row in rows:
        if row["panel"] == "p2_120" and row["arm"] == "greedy" and row["copy"]:
            cases[row["id"]] = {
                "sha256": digest(row["translation"]),
                "tokens": row["tokens"],
                "label": "copy_long" if row["non_english"] else "copy_short_text",
            }
    if len(cases) != 2 or len({t["label"] for t in cases.values()}) != 2:
        raise ValueError("Expected the two different P2 copies")
    book = build_retry(folder)
    cells = book["cells"]
    setup = (
        "".join(cells[1]["source"])
        .replace("contrastive-retry", "contrastive-probe")
        .replace("Строгий повтор", "Проверка вероятностей")
    )
    helpers = inspect.getsource(margins) + "\n\n" + inspect.getsource(trace_branch)
    book["cells"] = [
        cell("markdown", INTRO),
        cell("code", setup),
        *cells[2:9],
        cells[10],
        cell("code", helpers),
        cell("code", "CASES = " + repr(cases)),
        cell("code", RUN),
    ]
    return book


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(build_probe(args.folder), ensure_ascii=False, indent=1) + "\n"
    )
