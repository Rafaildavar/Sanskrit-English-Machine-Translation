"""Tables from the ten new studies. Rebuild public summaries without local model outputs."""

from ..config import PROJECT, file_sha256, read_json, read_jsonl
from .mixed_cases import panel, wording
from .roles import SYSTEMS
from .ten_results import HISTORY, csv_rows


def inputs():
    for r in panel():
        yield dict(
            event=r["id"],
            order=r["order"],
            early_object=r["early"],
            name_agent=r["direction"] == 0,
            verb=r["verb"],
            sanskrit=r["sa"],
            active=r["right"],
            swapped=r["wrong"],
            passive=wording(r["a"], r["b"], r["verb"], True),
            passive_swapped=wording(r["b"], r["a"], r["verb"], True),
        )


def limits(record):
    return dict(
        delta=record["delta"],
        low95=record["ci95"][0],
        high95=record["ci95"][1],
        low995=record["ci995"][0],
        high995=record["ci995"][1],
    )


def references(study):
    d = study("c4m")
    refs = []
    for sample in ("calibration", "evaluation", "matched"):
        r = d[sample]
        for j, k in enumerate(d["order"], 1):
            refs.append(dict(sample=sample, version=k, rank=j, n=r["n"], **r["by_version"][k], **r["rates"]))
    distances = []
    for step, s in study("c4n")["steps"].items():
        for policy, v in s["policies"].items():
            distances.append(
                dict(
                    step=step,
                    policy=policy,
                    decisions=s["decisions"],
                    n=s["n"],
                    **v,
                    **{("relative_minus_raw_" + k): x for k, x in limits(s["paired"]["i"]).items()},
                )
            )
    d = study("c4o")
    polar = []
    for k, r in d["balanced"].items():
        polar.append(
            dict(
                method=k,
                balanced=r,
                **{
                    f"{direction}_{field}": d[direction][field][k]
                    for direction in ("delete", "insert")
                    for field in ("errors", "rates")
                },
                n_insert=d["insert"]["n"],
                n_delete=d["delete"]["n"],
            )
        )
    return {"01-priority.csv": refs, "01-distance.csv": distances, "01-polarity.csv": polar}


def roles(study):
    scores = []
    for code in ("c5o", "c5p"):
        for system, sets in study(code)["systems"].items():
            for sample, z in sets.items():
                for method, value in z["correct"].items():
                    scores.append(
                        dict(
                            study=code,
                            system=system,
                            sample=sample,
                            method=method,
                            n=z["n"],
                            correct=value,
                            ties=z.get("ties", {}).get(method, ""),
                        )
                    )
    outputs = []
    for system, sets in study("c5q")["systems"].items():
        for sample, z in sets.items():
            for condition, item in (("original", z), ("reordered", z.get("after"))):
                if item:
                    outputs.append(
                        dict(
                            system=system,
                            sample=sample,
                            condition=condition,
                            **item["strict"],
                            **{k: v for k, v in item.items() if not isinstance(v, dict)},
                        )
                    )
    words = []
    d = study("c5r")
    for system, policies in d["systems"].items():
        for k, r in policies.items():
            words.append(
                dict(
                    system=system,
                    policy=k,
                    **r["coverage"],
                    active=r["all"]["active"],
                    preserved=r["all"]["strict"]["preserved"],
                    changed_words=r["changed_terms"],
                    possible_both=d["oracle"]["5"]["pairs"],
                    possible_terms=d["oracle"]["5"]["terms"],
                    **limits(r["paired"]["work"]),
                )
            )
    return {
        "02-mixed-inputs.csv": list(inputs()),
        "02-mixed-choice.csv": scores,
        "02-mixed-free.csv": outputs,
        "02-shortlist.csv": words,
    }


def expert(study):
    models = []
    for model, d in study("c6m")["models"].items():
        for sample in ("all", "common", "without"):
            r = d[sample]
            for budget, z in r["budgets"].items():
                paired = z.get("paired", {}).get("error")
                for k in ("ordinary", "priority", "split", "protected"):
                    models.append(
                        dict(
                            model=model,
                            sample=sample,
                            budget=budget,
                            method=k,
                            n=r["n"],
                            available_errors=r["errors"],
                            collisions=r["colliding"],
                            collision_errors=r["colliding_errors"],
                            **z[k],
                            protected_minus_ordinary=z["protected"]["error"] - z["ordinary"]["error"],
                            low95=paired["ci95"][0] if paired else "",
                            high95=paired["ci95"][1] if paired else "",
                        )
                    )
    edits = []
    for t, d in study("c6n")["thresholds"].items():
        for sample, row in {
            "all": d["all"],
            **d["by_type"],
            **{k: d[k] for k in ("overlaps", "full_votes", "with_majority")},
        }.items():
            edits.append(dict(threshold=t, sample=sample, **row))
    panels = []
    d = study("c6o")
    for budget, r in d["budgets"].items():
        for k in ("two", "staged", "five", "random"):
            z = r[k] if k != "random" else {field: x["mean"] for field, x in r["paired"]["random"].items()}
            panels.append(
                dict(
                    budget=budget,
                    policy=k,
                    queries=d["requested"].get(k, d["requested"]["staged"]),
                    empty_places=r["empty"],
                    **{field: z[field] for field in ("error", "partial", "offered_error", "omission")},
                    **{"staged_minus_two_" + f: v for f, v in limits(r["paired"]["two"]["error"]).items()},
                )
            )
    return {"03-primary.csv": models, "03-repairs.csv": edits, "03-panels.csv": panels}


def tables(study, flat):
    data = {"10-hypotheses.csv": list(csv_rows()), **references(study), **roles(study), **expert(study)}
    return {path: flat(rows) for path, rows in data.items()}


def decisions():
    """Publish numeric scores and classes for synthetic examples, without generated text."""
    from .mixed_reading import reviewed

    audit = reviewed()
    blank = dict(audit_sha256="", audit_label="", audit_strict="")
    manifest = read_json(HISTORY / "cpu" / "manifest.json")

    def original(code, stem):
        record = manifest[code]
        base = PROJECT / "history" / "mlflow" / "artifacts" / record["run_id"] / "artifacts" / "study"
        if file_sha256(base / "summary.json") != record["summary_sha256"]:
            raise ValueError("Unmatched score artifact")
        return read_jsonl(base / (stem + ".jsonl"))

    for s in SYSTEMS:
        active = original("c5o", s + "-active")
        passive = original("c5p", s + "-voice")
        output = original("c5q", s + "-free")
        for a, b, y, r in zip(active, passive, output, panel(), strict=True):
            if (
                any({k: x[k] for k in r} != r for x in (a, b, y))
                or not a["scores"] == b["active"] == y["scores"]
            ):
                raise ValueError("Unpaired source or likelihood")
            yield dict(
                event=r["id"],
                system=s,
                order=r["order"],
                early_object=r["early"],
                active_logp_correct=b["active"][0],
                active_logp_reversed=b["active"][2],
                passive_logp_correct=b["passive"][0],
                passive_logp_reversed=b["passive"][2],
                active=a["margins"]["active"],
                exchange=a["margins"]["exchange"],
                average=a["margins"]["average"],
                passive=b["margins"]["passive"],
                mixed=b["margins"]["mixed"],
                balanced=b["margins"]["balanced"],
                voice=y["voice"],
                strict=y["strict"],
                expanded=y["expanded"],
                proxy=y["proxy"],
                chrf2=y["sentence"],
                capped=y["capped"],
                unknown_tokens=y["unknown_tokens"],
                **audit.pop((s, r["id"]), blank),
            )
    if audit:
        raise ValueError("Unmatched supplementary reading")
