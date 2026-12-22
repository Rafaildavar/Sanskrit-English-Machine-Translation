"""Card 01, C4l. Move third requests past double exact ties without using held scores."""

import numpy as np

from ..config import file_sha256, read_jsonl
from .common import SEED, interval
from .reference_budget import percent
from .reference_stages import Comparison, machines, spend, verses
from .reference_transfer import STEPS


class TieControl(Comparison):
    def __init__(self, rows):
        rows = list(rows)
        super().__init__(rows)
        a, b, c = np.array(rows).T[2:5]
        self.zero = (a == 0) & (b == 0)
        self.nonzero_third = c != 0
        # Keep cancelling, nonzero gaps at their original priority.
        self.guarded = np.where(self.zero, self.second.max() + 1, self.second)

    def changes(self, copies, *, details=False):
        second, third = self.requests(copies, "staged")
        flat, _ = self.requests(copies, "flat")
        shifted = spend(self.guarded, second, copies.sum() / 20)
        valid = copies @ self.valid
        if not valid or not np.isclose(shifted.sum(), third.sum()) or np.any(shifted > second):
            raise ValueError("Check count and budget after tie handling")
        moved = (shifted - third) @ self.diff3
        vs_flat = (second - flat) @ self.diff2 + shifted @ self.diff3
        if not details:
            return np.array([moved, vs_flat]) / valid

        def effects(mass):
            return dict(
                requests=float(mass.sum()),
                no_control=float(mass @ (1 - self.valid)),
                fixed=float(mass @ np.maximum(-self.diff3, 0)),
                introduced=float(mass @ np.maximum(self.diff3, 0)),
            )

        at_zero = third * self.zero
        old = self.report()
        rec = old["policies"]["staged"]
        return dict(
            n=int(valid),
            decisions=int(copies.sum()),
            extra=rec["spent"],
            third=rec["third"],
            no_control_before=rec["target_tie_cost"],
            no_control_after=float((second + shifted) @ (1 - self.valid)),
            double_zero=dict(
                decisions=int(self.zero.sum()),
                second=float(second @ self.zero),
                third_nonzero=float(at_zero @ self.nonzero_third),
                **effects(at_zero),
            ),
            deferred=effects(np.maximum(0, third - shifted)),
            promoted=effects(np.maximum(0, shifted - third)),
            flat=old["policies"]["flat"]["rate"],
            before=rec["rate"],
            after=float((rec["errors"] + moved) / valid),
        )

    def test_change(self, draws=5000):
        copies = np.ones_like(self.valid)
        report = self.changes(copies, details=True)
        report["paired"] = {}
        obs = self.changes(copies)
        for key, labels in self.labels.items():
            groups, idx = np.unique(labels, return_inverse=True)
            rng = np.random.default_rng(SEED)
            samples = rng.multinomial(len(groups), [1 / len(groups)] * len(groups), size=draws)
            lo, hi = interval([self.changes(row[idx].astype(float)) for row in samples])
            report["paired"][key] = dict(
                clusters=len(groups),
                draws=draws,
                **{
                    k: dict(delta=float(obs[i]), ci95=[lo[i], hi[i]])
                    for i, k in enumerate(("vs_staged", "vs_flat"))
                },
            )
        return report


def run(study):
    def source(code, name):
        f = study.base / code / (name + ".jsonl")
        study.inputs[code + "-" + name] = file_sha256(f)
        return read_jsonl(f)

    study.params.update(
        steps=STEPS,
        primary=384,
        rule="defer iff first and second gaps both zero",
        second=0.2,
        third=0.05,
        draws=5000,
        metric="chrF2",
    )
    out = {"verses": {}, "steps": {}}
    for metric in ("chrf", "chrfpp"):
        trial = TieControl(verses(source("c4i", "contrasts"), metric))
        out["verses"][metric] = trial.changes(np.ones_like(trial.valid), details=True)
    for step in STEPS:
        trial = TieControl(machines(source("c4g", f"gaps-{step}")))
        result = trial.test_change()
        out["steps"][str(step)] = result
        study.log(
            {f"step{step}_{k}": result[k] for k in ("before", "after", "flat")},
            f"Шаг {step}, две контрольные версии. При равном расходе расхождение после двухэтапного выбора "
            f"{percent(result['before'])}, при отсрочке двух нулевых оценок {percent(result['after'])}, "
            f"при проверке только вторым эталоном четверти сравнений {percent(result['flat'])}.",
        )
    return out
