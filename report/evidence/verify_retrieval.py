"""Audit the P2 notebook summaries and training pilot with Python 3.9+.

These checks use the included aggregate outputs. They do not reconstruct
individual translations, model scores or paired bootstrap draws.
"""
import csv
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "contrastive"


def table(name, folder=RUN):
    with (folder / (name + ".tsv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def close(got, expected, tolerance=1e-10):
    if not isclose(got, expected, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{got} != {expected} (tolerance {tolerance})")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def original():
    overall = table("original-p2-overall", HERE)
    by_genre = table("original-p2-genre", HERE)
    pairs = table("original-p2-visible-contrasts", HERE)
    require(len(overall) == 6 and len(by_genre) == 36, "Missing P2 summaries")
    for run in overall:
        group = [r for r in by_genre if r["experiment"] == run["experiment"]
                 and r["k"] == run["k"]]
        n = int(run["n_valid"])
        require(len(group) == 6 and len({r["genre"] for r in group}) == 6,
                "Invalid genre coverage")
        require(n == sum(int(r["n_valid"]) for r in group), "Invalid query count")
        for r in group:
            missed = run["experiment"] != "E0" and run["k"] == "10" and r["genre"] == "vedic"
            require(int(r["n_queries"]) == 30 and int(r["n_valid"]) == 30 - int(missed),
                    "Unexpected incomplete cell")
        for metric, key in [("mean_BLEURT", "mean_BLEURT"),
                            ("mean_chrF", "mean_sentence_chrF")]:
            weighted = sum(int(r["n_valid"]) * float(r[metric]) for r in group) / n
            close(weighted, float(run[key]), 1.1e-6)  # Saved to six decimals.
    vedic = {r["comparison"]: r for r in pairs if r["k"] == "10"
             and r["genre"] == "vedic" and r["metric"] == "sentence_chrF"}
    for comparison, value in [("E2 - E0", 6.547383), ("E2 - E1", 1.334524)]:
        row = vedic[comparison]
        require(int(row["n_pairs"]) == 29, "Incomplete pairing")
        close(float(row["mean_paired_difference"]), value)
        require((float(row["ci95_lower"]) > 0) == (comparison == "E2 - E0"),
                "Check the Vedic contrast")
    print("Original holdout: counts, weighted genre means and Vedic contrasts verified.")


def pilots():
    setup = json.loads((RUN / "preflight.json").read_text(encoding="utf-8"))["panels"]
    require(setup["p2_120"]["n_queries_with_twin"] == 0, "P2 twin screen")
    require(setup["p3_60"]["n_queries_with_twin"] == 7, "P3 close matches")
    require(setup["p3_60"]["n_exact_source_top5"] == 3, "P3 exact matches")
    summaries = table("summary")
    by_genre = table("by-genre")
    for panel, n, copies, loops in [("p2_120", 120, 2, 6), ("p3_60", 60, 0, 0)]:
        rows = [r for r in summaries if r["panel"] == panel and r["stage"] == "first"]
        require(len(rows) == len({r["arm"] for r in rows}) == 9, "Expected nine arms")
        base = next(r for r in rows if r["arm"] == "greedy")
        accepted = []
        for row in rows:
            arm = row["arm"]
            group = [s for s in by_genre if s["panel"] == panel and s["arm"] == arm
                     and s["stage"] == "first"]
            require(len(group) == 6 and all(6 * int(g["n"]) == n for g in group),
                    f"{panel}, {arm}: unbalanced subgroups")
            for key in ("BLEURT", "chrF"):
                close(sum(float(g[key]) for g in group) / 6, float(row[key]))
            for key in ("copy_n", "non_english_n", "changed"):
                require(sum(int(g[key]) for g in group) == int(row[key]), key)
            require(int(row["copy_n"]) == copies, "Copy count changed")
            keep = (int(row["copy_n"]) < int(base["copy_n"])
                    and float(row["BLEURT"]) >= float(base["BLEURT"])
                    and float(row["chrF"]) >= float(base["chrF"]))
            if keep:
                accepted.append(arm)
        require(not accepted, "Unexpected passing contrast")
        review = [r for r in table("review-summary") if r["panel"] == panel
                  and r["stage"] == "first"]
        require(sum(int(r["loop_n"]) for r in review) == loops, "Loop count")
        require(sum(int(r["n"]) for r in review) == 9*n, "Audit denominator")
        print(f"{panel}: {copies}/{n} copies in every arm, 0/8 accepted, {loops} loops.")
    require(all(int(r["same_copy_text_n"]) == 2 for r in table("copy-audit")
                if r["panel"] == "p2_120"), "Copy identity changed")


def replay_and_retries():
    steps = table("probe-margins")
    require(len(steps) == 74, "Expected 74 pre-EOS positions")
    for row in steps:
        close(float(row["p"]) - float(row["p_next"]), float(row["gap"]), 1e-6)
        require(float(row["gap"]) > 0.7, "Gap below penalty ceiling")
    for name, count, minimum in [("copy_short_text", 21, .99828), ("copy_long", 53, .95573)]:
        gaps = [float(r["gap"]) for r in steps if r["case"] == name]
        require(len(gaps) == count, "Replay length")
        close(min(gaps), minimum, .000005)
    base, flagged, capped = table("retry-summary")
    cases = table("retry-cases")
    for row, m in [(flagged, 2), (capped, 3)]:
        changed = [c for c in cases if c["case"] != "limit" or m == 3]
        require(len(changed) == int(row["retry_n"]) == m, "Changed query count")
        for key in ("BLEURT", "chrF"):
            gain = sum(float(r["retry_" + key]) - float(r["first_" + key]) for r in changed)
            close(float(base[key]) + gain / 120, float(row[key]), 1e-7)
        seconds = sum(float(r["retry_seconds"]) for r in changed)
        close(float(base["sec_per_sentence"]) + seconds / 120, float(row["sec_per_sentence"]))
    print("All 74 margins and both retry policies verified.")


if __name__ == "__main__":
    original()
    pilots()
    replay_and_retries()
