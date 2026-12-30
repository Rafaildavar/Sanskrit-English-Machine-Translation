# Numerical evidence for Sanskrit–English Machine Translation

The paper is self-contained. This directory provides optional audit material. No file in this directory is read during typesetting. All data files use UTF-8. Files ending in `.tsv` use tabs. Both decimal points and the punctuation of the original project notes are preserved.

## Sources and scope

The main research snapshot is [d3e0901](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/tree/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/history). Files copied from its history directory retain the original names. The following map also describes the material collected from the team's notebooks.

| Location | Source and interpretation |
|---|---|
| `adapters/indictrans2-test.tsv` | Saved A0/A4 comparison from the [IndicTrans2 notebook](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/379d1b80acb6dbf98e5ad5fc1e0253b337665f5f/notebooks/indictrans2-a0-a4.ipynb), cell index 35. A console-style summary and a table can differ in rounding. |
| `adapters/translation-results-en.tsv` and `decoding-results.tsv` | NLLB validation summaries. These two files are text pairs without header rows. |
| `adapters/colab-*` and `adapters/cloud2-*` | First and second rounds. Use the per-metric denominators when available. MetricX reports loss. A positive improvement column reverses its direction. |
| `adapters/cloud3-*` | Exploratory comparisons, four main H3 systems and diagnostic selectors. The reading JSON is a subset of the original aggregate report. C, P and L mean full claim, partial claim and loss. A question mark denotes an unclear judgment. |
| `adapters/checks.csv` and `adapters/cards-transfer-summary.tsv` | Local register of 70 checks with tracking IDs removed, and the six transfer checks. Descriptions are in Russian. Do not add these overlapping counts. |
| `cloud3-h3*.json` | Sufficient statistics for 17 families and the matching results for H3. |
| `cloud4-*.json` and `cloud4-translation-results-en.tsv` | H4, the draft study, the candidate bound and related controls. Only the two lexical samples have the same baseline procedure. |
| `original-p2-overall.tsv` and `original-p2-genre.tsv` | Saved output tables from the supplied `p2-exp.ipynb` at zero-based cell 38. The E0 row is displayed twice, once per value of k. |
| `original-p2-visible-contrasts.tsv` | Ten visible rows in the abbreviated 72-row display in cell 42, including the reported Vedic comparisons. The remaining contrasts were not supplied in that display. |
| `contrastive/` | Separate train-only pilot. `manifest.json` fixes model, software and decoding settings. `preflight.json` records retrieval checks. `summary.tsv`, `by-genre.tsv`, `paired.tsv` and `matched-greedy.tsv` cover the main scores. The probe, retry, sensitivity and review tables are follow-ups. |

## Offline checks

Run the following commands from this directory. The first two need Python and NumPy. The last uses only the standard library. Run without Python's optimization flag because the project routines use assertions.

```sh
python3 verify_cloud3_h3.py
python3 verify_cloud4.py
python3 verify_retrieval.py
```

The first two routines are adapted from [the H3 procedure](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/history/cloud3-h3-reproduce.md) and [the H4 procedure](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/history/cloud4-reproduce.md). Paths are relative to the script. The H3 and H4 checks use 10,000 paired cluster draws with seed 42. The order of groups matters. For corpus metrics they pool counts before computing the score.

The retrieval script checks the displayed overall P2 means against the six genre summaries using valid-row weights. It checks the training pilot's counts and decision, the 74 pre-EOS probability margins and the changes in quality and runtime from retrying two or three outputs. The original notebook numbers are stored at display precision. Per-query bootstrap draws, unreported notebook rows, individual translations and expert judgments cannot be recovered from aggregate tables.

The 60 P3 identifiers are a subset of the 120 P2 pilot identifiers. The P3 first and final rows agree because there were no retries. These are repeated measurements on the same passages. The original 180-query P2 work holdout used different preparation and sampling.
