# Numerical evidence for Sanskrit–English Machine Translation

The paper is self-contained. This directory provides optional audit material. No file in this directory is read during typesetting. All data files use UTF-8. Files ending in `.tsv` use tabs. Both decimal points and the punctuation of the original project notes are preserved.

## Sources and scope

The NLLB and training pilot snapshot is [d3e0901](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/tree/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/history). Files copied from its history directory retain the original names. The following map also describes the material collected from the team's notebooks.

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
| `rag/p0-corpus.csv`, `rag/classifier.csv` | [Yulia Vasilyeva’s exports](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/tree/652d0520ffc782b375dd58026d354a4592a0f72c/julia_results) for the 100-query study and the auxiliary genre classifier. The 23 score rows include restricted subsets. |
| `rag/p3-paired.csv`, `rag/p3-means.csv` | The [P3 notebook](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/652d0520ffc782b375dd58026d354a4592a0f72c/julia_results/notebooks/p3-exp-new-k.ipynb) and [Qwen4 comparison](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/tree/7b2febddd41ade81069072229c07b1bc215b8f40/history/sonar-qwen4) share 300 test IDs. One row per ID gives the scores for all eight conditions. No prompt or translation text is needed for these checks. |
| `rag/p3-contrasts.csv`, `rag/provenance.json` | Differences, win counts, intervals and leave-one-work-out ranges. The manifest identifies input files, SHA-256 digests, denominators and diagnostics. |

## Offline checks

Run the following commands from this directory. Use Python 3.12 with NumPy. The P2 and P3 pilot check also runs with the standard library alone. Run without Python's optimization flag because the project routines use assertions.

```sh
python3 verify_cloud3_h3.py
python3 verify_cloud4.py
python3 verify_retrieval.py
python3 verify_rag.py
```

The first two routines are adapted from [the H3 procedure](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/history/cloud3-h3-reproduce.md) and [the H4 procedure](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/d3e0901045f34e58ee015e4a4bcfe10c3f7e5723/history/cloud4-reproduce.md). Paths are relative to the script. The H3 and H4 checks use 10,000 paired cluster draws with seed 42. The order of groups matters. For corpus metrics they pool counts before computing the score.

The retrieval script checks the displayed overall P2 means against the six genre summaries using valid-row weights. It checks the training pilot's counts and decision, the 74 pre-EOS probability margins and the changes in quality and runtime from retrying two or three outputs. The original notebook numbers are stored at display precision. Per-query bootstrap draws, unreported notebook rows, individual translations and expert judgments cannot be recovered from aggregate tables.

The 60 training pilot P3 identifiers are a subset of the 120 P2 pilot identifiers. The P3 first and final rows agree because there were no retries. These are repeated measurements on the same passages. The original 180-query P2 work holdout used different preparation and sampling.

## Official test subsets in Section 6.4

**P0 on 100 test IDs.** T01 is the baseline. Each ID, translation and score appeared twice. T10, T11, T12, T14 and E4 use LaBSE with unrestricted, strict genre, genre with fallback, period and hybrid retrieval, respectively. S1, S2 and S3 use SanskritGemma with unrestricted, hybrid and period retrieval. S4a adds predicted genres for high-confidence unknowns. S4b reroutes selected religious passages and is compared with S1 on those 18 passages. The main table uses only runs with all 100 IDs scored. Both T11 runs scored 63 passages. T10 with 30 examples scored 98. Empty BLEURT fields mean that the input file supplied no such scores. The [T13 notebook](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/blob/652d0520ffc782b375dd58026d354a4592a0f72c/julia_results/notebooks/E2_2_genre_threshold_unknown_fallback.ipynb) contains saved T12 outputs, so it supplies no independent score for the threshold rule.

The ten BLEU counts are the two lengths, four matching counts and four candidate totals. The eighteen chrF2 counts are the hypothesis, reference and matching character counts at orders 1 through 6. They reproduce pooled SacreBLEU scores. The classifier file reports accuracy on 3,500 labelled test examples, a separate task.

**P3 on 300 test IDs.** E0 has no examples. We matched it to the 300 inputs using the source, reference and ID. E1 excludes the query work, E2 adds a genre restriction and E1S allows all works. The suffix gives the requested number of examples. E2S has inference progress but no archived score table. Q4 uses the actual E1S prompts for ten requested examples. The first Q4 response is scored even when flagged as commentary. Five P3 IDs also occur in P0. Keep the samples separate.

For the literal check we lowercased the reference and each included English example and stripped the outer whitespace of the reference. For the additional check we applied Unicode NFC and case folding, keeping alphanumeric characters and combining marks. Both checks search for the full reference within a single example. The 14 normalized matches include all nine literal matches. The subset comparisons reuse the saved scores.

For each contrast we subtract the baseline from the comparison before rounding. We reset the NumPy random generator to seed 42 for 1,000 resamples of passage pairs and separately for 10,000 resamples of works. Each selected work contributes all its passages with multiplicity. Intervals use the 2.5th and 97.5th percentiles. A single work has no between-work interval. These exploratory intervals are unadjusted for multiple comparisons.
