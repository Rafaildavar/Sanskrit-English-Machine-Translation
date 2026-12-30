# Evaluating Sanskrit to English translation on a paired sample

The third round tests two changes to the same translator. Does a stricter repetition rule help when we guide generation with an English term? Can we reproduce the earlier benefit of a lexical prompt on new passages? This guide describes the comparison and how to interpret the released tables.

[Project](../README.md) · [Earlier scores](cloud2-scores.tsv) · [Study plan](decisions/0072-selective-decoding.md) · [Sample size](decisions/0073-panel-size.md) · [Evaluation checks](decisions/0076-quality-verification.md)

## Reading the system names

| Candidate list | Block repeated triples of model tokens | Block repeated pairs of model tokens |
|:--|:--|:--|
| Five ordinary beam outputs with context ranking | A3 | A2 |
| One ordinary output and up to four prompted outputs with context ranking | B3 | B2 |

A token may be part of a word. Once a sequence of the specified length has appeared, the decoder cannot complete that sequence again anywhere in the output. This can prevent loops and can also block a legitimate recurrence.

The two primary comparisons are **B2 against B3** and **B3 against A3**. The first changes the repetition constraint. The second changes which answers can be selected. To isolate the contribution of the context classifier, compare a context ranking with the corresponding `_freq` ranking of the **same five candidates**. In the new sample the two prediction rules predict different senses for 19 of 340 passages. The controls `first3` and `first2` return the top ordinary beam output with no further ranking.

## Sample construction

1. Start with the [pinned corpus](../configs/baseline.toml). Use eligible IAST records in the training partition with catalogued work identifiers. Keep sources with 50 to 185 characters in Devanagari, sufficient text for the overlap check and exactly one occurrence from the target glossary. Work families represented in validation are ineligible.
2. Exclude 37,157 distinct reconstructed training exposures across the E1 and E2 schedules, all 5,587 validation sources and 1,760 earlier study passages. Check similarity against those sources and within the new sample. Reject Jaccard similarity of 0.60 or more on sets of consecutive five-character strings after normalizing the source and retaining letters and combining marks.
3. For each family, use the work with the most otherwise eligible passages before filtering by glossary occurrence. Break ties by work identifier. Order families and passages by a stable hash using seed 42 and the round label. Screen up to 100 passages per family. Of 1,513 screened candidates, 33 overlapped the exclusion pool. Keep the first 20 eligible passages per family. The resulting 17 families contribute **340 distinct sources**. The official NLLB test split stays separate.
4. Freeze the sample and source predictions before attaching the references. Reserve five sources per family for qualitative review, independently of model output or scores. Keep the resulting 85 cases in the full 340-passage analysis.

The sample tests ambiguous vocabulary in these works. It does not estimate quality over an unrestricted corpus. Fifteen families also occurred in the preceding vocabulary study. [Matched comparison design](decisions/0086-matched-replication.md)

## Generation and selection

We hold the translator fixed at [NLLB-200 Distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) with the E1 LoRA adapter at step 384. The language codes are `san_Deva` and `eng_Latn`. The [runtime plan](decisions/0074-paired-runtime.md) fixes one device and FP16 decoding for the entire comparison. The [preceding notebook](../notebooks/H2.1-Guided.ipynb) illustrates the underlying guided search.

- **Predict a sense.** A dictionary supplies weak labels for 13,394 distinct source and lemma pairs. For the target lemma, exclude the target work family and all matching masked contexts. Replace the matched form in the case-folded Sanskrit passage with a marker. Fit a character TF–IDF vectorizer with n-grams of length 3 to 5 and minimum document frequency 2, followed by logistic regression with C = 1.0. Fall back to the most frequent label if fitting is impossible. The frequency comparison uses the same eligible examples.
- **Generate the ordinary list.** Use deterministic beam search of width five, length penalty 1.0 and a limit of 128 generated tokens. Keep the first translation as the starting point for the second list.
- **Generate the guided list.** For each of the two most frequent senses, take its first dictionary expression. Consider word starts in the first ordinary translation. Choose the admissible position with the highest log probability of the first token of the expression, breaking ties in favor of the earlier position. Keep the preceding prefix, append the expression and generate two continuations by beam search. The prompt counts toward the limit. If a valid prefix cannot be formed, retain the corresponding two ordinary alternatives.
- **Score each candidate again.** Average its conditional token log probabilities under the original translator, including the prompted part and any end token and excluding the target language tag. Add 0.50 if exactly one sense group is detectable in the answer and it is the predicted one. Return the first maximum. Both lists undergo the same selection rule.

Every passage therefore has 20 positions across four lists. Reused answers and identical strings count as positions, so 6,800 positions do not imply 6,800 distinct translations. The extra continuations also mean that the two list construction methods have different computation costs.

## Evaluation and uncertainty

| Quantity | Inputs | How to interpret an increase |
|:--|:--|:--|
| [COMET-DA](https://huggingface.co/Unbabel/wmt22-comet-da) | Sanskrit, candidate, English reference | Higher predicted quality |
| [MetricX-24](https://huggingface.co/google/metricx-24-hybrid-large-v2p6) | Sanskrit, candidate, English reference | Greater predicted loss |
| [BLEURT-20](https://huggingface.co/lucadiliello/BLEURT-20) | Candidate and reference in English | Higher predicted similarity to the reference |
| chrF2, chrF++, BLEU | Candidate and reference in English | More surface overlap under the respective metric |
| Glossary match | Single identifiable reference sense and the selected answer | The same sense group appeared more often |

Raw scores retain the metric's native scale. For an effect, subtract the control from the alternative and reverse the sign for MetricX. A positive effect then favors the alternative in every column. No scores are averaged across metrics. A full-passage conclusion cannot be inferred from a single term, a fluent output or the BLEURT score alone.

Use 10,000 paired bootstrap draws of entire work families with replacement, seed 42. Each draw gives both systems the same passages and weights. Recompute the three corpus metrics from summed counts. Compute neural metrics as means over passages. The 1.25th and 98.75th percentiles give the 97.5% interval. The headline rule requires a positive lower bound for **both** COMET and the reduction in MetricX loss for the same contrast. The remaining comparisons are secondary or diagnostic. An interval crossing zero leaves the direction uncertain.

For interaction, subtract the effect of tightening the rule without prompts from the same effect with prompts. We also omit each family in turn and report the range. Neither the number of passages nor the number of token positions equals the number of independent works.

## What the controls test

- [Numerical verification](decisions/0076-quality-verification.md) uses 32 previously scored cases per evaluator, eight from each of four earlier systems. The largest permitted absolute discrepancy is 0.001 for COMET and BLEURT, 0.01 for MetricX. This checks software agreement. We have no independent validation against professional Sanskrit judgments for this sample.
- [Within-work substitutions](decisions/0084-comet-specificity.md) ask if a higher COMET score is specific to the right source and reference. [Term removal](decisions/0085-term-ablation.md) asks how much the measured advantage changes when glossary expressions are removed from both English texts.
- [Source-first judgments](decisions/0081-term-relations.md) ask whether a specific relation survives beyond the target word. The separate English-reference review asks whether a reader can recover the main claim or part of it. Both use an AI reviewer with hidden system names. Neither represents professional annotation.

## Reuse and scope

The published summaries permit checks of reported means, directions, denominators and comparisons. A fresh run requires the private sample, the exact adapter, the sense inventory and the frozen selection and scoring code. The third-round release contains aggregate results and this protocol. The new execution scripts, per-passage translations, source texts, individual reviews and weights remain local. Instructions for [round one](two-studies.md) and [round two](cloud2-colab.md) cover the corresponding Colab notebooks.
