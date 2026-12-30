# Translation experiments and figures

[Project overview](../README.md) · [Final report](../report/sanskrit-english.pdf) · [Reproduction guide](reproduction.md) · [Run history](../history/README.md)

The report covers the IndicTrans2 test, NLLB validation and paired experiments, direct translation, and retrieval with Qwen3 and Qwen4. Results below follow the evaluation sample used in each study. A BLEURT score is a learned similarity measure. A score of 0.50 does not mean that half the translations are correct.

[Training](#training-and-dictionary-experiments) · [Paired comparisons](#translation-quality-on-matched-passages) · [Replication](#replication-on-340-new-passages) · [Direct translation](#direct-translation-and-the-value-of-a-draft) · [Retrieval](#retrieval-and-source-copying) · [Evaluation](#how-we-evaluate-meaning)

## Main findings

**Changing the translator moved mean BLEURT-20 above 0.50.** Direct translation by the GPT-6-based Codex assistant reached **0.56863 on 400 passages** and **0.54933 on 340 other passages**. The NLLB-600M + LoRA E1 baseline scored 0.43437 and 0.42145 on the same passages. The weights of NLLB were unchanged. COMET rose and MetricX loss fell on both samples. [Full results](../history/cloud4-results.md) · [English results table](../history/cloud4-translation-results-en.tsv)

![NLLB and direct translation on two internal samples and a validation subset, with 97.5% intervals.](../history/figures/bleurt-threshold.png)

**Blocking repeated triples reduced loops in NLLB.** On 5,587 validation passages, preventing a repeated sequence of three model tokens raised chrF2 from 16.1037 to 22.1741. The number of outputs missing an end token fell from 1,583 to 13. The model weights were identical in both runs. [Matched decoding results](../history/decoding-results.tsv)

**Guidance improves term coverage. Sentence accuracy remains uncertain.** On 400 passages selected for ambiguous vocabulary, guided generation raised the number of matches with an identifiable reference sense from 81 to 150 out of 197. Of 72 newly matched cases, 13 scored worse on both COMET and MetricX. On 340 new passages, the dictionary result replicated. A masked AI review found no increase in the number of translations conveying at least one reference claim in a fixed sample of 85. [Replication](../history/cloud3-h3-reading.md) · [Guided generation study](../history/cloud2-results.md) · [Term filters](../history/cloud3-results.md)

![Blocking repeated triples raised validation chrF2 to 22.17. Guided generation matched 150 of 197 terms on a separate panel.](../history/figures/decoding-and-terms.png)

**Within NLLB, the strongest setting depends on the question.** On the same 340 new passages, guided generation with repeated token pairs blocked led the four main methods on BLEURT and COMET. Ordinary search with pair blocking had the lowest MetricX loss. Guidance with triple blocking matched the most reference senses. Neither primary comparison met both criteria. [Read the paired results](../history/cloud3-h3.md)

**Contrastive decoding preserved both copies in the Qwen3-4B pilot.** Greedy and all eight contrastive settings copied the same two Sanskrit passages out of 120. Contrastive generation took 44–61% longer. The stricter P3 setup had zero detected copies on 60 overlapping passages with greedy alone. [Results and token analysis](../history/contrastive/RESULTS-EN.md) · [Kaggle notebook](../notebooks/Contrastive-Decoding-Kaggle.ipynb)

## Models and data

| Model | Question | Evaluation |
|:--|:--|:--|
| [IndicTrans2 Distilled 200M](../notebooks/indictrans2-a0-a4.ipynb) | What happens when dictionary glosses are appended to the source during fine-tuning and inference? | A cleaned test split of 5,552 pairs, with 1,580 training and 1,000 validation pairs |
| [NLLB-200 Distilled 600M](../configs/baseline.toml) | How do sampling, decoding and the choice of word sense change the translation? | 5,587 validation pairs and separate controlled studies drawn from the training partition |
| [Codex assistant based on GPT-6](../history/decisions/0091-translation-threshold.md) | How much does a new translation change the result, and does an NLLB draft help? | 740 internal passages selected for vocabulary, 400 validation records and 480 passages in a separate randomized comparison |
| [Qwen3-4B with five SONAR examples](../history/contrastive/RESULTS-EN.md) | Does a language or source contrast reduce copying without lowering BLEURT or chrF2? | Original P2 holdout of 180 passages, plus 120 from reconstructed train, including the 60 used for the P3 check |
| [Qwen3-4B on the official test](../report/evidence/rag/p0-corpus.csv) | How do encoder, example count and metadata filters affect translation? | 100 test passages from 12 works |
| [Qwen3-4B and Qwen4-35B-A3B](../report/evidence/rag/p3-contrasts.csv) | How much does SONAR add, and what happens when we reuse its examples with another translator? | 300 matched test passages, 50 per genre |

The first two models use [LoRA adapters](https://arxiv.org/abs/2106.09685). The [IndicTrans2](https://arxiv.org/abs/2305.16307) notebook prepares its own split from [Mitrasaṃgraha](https://aclanthology.org/2026.wmt-main.27/). The [NLLB](https://arxiv.org/abs/2207.04672) pipeline pins the corpus and model revisions, audits 391,541 training pairs and converts the Sanskrit input to Devanagari (`san_Deva`). The output language is English (`eng_Latn`). We keep the 5,552-row NLLB test split out of method selection. The training pipelines differ in data preparation and training budget. We compare systems **within each study**. Codex received Sanskrit in IAST in an interactive session. A separate experiment supplied an English draft to half of the inputs.

## Direct translation and the value of a draft

We froze one English answer per Sanskrit input before joining the English references. H2.1 and H3 are samples from the training partition screened against known adapter exposures. The comparison uses the same guided NLLB setting with triple blocking on both. Fifteen work families occur in both samples. The separate validation subset uses greedy NLLB with triple blocking. The official test stayed closed in this study.

| Sample | Passages | NLLB BLEURT | Direct BLEURT | 97.5% interval, direct | Paired gain |
|:--|--:|--:|--:|:--|--:|
| H2.1 · target terms | 400 | 0.43437 | **0.56863** | [0.54207, 0.59321] | +0.13426 |
| H3 · target terms | 340 | 0.42145 | **0.54933** | [0.50606, 0.58599] | +0.12787 |
| V400 · validation subset | 400 | 0.42447 | **0.59706** | [0.56853, 0.62397] | +0.17259 |

All three neural metrics favoured direct translation for 367 of 400 passages in H2.1 and 297 of 340 in H3. **Transfer varied by work.** For the 40 H3 passages from the two families absent from H2.1, mean BLEURT rose from 0.35800 to 0.42534, below the target. Removing one long input and a technical header from V400 gave 0.59793. The table retains both.

![Paired changes on six metrics. Positive values favour direct translation, including the reduction in MetricX loss.](../history/figures/translation-six-metrics.png)

**Could selection alone reach 0.50?** We scored all 9,084 distinct passage-candidate pairs from the archived NLLB lists. Choosing the highest BLEURT score per passage **with the reference** gives an upper bound of 0.45582 on H2.1 (10 positions) and 0.45698 on H3 (20 positions). Both means fell short of 0.50. Selecting a different complete answer from those lists alone could not have reached the target. [Candidate analysis](../history/cloud4-results.md)

**Can NLLB handle some of the passages?** In a simulation, we kept the quarter of NLLB translations with the strongest agreement among five candidates and used direct translations for the rest. Mean BLEURT reached 0.53377 on H2.1 and 0.51948 on H3. The H3 interval crossed 0.50. Neither disagreement nor a rule trained on COMET and MetricX gains showed a consistent BLEURT advantage over random assignment at the same budget. [Selection experiment](../history/decisions/0093-selective-translation.md) · [Budget curves](../history/figures/translation-budget.png)

**Does showing a draft help?** In 240 matched pairs of other passages from H1.1 we randomly assigned one passage per pair to each condition. With a draft the assistant scored **0.53676**, compared with **0.54005** from Sanskrit alone. The between-condition difference was -0.00330 with a 97.5% interval of [-0.01835, +0.01295]. The interval permits both benefit and harm from showing a draft. [Design and results](../history/cloud4-draft.md) · [How to interpret 0.54005 (in Russian)](../history/cloud4-draft-explained.md)

**Does the gain depend on the passage?** We swapped English references within the same work family and Sanskrit lemma on 619 eligible passages. The direct translation advantage fell from +0.13223 to +0.00373 on H2.1 and from +0.12641 to +0.00117 on H3. This links the gain to agreement with the specific reference. [Reference control](../history/decisions/0094-matched-reference-control.md)

The assistant that generated the translations also reviewed a subset of claims. This review is exploratory. The model snapshot and its pretraining data are unavailable. We repeated BLEURT scoring on all 740 frozen translations, with a maximum absolute discrepancy of approximately 0.000012. Anonymous group totals support independent recalculation of the estimates. Independent Sanskrit readers are needed to judge full accuracy.

[Protocol](../history/decisions/0091-translation-threshold.md) · [All six metrics](../history/cloud4-translation-results-en.tsv) · [Reproduction guide](../history/cloud4-reproduce.md) · [Aggregate data](../history/cloud4-totals.json)

## Training and dictionary experiments

| Study | Intervention | chrF score ↑ | Interpretation |
|:--|:--|--:|:--|
| IndicTrans2 · test | No glossary | 15.1245 | Baseline with BLEU 0.8585 |
| IndicTrans2 · test | Up to eight Monier–Williams and Apte glosses | 6.1783 | BLEU also fell, to 0.2964 |
| NLLB · validation | Standard training | 15.9132 | Control at step 512 |
| NLLB · validation | Genre-specific length filtering | 16.1092 | +0.1960 at step 512 |
| NLLB · validation | Square-root genre sampling | 15.9725 | +0.0593 at step 512 |

The IndicTrans2 notebook reports chrF and the NLLB runs report chrF2. Each NLLB training run used 32,768 examples over 512 steps. Filtering reached its highest validation score at step 384 (16.1114). We froze that adapter, **E1**, for the decoding studies. [Training configuration](../configs/experiments.toml) · [Checkpoint results](../history/translation-results-en.tsv)

### Context and the identity of a work

We adapted two questions from historical Japanese research. Does local context beat the most frequent sense? Does knowing the book help? [Komiya et al. (2022)](https://aclanthology.org/2022.paclic-1.49/) · [Asada et al. (2023)](https://aclanthology.org/2023.paclic-1.20/)

On 344 Sanskrit occurrences with a single English dictionary label, the frequency rule matched 251 and a context classifier matched 265. One book accounted for 13 of the 14 additional matches. Adding the book ID improved internal classification by 284 matches in 14,041 cases, then lost one match on validation. In 205 of the 344 validation cases, none of eight existing translations contained the target sense. That motivated generating new candidates with lexical guidance. [Methods, controls and intervals](../history/context-transfer.md)

## Translation quality on matched passages

The table shows selected systems from the second round. Compare rows with the same letter. Panel A contains general passages. Panel B requires one occurrence of a target term in the source. Each panel represents 20 work families.

| Panel | NLLB + E1 decoding | chrF2 ↑ | BLEURT-20 ↑ | COMET-DA ↑ | MetricX-24 ↓ |
|:--|:--|--:|--:|--:|--:|
| A · 480 | Greedy | 14.6804 | 0.39197 | 0.43541 | 18.42096 |
| A · 480 | Block repeated token triples | **20.6702** | 0.39904 | **0.51599** | **17.52610** |
| A · 480 | Block triples in the previous 32 tokens | 19.9449 | **0.40290** | 0.50904 | 17.68575 |
| B · 400 | Ordinary beam search with context ranking | 22.7559 | 0.43272 | 0.55601 | 15.52652 |
| B · 400 | Guided generation with frequency ranking | 23.0845 | 0.43360 | 0.56004 | 15.57906 |
| B · 400 | Guided generation with context ranking | **23.1874** | **0.43437** | **0.56073** | **15.52287** |

**NLLB-200 Distilled 600M + LoRA E1 + Context-Aware Guided Generation** achieved the highest mean BLEURT-20 among the original five systems on panel B, **0.43437**. Compared with ordinary beam search using the same context rule, the difference was +0.00165 with a 97.5% interval of [−0.00175, +0.00478]. The interval includes both an improvement and a decline. The window in panel A illustrates a different trade-off. BLEURT improved while both primary metrics worsened.

[All six metrics](../history/cloud2-scores.tsv) · [Decoding intervals](../history/cloud2-h1-effects.tsv) · [Guidance intervals](../history/cloud2-h2-effects.tsv) · [Earlier replication data](../history/colab-scores.tsv)

<details>
<summary>BLEURT-20 results for the four original studies</summary>

| Study | Highest mean in that study | Paired passages | BLEURT-20 ↑ |
|:--|:--|--:|--:|
| H1 · Repetition constraints | Block repeated pairs of tokens | 479 | 0.40187 |
| H2 · Candidate selection | Vote among translations | 400 | 0.41738 |
| H1.1 · Repetition window | Block triples within 32 tokens | 480 | 0.40290 |
| H2.1 · Guided generation | Rank guided candidates by context | 400 | 0.43437 |

The four samples differ. The original repetition table uses the 479 passages scorable across all systems for BLEURT. COMET also covers 479 passages, with a different example excluded. Restricting that comparison to the two E1 settings makes all 480 passages available and yields 0.40211 for pair blocking.

**What moved the highest observed BLEURT score?** On the same 400 passages, an exploratory [negation classifier](../history/cloud3-h27.md) switched five translations. BLEURT moved from 0.4343705 to 0.4344024. The paired change was +0.0000319, with a 97.5% interval of [−0.0004376, +0.0005250]. Two glossary matches were lost. We retain the original guided system as the reference for replication.

</details>

## Replication on 340 new passages

We crossed two choices on new passages from 17 work families. The model could use ordinary beam search or lexical guidance, and it could block repeated pairs or triples of tokens. Each list held five candidates. The same context rule ranked them. We froze all four outputs before scoring against the English references.

| NLLB + E1 on 340 new passages | chrF2 ↑ | BLEURT-20 ↑ | COMET-DA ↑ | MetricX-24 ↓ | Glossary matches |
| :-- | --: | --: | --: | --: | --: |
| A3 · Ordinary, block triples | 21.8095 | 0.42077 | 0.55161 | 16.14284 | 74 / 160 |
| B3 · Guided, block triples | 22.2459 | 0.42145 | 0.55385 | 16.27482 | 123 / 160 |
| A2 · Ordinary, block pairs | 21.7087 | 0.42157 | 0.55862 | 15.94324 | 69 / 160 |
| B2 · Guided, block pairs | 21.7879 | 0.42518 | 0.56176 | 16.10402 | 118 / 160 |

**With guidance**, blocking token pairs instead of triples raised COMET by 0.00792 and BLEURT by 0.00372. The estimated reduction in MetricX loss was 0.17080, with a 97.5% interval of [−0.04131, +0.36823]. Adding guidance at fixed triple blocking increased chrF2 by 0.4363. Neither primary metric gave a clear improvement for that change.

**Without guidance**, pair blocking raised COMET by 0.00701 and reduced MetricX loss by 0.19960. Both original intervals excluded zero. This was a secondary comparison. A [sensitivity analysis](../history/cloud3-h3-sensitivity.md) across 28 tests found that only the COMET difference for this pair survived Holm correction. Most of the estimated gain was already present in the top beam output before reranking.

**Ranking the same candidates** by frequency gave a mean BLEURT of 0.42525 for B2, close to the context result of 0.42518. The paired interval for this difference included zero. These 340 passages differ from the earlier 400, so their scores cannot measure improvement over the earlier 0.43437.

![Changes in six translation metrics with uncertainty from resampling 17 work families.](../history/figures/paired-translation-quality.png)

[Paired comparisons](../history/cloud3-h3.md) · [Matched works and lemmas](../history/cloud3-h3-matched.md) · [Recompute the estimates](../history/cloud3-h3-reproduce.md)

### From an English term to a Sanskrit claim

| Question with triple blocking | Ordinary | Guided | What the comparison measures |
|:--|--:|--:|:--|
| Dictionary sense found | 74 / 160 | **123 / 160** | One identifiable reference sense |
| At least one claim recovered | 16 / 85 | 16 / 85 | Masked AI review against the English reference |
| Requested term recognizable | 46 / 77 | **58 / 77** | Source-based AI review |
| Specific relation recovered | 2 / 77 | 0 / 77 | The same review, requiring the right participants and relation |
| Relation available in the five candidates | 2 / 77 | 5 / 77 | Best possible outcome given the answer key |

The gain of 49 dictionary matches came mostly from the most frequent sense (47 of 49). Only one extra match separated context ranking from simple frequency ranking on the guided list. On the 85-passage review, three gains in recoverable claims were offset by three losses. The low counts for specific relations leave considerable uncertainty about differences between systems.

<details>
<summary>How many candidate lists contain the intended relation?</summary>

![AI review of four candidate lists on 77 passages. A recognizable term occurs in at least one candidate for 69 passages. A specific relation is recoverable on six passages.](../history/figures/candidate-coverage-transfer.png)

</details>

Of 62 source claims also supported by the English reference, **57 had no clear match in any of the four lists**. Even with the answer key a selector could recover only five of these claims. These missing claims motivated the [direct translation study](../history/cloud4-results.md). A separate review by a Sanskrit specialist remains open.

[Study protocol](../history/cloud3-methods.md) · [Lexical outcomes](../history/cloud3-h3-lexical.md) · [Reference review](../history/cloud3-h3-reading.md) · [Source claims](../history/cloud3-h3-relations.md) · [All candidates](../history/cloud3-h3-coverage.md)

<details>
<summary>Selection rules, negation and repeated decoding</summary>

A length check for distant repeats preserved most of the benefit of blocking repeated triples, but changed just 17 of 480 outputs. A selector based on word associations learned from 40,171 pairs in other works **performed worse on both primary metrics** relative to the strongest fixed policy on two panels of 480 passages each.

For ambiguous terms, limiting the size of an edit retained 114 reference matches out of 197. Scoring the surrounding words against the Sanskrit source retained 123. We therefore keep unrestricted guided generation as the lexical benchmark. These are exploratory analyses of previously evaluated outputs.

**Predicting negation was easier than preserving it.** For predicting an English negation, a classifier trained on separate books outperformed a rule based on the Sanskrit particle *na*. Yet on panel B, only 12 of 400 passages had two eligible translations that differed on this feature. Switching five of them moved BLEURT from 0.43437 to 0.43440 and reduced the number of term matches from 150 to 148. All six intervals included zero. [Classifier study](../history/cloud3-h27.md) · [Rule and random baselines](../history/cloud3-polarity-controls.md)

On the new sample, a classifier removed six excess negations. A simple rule based on the Sanskrit particle *na* selected exactly the same outputs. Protecting less frequent senses recovered one match and lost seven frequent ones. A second decoding pass triggered by repeated pairs would have revisited 214 of 340 ordinary translations and 227 of 340 guided translations. It showed no clear advantage over using pair blocking from the start. [Transferred rules](../history/cloud3-h3-transfer.md) · [Rare senses](../history/cloud3-h3-protect.md) · [Second pass](../history/cloud3-h3-repeats.md)

</details>

<details>
<summary>Earlier source-based checks of competing translations</summary>

Two AI-assisted checks started from the Sanskrit text. We recorded judgments before comparing them with the English references. These small reviews measure what a reader could recover under a specific rubric.

| Intervention | Automatic result | Check against the source |
|:--|:--|:--|
| [Block pairs instead of triples](../history/cloud3-h17.md) | COMET rose in 20 of 20 work families on an earlier 480-passage sample | At least one claim was identifiable in 11 vs. 12 of 97 readable pairs. Each system had 9 cases corroborated by the reference. |
| [Add lexical guidance](../history/cloud3-h28.md) | 72 newly matched terms and 3 lost matches on panel B | On 93 assessable prompts, term recognition rose from 63 to 79. Recovery of a specific relation rose from 4 to 5. The single gain was ambiguous. |

**The candidate list limits what a selector can recover.** In 72 source checks corroborated by the reference, the guided list contained a clear answer to the specific question four times. All four were selected. On the separate dictionary task, 12 of 14 missed opportunities involved less frequent senses. Protecting those senses in the first unprompted translation recovered three matches and lost eight common ones. [All candidates](../history/cloud3-h29.md) · [Rare-sense protection](../history/cloud3-h210.md)

[Results and uncertainty](../history/cloud3-results.md) · [All selection rules](../history/cloud3-translation-results-en.tsv) · [Paired design](../history/decisions/0072-selective-decoding.md)

</details>

## Retrieval and source copying

The original P2 study grouped passages by work and held out 30 examples in each of six genres. With five SONAR neighbours, all 180 queries produced a score. With ten neighbours, one Vedic query failed in each retrieval condition. The table keeps the fully observed five-example comparison.

| Prompt | Valid queries | Mean sentence chrF2 | Corpus chrF2 | Mean BLEURT-20 |
|---|---:|---:|---:|---:|
| No examples | 180/180 | 21.458 | 22.061 | 0.44317 |
| Five examples from any genre | 180/180 | 23.727 | 23.275 | 0.45640 |
| Five examples from the same genre | 180/180 | 24.669 | 24.421 | 0.46249 |

On the 29 paired Vedic queries at ten examples, the gain over zero examples was 6.55 points. The comparison with unrestricted retrieval isolates the genre filter. Its gain was 1.33 points with a 95% interval spanning zero. [All conditions](../report/evidence/original-p2-overall.tsv) · [Breakdown by genre](../report/evidence/original-p2-genre.tsv) · [Paired differences](../report/evidence/original-p2-visible-contrasts.tsv)

**The later decoding pilot used a different sample.** The original prepared CSV was unavailable. We rebuilt the public training split and checked the visible text excerpts, document and genre for 41 identifiers. We then selected 120 queries, restricted retrieval to other works and compared eight contrastive settings with greedy generation on the same inputs. None reduced copying. P3 used 60 of those queries with a changed prompt, script mask and retrieval pool. Greedy already had zero detected copies there.

[Conditions and runtime](../history/contrastive/RESULTS-EN.md) · [Probe of 74 generated positions](../history/contrastive/probe-margins.tsv) · [Retry results](../history/contrastive/retry-summary.tsv) · [Kaggle instructions](../sanskrit_mt/contrastive/README.md)

### Choosing examples and changing the translator

On the [first test sample](../report/evidence/rag/p0-corpus.csv), Qwen3 scored **25.34 corpus chrF2** without examples. Among the settings with complete coverage, unrestricted retrieval by SanskritGemma-256 gave the highest chrF2 with five examples (**31.41**) and the highest BLEU with ten (**10.10**). A classifier supplied a genre for 16 of 37 unlabelled passages. It did not improve the hybrid's corpus chrF2. This sample shares five passages with the SONAR study below.

For [SONAR](../report/evidence/rag/p3-means.csv), we matched the 300 inputs to the corresponding rows from the 600-query baseline. All three rows use the same test references.

| Translator and examples | Mean sentence chrF2 | Mean BLEURT-20 | Change in BLEURT-20 from the preceding row |
|---|---:|---:|---:|
| Qwen3-4B without examples | 24.06 | 0.45124 | — |
| Qwen3-4B with up to ten examples from all works | 31.66 | 0.50426 | +0.05302 |
| Qwen4-35B-A3B with the same prompts | 35.35 | 0.52014 | +0.01588 |

With whole works resampled, the 95% intervals are **[0.02549, 0.08391]** for retrieval and **[−0.00783, 0.03808]** for switching translators. The second estimate is less certain across works. The settings were chosen after inspecting the scores. Qwen4 was tested only with retrieval. [Report, pp. 24–27](../report/sanskrit-english.pdf#page=24) · [Paired scores](../report/evidence/rag/p3-paired.csv) · [Sensitivity to reference overlap](../history/sonar-qwen4/README.md)

## How we evaluate meaning

1. **Define the comparison.** We compare translation systems on identical inputs. The randomized draft study compares two different, length-matched passages within each pair. The translator and ranking rules receive no English reference. We attach references to frozen answers for scoring and for the separate analysis of the best possible choice within a list.
2. **Track more than one score.** [COMET-DA](https://huggingface.co/Unbabel/wmt22-comet-da) and [MetricX-24](https://huggingface.co/google/metricx-24-hybrid-large-v2p6) use the source, candidate and reference. The NLLB studies require both paired intervals to exclude zero in the favorable direction. H4 specifies an additional target for mean BLEURT-20 on each of two samples. [BLEURT-20](https://huggingface.co/lucadiliello/BLEURT-20) compares the English texts. [chrF](https://aclanthology.org/W15-3049/), chrF++ and BLEU measure overlap. MetricX reports a loss, so lower is better.
3. **Account for related passages.** The controlled studies resample whole work families together. We report paired 97.5% intervals from 10,000 bootstrap samples. We distinguish planned comparisons from exploratory analyses of previously scored outputs.
4. **Test the evaluators.** On 72 constructed contrasts with swapped participants and a change of voice, COMET preferred the correct paraphrase once and MetricX did so 65 times. These examples probe a specific failure mode. They cannot establish accuracy on naturally occurring Sanskrit. [Metric controls](../history/colab-controls.csv)

### Checks on natural translations

Removing the target expressions from both English texts reduced the estimated advantage of guidance on COMET by 0.00610 in 100 earlier passages and 0.00682 in 85 new passages with triple blocking. MetricX was also sensitive to this intervention. Removing words can disrupt grammar, so the change cannot be interpreted as a fraction of meaning preserved. [Earlier sample](../history/cloud3-h212.md) · [Replication](../history/cloud3-h3-ablation.md)

Across 697 distinct responses to 285 passages, only 26 passages had both a partially preserved claim and a response that lost it under a masked AI review. Giving each such passage equal weight, agreement with the reviewer was 79.5% for chrF++, 75.0% for COMET, 73.4% for chrF2, 70.5% for BLEU, 65.1% for MetricX and 54.8% for BLEURT. No metric showed a clear advantage over chrF2 here. All six metrics and the AI reviewer used the same reference. [Pairwise agreement and uncertainty](../history/cloud3-h3-judges.md)

**Would the same score increase appear on the wrong passage?** We held each English output fixed and substituted the other source and reference pairs from its work. On 340 new passages, blocking pairs with guidance raised COMET by 0.00792 on the correct pair and by 0.00769 on other pairs. The difference was +0.00023, with a 97.5% interval of [−0.00314, +0.00352]. The earlier greedy comparison had a positive difference of +0.00357 on 480 passages. The samples and search methods both changed. For these earlier changes to NLLB, the score gain alone gives little evidence of a closer match to the intended passage. [Greedy decoding](../history/cloud3-h18.md) · [Earlier guidance](../history/cloud3-h211.md) · [New paired comparison](../history/cloud3-h3-specificity.md)

We also studied [reference choice](../history/cards/01-translator-style.md), [semantic roles](../history/cards/02-semantic-roles.md) and [prioritization for expert review](../history/cards/03-expert-review.md). The [first 45 CPU checks](../history/cards/README.md) and [six follow-ups](../history/cards-transfer-summary.md) cover 51 runs. On controlled examples, adding case information improved the choice of action and direction from 329 to 375 of 432. Shortening natural passages to the event span left 33 of 46 directions correct, with three gains and three losses. Both tasks use predefined answers.

### Limits

The internal samples drawn from the training partition exclude known adapter exposures and near-duplicate sources under the recorded filters. They can still share works across rounds. A single English reference may omit valid readings. A glossary match is a lexical diagnostic. Some AI-assisted reviews used the English reference alone. Later reviews started from the Sanskrit source. Both lack independent Sanskrit expert labels. Claims about the fidelity of a complete passage therefore remain provisional.

## Data and method references

The [dataset release](https://huggingface.co/datasets/buddhist-nlp/mitrasamgraha-released-data-only) and [NLLB checkpoint](https://huggingface.co/facebook/nllb-200-distilled-600M) are identified by revision and checksum in the [baseline configuration](../configs/baseline.toml). The seven-row difference between the published training count and the pinned files is recorded there.

For the evaluation methods, see the papers on [COMET](https://aclanthology.org/2020.emnlp-main.213/), [MetricX-24](https://aclanthology.org/2024.wmt-1.35/) and [BLEURT](https://aclanthology.org/2020.acl-main.704/). The results on this page come from this repository's runs.
