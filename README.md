# Sanskrit–English Machine Translation

**Rafail Davar and Yulia Vasilyeva** · NLP course project

[**Read the final report (PDF)**](report/sanskrit-english.pdf) · [Download the Overleaf ZIP](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/raw/refs/heads/main/report/overleaf.zip) · [LaTeX source](report/main.tex) · [Notebooks](notebooks/README.md) · [Результаты на русском](history/results.md)

A Sanskrit speaker accepts a leaf, a flower, fruit or water offered with devotion. Our NLLB translation begins *“Let me give you a letter…”* Blocking repetitions lets the model finish the sentence in 35 tokens and raises sentence chrF2 from 12.13 to 41.06. It still translates *patram* as *letter* and makes the speaker the giver. [Table 6](report/sanskrit-english.pdf#page=10) shows both translations.

We study when training, decoding, lexical guidance and retrieval help preserve the meaning of a passage in [Mitrasaṃgraha](https://aclanthology.org/2026.wmt-main.27/). We check automatic scores alongside the English terms and the actions, participants and relations that survive translation.

## How much did retrieval and the translator each add?

[Section 6.4](report/sanskrit-english.pdf#page=24) compares LaBSE and SanskritGemma on 100 test passages, then separates two changes on a second sample of 300 passages. With Qwen3-4B, adding SONAR examples raised mean BLEURT-20 from **0.45124 to 0.50426**. With the same prompts, Qwen4-35B-A3B reached **0.52014**. The first gain held in all 12 works. The second held in ten, and its 95% interval includes zero when resampling works.

The full English reference appeared in a retrieved example on nine passages. Ignoring punctuation and spacing raised that count to 14. On the other 286 passages, mean BLEURT-20 rose by **0.03733** with retrieval and by **0.02481** with the change of translator. [Paired comparisons](report/evidence/rag/p3-contrasts.csv) · [Original retrieval studies](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/tree/652d0520ffc782b375dd58026d354a4592a0f72c/julia_results)

[Analysis and figure](history/sonar-qwen4/README.md) · [Paired scores](history/sonar-qwen4/paired_scores.csv) · [Notebook](notebooks/SONAR-Qwen4.ipynb) · [Reproduce the run](scripts/sonar_api/README.md)

## Results

Compare the two conditions **within each row**. IndicTrans2 used the full cleaned official test. The two Qwen test samples share five IDs. The other comparisons use validation data, internal samples or a separate split by work.

| Experiment | Evaluation sample | What changed |
|---|---|---|
| [IndicTrans2 · dictionary glosses](report/evidence/adapters/indictrans2-test.tsv) | 5,552 test pairs | Appending up to eight glosses lowered corpus chrF2 from **15.12 to 6.18**. |
| [NLLB · repetition control](history/decoding-results.tsv) | 5,587 validation pairs | Blocking repeated token triples raised corpus chrF2 from **16.10 to 22.17**. Unfinished translations fell from 1,583 to 13. |
| [NLLB · lexical guidance](history/cloud3-h3.md) | 340 passages, 17 work families | Reference-sense matches rose from **74 to 123 of 160**. A [masked AI review](history/cloud3-h3-reading.md) found a preserved claim in **16 of 85** passages in both conditions. |
| [Direct translation · GPT-6-based Codex assistant](history/cloud4-results.md) | Two internal samples of 400 and 340 passages | Mean BLEURT-20 rose from **0.43437 to 0.56863** and **0.42145 to 0.54933** over fixed NLLB baselines. [Showing a draft](history/cloud4-draft.md) gave no clear additional benefit in a separate study. |
| [Qwen3-4B · retrieval](report/evidence/original-p2-overall.tsv) | 180 passages from held-out works | Five same-genre examples raised mean sentence chrF2 from **21.46 to 24.67** relative to zero examples. |
| [Qwen3-4B · contrastive decoding](history/contrastive/RESULTS-EN.md) | 120 passages from reconstructed training data | Greedy decoding and all eight alternatives copied the **same 2 of 120** Sanskrit inputs. The alternatives took 44–61% longer. |
| [Qwen3-4B · retrieval encoders](report/evidence/rag/p0-corpus.csv) | 100 test passages | Five unrestricted examples with LaBSE gave **28.03** corpus chrF2 and SanskritGemma gave **31.41**. Without examples the score was **25.34**. |
| [Qwen3-4B · SONAR](report/evidence/rag/p3-means.csv) | 300 matched test passages, 50 per genre | Allowing examples from all works with a budget of ten raised mean sentence chrF2 from **24.06 to 31.66**. |
| [Qwen4-35B-A3B · fixed SONAR prompts](history/sonar-qwen4/README.md) | The same 300 test passages | Compared with Qwen3, mean sentence chrF2 rose from **31.66 to 35.35**. Qwen4 scored higher on BLEURT-20 for **179 of 300** passages. |

The controls address different errors. Blocking loops helped the model finish. Lexical guidance put more target words into the candidate lists. Neither result establishes who performed an action. The AI reviews are exploratory, and independent Sanskrit expert judgments are still needed.

[Detailed comparisons and figures](docs/experiments.md) · [Protocols and run history](history/README.md) · [Numerical evidence](report/evidence/README.md)

## Verify the results

The aggregate checks use Python 3.12 and NumPy. They run locally without a GPU, model weights, API keys or a corpus download.

```bash
git clone https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation.git
cd Sanskrit-English-Machine-Translation
python3 -m venv .venv
.venv/bin/python -m pip install "numpy>=1.26,<3"
.venv/bin/python scripts/verify_results.py
```

The same command checks the P0 corpus counts and reconstructs the eight P3 systems and 52 paired comparisons. Run `python -m scripts.sonar_api.analyze` for the additional diagnostics in the Qwen4 study.

The main script checks the saved IndicTrans2 and NLLB results, reconstructs the H3 and H4 comparisons from anonymous group totals, and checks retrieval, copying and retry counts. It also checks the Overleaf archive against the LaTeX source. [Methods and reproducibility limits](docs/reproduction.md) explain what can be recovered from aggregates.

## Run an experiment

- **IndicTrans2** · [Run A0 and A4 in Kaggle](notebooks/indictrans2-a0-a4.ipynb) with model access through Hugging Face.
- **NLLB** · [Start with the Colab smoke test](https://colab.research.google.com/github/Rafaildavar/Sanskrit-English-Machine-Translation/blob/main/notebooks/Experiments.ipynb) or use the [local pipeline](docs/reproduction.md#local-pipeline).
- **Qwen3 and SONAR** · [Open the Kaggle notebook](notebooks/Contrastive-Decoding-Kaggle.ipynb) and set `SMOKE = True` for a small run.

The [notebook guide](notebooks/README.md) lists the required inputs for each study. Private review keys, translation archives and model weights are excluded. The closed assistant’s original outputs cannot be regenerated exactly.

## Team and license

**Rafail Davar** prepared the NLLB data, trained and compared adapters, studied decoding and translation quality, and tested Qwen4 on the fixed SONAR prompts. **Yulia Vasilyeva** prepared the IndicTrans2 data and dictionary pipeline and evaluated Qwen3 with LaBSE, SanskritGemma and SONAR.

The project code uses the [Apache License 2.0](LICENSE). The [corpus](https://huggingface.co/datasets/buddhist-nlp/mitrasamgraha-released-data-only), dictionaries and model weights retain their own terms.
