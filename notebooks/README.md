# Notebook guide

[Final report](../report/sanskrit-english.pdf) · [Result tables](../docs/experiments.md) · [Run the checks without a GPU](../docs/reproduction.md)

Use a fresh runtime for each model family. For a small first run, open [Experiments in Colab](https://colab.research.google.com/github/Rafaildavar/Sanskrit-English-Machine-Translation/blob/main/notebooks/Experiments.ipynb) and keep `ACTION = "smoke"`, or import [the Qwen3 pilot](Contrastive-Decoding-Kaggle.ipynb) into Kaggle with `SMOKE = True`. The smoke runs test the pipeline on small samples.

## Model training

| Notebook | Runtime and inputs | Purpose |
|---|---|---|
| [IndicTrans2 A0/A4](indictrans2-a0-a4.ipynb) | Kaggle GPU, internet, access to the [model](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M) via the `HF_TOKEN` secret | Train with and without dictionary glosses. The original [saved table](../report/evidence/adapters/indictrans2-test.tsv) contains 1,580 training pairs per condition. GPU calibration may select a different count on another machine. |
| [B1](B1.ipynb) | Colab or Kaggle GPU and a copy of the project | Check the full fine-tuning pipeline. The default pilot uses eight updates. |
| [NLLB LoRA in Colab](Experiments.ipynb) | Colab GPU, Google Drive, public GitHub checkout | Start with the control, then choose a condition from E1–E5. E4 and E5 require a verified lexicon. |
| [NLLB LoRA in Kaggle](Experiments-Kaggle.ipynb) | Kaggle GPU, internet and source ZIP | Train one condition at a time. Set `ACTION = "smoke"` to check setup before training. |
| [E2 in Kaggle](E2-Kaggle.ipynb) | Kaggle GPU and internet, source embedded | Run square-root genre sampling independently. Set `SMOKE = True` for two updates. |

To make the source ZIP for Kaggle, run this from the repository root. Attach the resulting file through **Add Input**.

```bash
git archive --format=zip -o sanskrit-experiments-source.zip HEAD sanskrit_mt configs pyproject.toml tracking.py LICENSE
```

## Retrieval and decoding

[SONAR with Qwen4 and Qwen3](SONAR-Qwen4.ipynb) checks the saved scores for 300 P3 test passages, including reference overlap and results by work. Run all cells on CPU with NumPy and pandas. The notebook reads the files from the repository or GitHub and makes no inference requests. [The API scripts](../scripts/sonar_api/README.md) handle optional new runs.

The original 180-query P2 summaries are in [the report evidence](../report/evidence/original-p2-overall.tsv). The four notebooks below cover the separate follow-up on reconstructed training data. The 60 P3 queries are a subset of the 120 P2 queries.

| Notebook | Runtime and inputs | Purpose |
|---|---|---|
| [Contrastive decoding](Contrastive-Decoding-Kaggle.ipynb) | Kaggle T4 and internet | Compare greedy and eight contrastive settings. The notebook carries neighbour IDs and similarities, then loads text from the public split. |
| [Copy probe](Contrastive-Copy-Probe.ipynb) | Kaggle GPU and internet | Replay the two copies and measure token margins. |
| [Strict retry](Contrastive-Retry-Kaggle.ipynb) | Kaggle GPU and internet | Recheck flagged greedy outputs under the stricter prompt. |
| [Output audit](Contrastive-Output-Audit.ipynb) | CPU and a local CSV, JSONL or private audit ZIP | Count copies and language flags on saved translations. Public [summary tables](../history/contrastive/README.md) can be checked without that file. |

## Controlled NLLB studies

These notebooks require private input bundles containing the frozen samples and adapters. The [first-round guide](../history/two-studies.md) and [second-round guide](../history/cloud2-colab.md) describe their formats. The public tables and reproduction scripts cover aggregate checks.

| Notebook | Colab input | Comparison |
|---|---|---|
| [H1](H1-Decoding.ipynb) | First-round bundle | Block repeated triples during generation or remove loops afterwards. |
| [H2](H2-Context.ipynb) | First-round bundle | Compare frequency and context on the same candidate list. |
| [H1.1](H1.1-RepeatWindow.ipynb) | Second-round bundle | Compare a 32-token window with global blocking. |
| [H2.1](H2.1-Guided.ipynb) | Second-round bundle | Separate generating target terms from choosing among candidates. |

For the later paired studies use the [H3 replication](../history/cloud3-h3-reproduce.md) and [H4 direct translation](../history/cloud4-reproduce.md) instructions.
