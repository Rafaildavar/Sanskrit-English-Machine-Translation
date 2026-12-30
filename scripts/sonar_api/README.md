# Replaying the SONAR translation comparison

[Measured results](../../history/sonar-qwen4/README.md) · [Notebook](../../notebooks/SONAR-Qwen4.ipynb)

Run from the root of the repository. The offline check uses the saved per-sentence scores and NumPy. It validates file hashes, prediction IDs, mean differences, paired confidence intervals and the analysis by work.

```bash
python -m scripts.sonar_api.analyze
```

## Rebuild the 300 prompts

The [frozen retrieval export](https://github.com/Rafaildavar/Sanskrit-English-Machine-Translation/tree/652d0520ffc782b375dd58026d354a4592a0f72c/julia_results/data/artifacts/Sonar/E1S_results) already contains the ten ranked examples per input. The Git commands extract the two needed files from Git. Existing copies in a full checkout work too.

```bash
mkdir -p runs/sonar-api
D=runs/sonar-api
BASE=652d0520ffc782b375dd58026d354a4592a0f72c
DATA=julia_results/data/artifacts/Sonar/E1S_results
git show "$BASE:$DATA/E1S_k10_V0.jsonl" > "$D/source.jsonl"
git show "$BASE:$DATA/E1S_scores_per_sentence.csv" > "$D/original.csv"
python -m pip install -r scripts/sonar_api/requirements.txt
python -m scripts.sonar_api.prepare "$D/source.jsonl" "$D/prompts.jsonl"
```

The script checks both the exact source digest and the sample size. It reconstructs the longest retained prefix from the stored count of literal prompt markers. To check the 4,096-token cutoffs independently, install Transformers 4.57.6 in a separate environment and add `--tokenizer /path/to/local/Qwen3-4B` to the last command. No embedding model or vector index is needed.

## Generate new translations

Only translation and the optional recovery step call [NeuralDeep](https://hub.neuraldeep.tech/docs). Check the current Free quota first. The client checks the subscription, refuses a non-Free tier or a wallet, limits parallel requests and pauses on rate limits. The model alias can change over time. An exact regeneration from an external API is not guaranteed.

Use the hidden prompt or supply `NEURALDEEP_API_KEY` through your environment. Keep the key out of notebook cells and Git.

```bash
python -m scripts.sonar_api.infer "$D/prompts.jsonl" "$D/checkpoints" --limit 3
python -m scripts.sonar_api.infer "$D/prompts.jsonl" "$D/checkpoints"
```

The second command resumes from the first three complete checkpoints. A full pass needs 300 requests plus any retries. Each chat contains one user message. The client transmits the query and the selected demonstrations. It never includes the held-out reference field. Some demonstrations independently contain overlapping text.

The strict retry in the primary protocol runs only on the language and copying flags defined in P3. A truncated English analysis can pass those checks. To recover such a translation for reading, run the following optional command once. The result is separate from the scored checkpoints.

```bash
python -m scripts.sonar_api.retry "$D/prompts.jsonl" "$D/checkpoints" "$D/recovery.jsonl"
```

## Score a completed run

Create private pairs after the end of inference. These files contain the English references, candidates and identifiers. The two scoring jobs need no translation API credentials.

```bash
python -m scripts.sonar_api.evaluate "$D/source.jsonl" "$D/checkpoints" "$D/pairs" --export-pairs
```

For scoring, use an environment with the repository dependencies, TensorFlow, tf-slim and [Google BLEURT](https://github.com/google-research/bleurt/tree/cebe7e6f996b40910cfaa520a63db47807e3bf5c). Allow space for both the 2.14 GB BLEURT-20 archive and unpacked weights. The project scorer compares Google's two batching modes on eight examples, then uses length batching only if the maximum absolute difference is at most 0.00001.

```bash
python -m pip install tensorflow tf-slim "git+https://github.com/google-research/bleurt.git@cebe7e6f996b40910cfaa520a63db47807e3bf5c"
mkdir -p "$D/scores"
for arm in qwen3 qwen4; do
  python -m scripts.sonar_api.score_bleurt "$D/pairs/$arm-private.jsonl" "$D/scores/$arm.json"
done
python -m scripts.sonar_api.evaluate "$D/source.jsonl" "$D/checkpoints" "$D/results" \
  --scores "$D/scores" --baseline "$D/original.csv"
python -m scripts.sonar_api.analyze "$D/results"
```

If an optional recovery was generated, add `--recovery "$D/recovery.jsonl"` to the final `evaluate` call to save it alongside the primary results.

The published comparison uses Yulia's full-precision Qwen3 column. The scorer recomputes it independently and records both values. The join checks every ID and the digest of each reference–candidate pair. It stops if any Qwen3 score differs from the original by over 0.0001 BLEURT or 0.000000001 chrF2. The public tables preserve every score. A truncated analysis is represented by a digest and a null translation in the public prediction file. Its replacement never enters the evaluation.

To regenerate the figure, install Matplotlib and run `python -m scripts.sonar_api.plot` from the repository root.
