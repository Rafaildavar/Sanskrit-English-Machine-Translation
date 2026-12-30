# Sanskrit → English RAG with Qwen3-4B

**Keep greedy decoding.** Neither changing the target language nor replacing the source in the contrast prompt fixed a single copy. All eight settings preserved the same two verbatim outputs in the 120-sentence pilot. They took 44–61% longer than greedy. The stricter P3 pipeline already had zero detected copies on its 60 development sentences.

## Main train pilot

We fixed the P2 E1 prompt and five cross-work SONAR examples per sentence. The language control asked for Sanskrit. The source control replaced only the query with a different Sanskrit sentence, using the same shuffled assignment at every weight. At each step the two branches shared the generated prefix. We followed the [authors' implementation](https://github.com/ZurichNLP/ContraDecode/blob/261cb0de634414faf2d1d5b856b437988c2e462b/translation_models/m2m100.py#L21-L51) of [Sennrich et al.](https://arxiv.org/abs/2309.07098), taking the log of the positive part of the probability difference.

| Method | λ | Copy / 120 | Language flag / 120 | BLEURT-20 | Mean chrF2 | s / sentence |
|---|---:|---:|---:|---:|---:|---:|
| **Greedy** | — | 2 | 1 | 0.45990 | 25.510 | 1.768 |
| Language | 0.1 | 2 | 1 | 0.46144 | 25.677 | 2.594 |
| Language | 0.3 | 2 | 1 | 0.46055 | 25.345 | 2.756 |
| Language | 0.5 | 2 | 1 | 0.45970 | 25.232 | 2.735 |
| Language | 0.7 | 2 | 1 | 0.46200 | 25.646 | 2.541 |
| Source | 0.1 | 2 | 1 | 0.46173 | 25.327 | 2.842 |
| Source | 0.3 | 2 | 1 | 0.46251 | 25.316 | 2.702 |
| Source | 0.5 | 2 | 2 | 0.46413 | 25.480 | 2.804 |
| Source | 0.7 | 2 | 1 | 0.46238 | 25.264 | 2.583 |

The decision rule required fewer copies and no drop in either quality metric on unrounded means. **Zero of eight settings passed.** The highest BLEURT came from source λ = 0.5, with a gain of 0.00423 and a paired 95% interval from −0.000006 to +0.00883. Its chrF2 fell by 0.030. The highest chrF2 came from language λ = 0.1. Both of its quality intervals included zero. Intervals use 10,000 paired resamples within genres, without correction for multiple comparisons or within-work dependence. Two copies give limited evidence about rare events.

The copy rate was 1.67% throughout. P3's rule requires at least 25 letters on each side and more than 65% of the output's distinct folded character 5-grams in the source. Including short exact matches made no difference on this sample. The language flag combines restricted scripts with seeded langdetect on outputs of at least three words. Greedy's one language flag overlapped a copy. The extra flag for source λ = 0.5 was an English output stuck repeating *salt*. No outputs were dropped.

## Why the two copies survived

We replayed both outputs in their original batches at λ = 0.7. At all 74 generated positions before EOS, the probability gap between the top two tokens on the real prompt exceeded the entire possible penalty. The minimum gap was 0.99828 for the 21-token output and 0.95573 for the 53-token output. The penalty on any token is at most λ, while a competing token can only lose probability mass. With the observed real-branch scores, no choice of negative prompt at λ ≤ 0.7 could have changed those decisions. This is specific to these two outputs. [Token margins](probe-margins.tsv) · [Replay summary](probe-summary.tsv)

## Checks that affect interpretation

* **Data.** The private prepared CSV was unavailable. We rebuilt 391,533 nonempty pairs from [the public train split](https://huggingface.co/datasets/buddhist-nlp/mitrasamgraha-released-data-only/tree/12d9143a9f483116e68791fa7f683f52ba60199c) and [the work catalogue](https://huggingface.co/datasets/dharmamitra/mitrasamgraha-dataset/tree/a792673ced11e4cf73a6cccfdedae6b09c3f4e09). All 41 checked IDs matched the visible P2 snippets, document and genre. The original 180-row evaluation held out entire works globally. This pilot samples 20 train rows per genre, removes all 120 queries from retrieval and excludes the query's work and near-duplicates per query. No official test translations or scores were generated.
* **P3.** All 60 P3 IDs also occur in P2. Under P3, greedy scored 0.49367 BLEURT and 31.593 chrF2 at 1.612 s per sentence. All nine settings had 0/60 copies, 0/60 language flags and zero retries. Seven queries had a close source match among the five demonstrations, including three identical sources. Without those seven, greedy scored 0.48412 and 29.964. P3 changed retrieval, prompts, text cleaning, token restrictions and length limits together. Comparing P2 and P3 does not isolate a decoder effect.
* **Timing.** We measured synchronized generation including prefill on one Tesla T4 in FP16, divided by the number of real queries in each batch of up to four. Retrieval, tokenization, loading and evaluation were excluded. Doubling the batch at zero contrast weight changed 7/120 P2 and 2/60 P3 strings, without changing copy counts or the decision.
* **Failure analysis.** In a separate post-hoc check, a strict P3 retry on both flagged P2 responses removed both full copies for 1.95% extra time. Retrying one additional output that hit the token limit also stopped a loop for 4.81% total overhead. All three replacements still had substantive errors. One introduced a deity into a drawing instruction, another gave 20,000 instead of 24,000, and the third lost the island-as-gateway meaning. Retain both attempts for review. These three cases do not establish an improvement on new data.
* **Reviewing saved files.** Six of the 1,080 P2 generations got stuck repeating a word or phrase. Five hit the token cap, and one stopped on its own. The [CPU audit notebook](../../notebooks/Contrastive-Output-Audit.ipynb) screens the original P2 and P3 exports for loops, short exact matches and other review flags. It retains both attempts for manual comparison.

[Full results](summary.tsv) · [Paired intervals](paired.tsv) · [Genre breakdown](by-genre.tsv) · [Sensitivity](sensitivity.tsv) · [Strict retries](retry-summary.tsv) · [Output review](review-summary.tsv) · [Kaggle notebook](../../notebooks/Contrastive-Decoding-Kaggle.ipynb)
