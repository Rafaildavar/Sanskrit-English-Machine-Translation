# Retrieval diagnostics and E4 hybrid RAG: generated research summary

- Fixed evaluation sample: 100 queries; split distribution and joint genre × period counts are shown in notebook outputs.
- Religious training corpus: 46652 sentence pairs across 8 documents. Pairwise cosine estimates use a fixed per-document sample of at most 250 rows (seed 42). LaBSE cosine is a semantic-similarity proxy, not a complete diversity measure.
- Religious pairwise sample summary: mean 0.4246, median 0.4275, SD 0.1497, observed sample min/max -0.1693 / 1.0000.
- Documents with lowest and highest mean Sanskrit word length: Kv / G14garsa-eng. Kruskal-Wallis results are in the notebook and CSV; p-values do not measure semantic diversity.
- Sampled Religious document pair with lowest mean cross-document cosine: GSD36visnu / Kv (0.2643).
- Sampled Religious document pair with highest mean cross-document cosine: GSD36manu / GSP27yogva (0.6310).
- Lowest Poetry query-level mean retrieved cosine: test:GK21sokss:000321, E2, k=10 (0.7231); highest: test:GK21sokss:000433, E1, k=5 (0.8953).

## E4 and baseline comparison

- Overall and genre/period corpus metrics are computed using SacreBLEU corpus BLEU (tokenizer 13a) and corpus chrF (char order 6, word order 0, beta 2); see E4 CSVs and comparison tables.
- E4 routes Religious and Unknown queries to unrestricted training retrieval and other known genres to same-genre retrieval. It does not use validation/test rows as retrieval candidates.
- Paired per-sentence differences and paired bootstrap intervals for E1/E2/E3 versus E4 are in paired_comparison.csv. Intervals describe this fixed 100-query sample and should not be read as proof of significance.
- Interpretation remains provisional: category sizes are uneven, the evaluation set has 100 queries, and cosine similarity is not a causal explanation for translation quality. Compare observed metric changes with retrieval similarity and corpus heterogeneity; do not infer causation from association.
