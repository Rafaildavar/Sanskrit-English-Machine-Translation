from sacrebleu.metrics import CHRF


def corpus_chrf(predictions: list[str], references: list[str]) -> dict:
    if len(predictions) != len(references) or not references:
        raise ValueError("chrF requires one prediction per reference and a nonempty sample")
    metric = CHRF(char_order=6, word_order=0, beta=2)
    score = metric.corpus_score(predictions, [references]).score
    return {
        "chrf": score,
        "signature": str(metric.get_signature()),
        "aggregation": "corpus",
        "reference_normalization": "NFC and collapsed whitespace",
        "segments": len(references),
    }
