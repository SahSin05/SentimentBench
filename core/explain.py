"""core/explain.py - model-agnostic word attributions by occlusion.

For one headline: remove each word in turn and measure how much the
model's probability for its OWN predicted class drops. A big drop means
the word was pushing towards that class (supporting); a negative drop
means it was pushing against it. Works identically for Naive Bayes,
BERT, FinBERT and the ensemble because it only needs predict_proba_batch.
"""

import config


def explain(model, text: str, max_words: int = 60) -> dict:
    words = text.split()
    if not words:
        return {"label": "neutral", "confidence": 0.0, "distribution": {}, "tokens": []}
    capped = words[:max_words]
    variants = [" ".join(capped[:i] + capped[i + 1:]) or "." for i in range(len(capped))]
    probs = model.predict_proba_batch([text] + variants)
    base = probs[0]
    k = int(base.argmax())
    tokens = [(w, float(base[k] - probs[i + 1][k])) for i, w in enumerate(capped)]
    tokens += [(w, 0.0) for w in words[max_words:]]
    return {
        "label": config.CLASS_LABELS[k],
        "confidence": float(base[k]),
        "distribution": {c: float(p) for c, p in zip(config.CLASS_LABELS, base)},
        "tokens": tokens,
    }
