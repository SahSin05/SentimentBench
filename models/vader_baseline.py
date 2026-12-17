"""
models/vader_baseline.py

VADER is a rule-based lexicon/heuristic scorer - NOT a trained machine
learning model, and NOT one of the three primary models compared by
this application. It is surfaced only as an optional reference labeled
"VADER Baseline" wherever it appears in the GUI. It must never be used
to generate labels for training Naive Bayes, BERT, or FinBERT.
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

# VADER's compound-score thresholds, standard convention.
_POS_THRESHOLD = 0.05
_NEG_THRESHOLD = -0.05


class VaderBaseline:
    name = "VADER Baseline"
    is_trained_model = False

    def predict(self, text: str) -> dict:
        scores = _analyzer.polarity_scores(text or "")
        compound = scores["compound"]

        if compound >= _POS_THRESHOLD:
            label = "positive"
        elif compound <= _NEG_THRESHOLD:
            label = "negative"
        else:
            label = "neutral"

        # VADER doesn't produce a calibrated class-confidence the way a
        # classifier does; we surface |compound| as an intensity proxy
        # and label it as such rather than pretending it's model confidence.
        return {
            "label": label,
            "confidence": float(abs(compound)),
            "raw_scores": scores,
        }

    def predict_batch(self, texts: list) -> list:
        return [self.predict(t) for t in texts]
