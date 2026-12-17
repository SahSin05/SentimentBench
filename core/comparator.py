"""
core/comparator.py

Two responsibilities, kept clearly separate per the academic-transparency
requirement:

1. offline_best_model()      -> which model wins on the held-out test set
2. LiveComparison helpers    -> per-headline agreement + aggregate live
                                 sentiment percentages, computed separately
                                 per model (never fused into one fabricated
                                 "truth" value).
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List

import config
from core.evaluator import EvaluationResult
from logger import get_logger

log = get_logger(__name__)


def offline_best_model(results: Dict[str, EvaluationResult],
                        metric: str = config.PRIMARY_COMPARISON_METRIC) -> dict:
    """
    Never hard-codes a winner. Picks the highest measured value of
    `metric` (default macro F1) among successfully evaluated models.
    Flags a near-tie rather than forcing a definitive winner when the
    gap between the top two is below a small practical margin.
    """
    # The soft-vote ensemble is reported next to the single models but can
    # never be "best single model" - it is built FROM them.
    ens = results.get("Ensemble")
    valid = {name: r for name, r in results.items() if r is not None and name != "Ensemble"}
    if not valid:
        return {"best": None, "is_close": False, "scores": {}}

    scores = {name: getattr(r, metric) for name, r in valid.items()}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_name, best_score = ranked[0]

    is_close = False
    if len(ranked) > 1:
        second_name, second_score = ranked[1]
        is_close = (best_score - second_score) < 0.02  # 2 pts on the metric

    ens_score = getattr(ens, metric) if ens is not None else None
    return {
        "best": best_name,
        "best_score": best_score,
        "is_close": is_close,
        "metric_used": metric,
        "scores": scores,
        "ranked": ranked,
        "ensemble_score": ens_score,
        "ensemble_beats_best": ens_score is not None and ens_score > best_score,
    }


@dataclass
class HeadlinePrediction:
    """Agreement is computed over the three CORE models only.
    `extras` carries the optional VADER baseline and the soft-vote
    Ensemble, which must never change agreement counts."""
    headline: str
    model_predictions: Dict[str, dict]  # core models: {"label", "confidence", "distribution"}
    extras: Dict[str, dict] = field(default_factory=dict)

    @property
    def agreement_count(self) -> int:
        labels = [p["label"] for p in self.model_predictions.values()]
        if not labels:
            return 0
        most_common_label, count = Counter(labels).most_common(1)[0]
        return count

    @property
    def total_models(self) -> int:
        return len(self.model_predictions)

    @property
    def full_agreement(self) -> bool:
        return self.agreement_count == self.total_models

    def prob_net(self, model_name: str) -> float:
        """P(positive) - P(negative) for one model, in [-1, 1]."""
        pred = self.model_predictions.get(model_name) or self.extras.get(model_name)
        if not pred:
            return 0.0
        d = pred.get("distribution")
        if d:
            return float(d.get("positive", 0.0) - d.get("negative", 0.0))
        return {"positive": 1.0, "negative": -1.0}.get(pred["label"], 0.0) * float(pred.get("confidence", 1.0))

    def consensus_net(self) -> float:
        names = list(self.model_predictions)
        return sum(self.prob_net(n) for n in names) / len(names) if names else 0.0


@dataclass
class LiveComparisonResult:
    headline_predictions: List[HeadlinePrediction] = field(default_factory=list)
    articles: list = field(default_factory=list)
    company_terms: list = field(default_factory=list)   # lower-case names/ticker used for relevance
    duplicates_removed: int = 0

    def is_relevant(self, i: int) -> bool:
        """Does headline i actually mention the company/ticker?"""
        if not self.company_terms or i >= len(self.headline_predictions):
            return True
        text = " " + re.sub(r"[^a-z0-9]+", " ", self.headline_predictions[i].headline.lower()) + " "
        return any(f" {t} " in text for t in self.company_terms)

    def aggregate_for_model(self, model_name: str) -> dict:
        labels = []
        for hp in self.headline_predictions:
            pred = hp.model_predictions.get(model_name) or hp.extras.get(model_name)
            if pred:
                labels.append(pred["label"])
        total = len(labels)
        if total == 0:
            return {"positive": 0.0, "neutral": 0.0, "negative": 0.0, "n": 0}

        counts = Counter(labels)
        return {
            "positive": round(100 * counts.get("positive", 0) / total, 1),
            "neutral": round(100 * counts.get("neutral", 0) / total, 1),
            "negative": round(100 * counts.get("negative", 0) / total, 1),
            "n": total,
        }

    def full_agreement_count(self) -> int:
        return sum(1 for hp in self.headline_predictions if hp.full_agreement)

    def pairwise_agreement(self, model_a: str, model_b: str) -> float:
        matches, total = 0, 0
        for hp in self.headline_predictions:
            if model_a in hp.model_predictions and model_b in hp.model_predictions:
                total += 1
                if (hp.model_predictions[model_a]["label"]
                        == hp.model_predictions[model_b]["label"]):
                    matches += 1
        return round(100 * matches / total, 1) if total else 0.0

    def overall_agreement_rate(self) -> float:
        total = len(self.headline_predictions)
        if total == 0:
            return 0.0
        return round(100 * self.full_agreement_count() / total, 1)

    def disagreement_count(self) -> int:
        return len(self.headline_predictions) - self.full_agreement_count()

    def timeline(self) -> list:
        """[(date, mean consensus net in [-1,1], n_headlines)] by publication day."""
        import pandas as pd
        rows = []
        for art, hp in zip(self.articles, self.headline_predictions):
            t = pd.to_datetime(getattr(art, "published_at", None), utc=True, errors="coerce")
            if not pd.isna(t):
                rows.append((t.date(), hp.consensus_net()))
        by_day = {}
        for d, v in rows:
            by_day.setdefault(d, []).append(v)
        return [(d, sum(v) / len(v), len(v)) for d, v in sorted(by_day.items())]


def build_live_comparison(headlines: List[str], models: Dict[str, object],
                          vader=None, ensemble=None) -> LiveComparisonResult:
    """models: {"Naive Bayes": instance, "BERT": instance, "FinBERT": instance}.
    All headlines go through each model in ONE batched call. `ensemble`
    (soft vote of the calibrated probabilities) and `vader` are optional
    and stored under `extras`, kept clearly labelled and never fused into
    the three-model agreement logic."""
    result = LiveComparisonResult()
    if not headlines:
        return result

    probs = {}
    for name, model in models.items():
        try:
            probs[name] = model.predict_proba_batch(headlines)
        except Exception:
            log.exception("Prediction failed for %s", name)

    ens_probs = None
    if ensemble is not None and len(probs) >= 2:
        try:
            ens_probs = ensemble.combine(probs)
        except Exception:
            log.exception("Ensemble combine failed")

    def as_pred(row):
        i = int(row.argmax())
        return {"label": config.CLASS_LABELS[i], "confidence": float(row[i]),
                "distribution": {c: float(p) for c, p in zip(config.CLASS_LABELS, row)}}

    for k, headline in enumerate(headlines):
        preds = {name: as_pred(p[k]) for name, p in probs.items()}
        extras = {}
        if ens_probs is not None:
            extras["Ensemble"] = as_pred(ens_probs[k])
        if vader is not None:
            try:
                extras["VADER Baseline"] = vader.predict(headline)
            except Exception:
                log.exception("VADER baseline prediction failed")
        result.headline_predictions.append(
            HeadlinePrediction(headline=headline, model_predictions=preds, extras=extras)
        )

    return result
