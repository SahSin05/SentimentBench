"""
core/rating.py

Turns the Layer B live comparison (Naive Bayes / BERT / FinBERT running
on current headlines) into a single Buy / Sell / Hold rating.

Design intent, matching the rest of the app:
- This is a sentiment-derived signal, not investment advice, and the
  UI must always say so.
- The rating is computed ONLY from the three core models (never from
  VADER, which stays a reference-only baseline elsewhere in the app).
- Nothing here is fabricated: the score is a plain, inspectable
  average of each model's (positive% - negative%) on the live
  headlines, and the confidence label is derived from how much the
  three models actually agree.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

import config
from logger import get_logger

log = get_logger(__name__)

CORE_MODELS = ("Naive Bayes", "BERT", "FinBERT")


@dataclass
class ModelSentimentScore:
    model_name: str
    positive: float
    neutral: float
    negative: float
    n: int
    # Probability-weighted, recency/relevance-weighted net score
    # (-100..100). None => fall back to the plain label-count score.
    prob_net: Optional[float] = None

    @property
    def label_net(self) -> float:
        """positive% - negative% from hard labels, -100..100."""
        return round(self.positive - self.negative, 1)

    @property
    def net_score(self) -> float:
        return round(self.prob_net, 1) if self.prob_net is not None else self.label_net


@dataclass
class RatingResult:
    rating: str  # "BUY", "SELL", "HOLD"
    composite_score: float  # -100..100, average net_score across core models
    confidence: str  # "High", "Moderate", "Low"
    agreement_rate: float
    n_articles: int
    per_model: List[ModelSentimentScore] = field(default_factory=list)
    rationale: str = ""
    method: str = "label counts"

    @property
    def is_valid(self) -> bool:
        return self.n_articles > 0


def _empty_result(reason: str) -> RatingResult:
    return RatingResult(
        rating="N/A",
        composite_score=0.0,
        confidence="--",
        agreement_rate=0.0,
        n_articles=0,
        per_model=[],
        rationale=reason,
    )


def _headline_weights(live_comparison, use_weights: bool) -> List[float]:
    """Recency (exponential half-life) x relevance (off-topic headlines
    count less). All 1.0 when weighting is disabled."""
    n = len(live_comparison.headline_predictions)
    if not use_weights:
        return [1.0] * n
    arts = list(getattr(live_comparison, "articles", []) or [])
    now = pd.Timestamp.now(tz="UTC")
    weights = []
    for i in range(n):
        w = 1.0
        if i < len(arts):
            t = pd.to_datetime(getattr(arts[i], "published_at", None), utc=True, errors="coerce")
            if not pd.isna(t):
                age_h = max((now - t).total_seconds() / 3600.0, 0.0)
                w *= 0.5 ** (age_h / config.RATING_RECENCY_HALF_LIFE_HOURS)
        if hasattr(live_comparison, "is_relevant") and not live_comparison.is_relevant(i):
            w *= config.RATING_OFFTOPIC_WEIGHT
        weights.append(max(w, 1e-4))
    return weights


def compute_rating(live_comparison, models: tuple = CORE_MODELS) -> RatingResult:
    """
    live_comparison: a core.comparator.LiveComparisonResult (already
    populated by build_live_comparison for the searched ticker).

    Returns a RatingResult. Never raises - callers can always render
    something, including the "N/A - no articles" case.
    """
    if live_comparison is None or not live_comparison.headline_predictions:
        return _empty_result("No live headlines available for this company yet.")

    use_prob = config.RATING_USE_PROBABILITIES
    weights = _headline_weights(live_comparison, use_prob)
    wsum = sum(weights)

    per_model: List[ModelSentimentScore] = []
    for name in models:
        agg = live_comparison.aggregate_for_model(name)
        if agg["n"] == 0:
            continue
        prob_net = None
        if use_prob:
            prob_net = 100.0 * sum(w * hp.prob_net(name) for w, hp in
                                   zip(weights, live_comparison.headline_predictions)) / wsum
        per_model.append(ModelSentimentScore(
            model_name=name,
            positive=agg["positive"],
            neutral=agg["neutral"],
            negative=agg["negative"],
            n=agg["n"],
            prob_net=prob_net,
        ))

    if not per_model:
        return _empty_result("None of the three core models produced predictions.")

    composite = round(sum(m.net_score for m in per_model) / len(per_model), 1)
    agreement_rate = live_comparison.overall_agreement_rate()
    n_articles = len(live_comparison.headline_predictions)

    if composite >= config.RATING_BUY_THRESHOLD:
        rating = "BUY"
    elif composite <= config.RATING_SELL_THRESHOLD:
        rating = "SELL"
    else:
        rating = "HOLD"

    # Confidence reflects both how far the score sits from a threshold
    # and whether the three models actually agree headline-by-headline.
    distance = abs(composite) if rating != "HOLD" else (
        config.RATING_BUY_THRESHOLD - abs(composite)
    )
    if agreement_rate < config.RATING_LOW_CONFIDENCE_AGREEMENT:
        confidence = "Low"
    elif agreement_rate >= 66.0 and distance >= 10:
        confidence = "High"
    else:
        confidence = "Moderate"

    effective_n = (wsum ** 2) / sum(w * w for w in weights)  # Kish effective sample size
    if effective_n < 4 and confidence == "High":
        confidence = "Moderate"  # a handful of effectively-weighted headlines can't be "High"

    method = ("probability-weighted, recency- and relevance-weighted" if use_prob else "label counts")
    model_summary = ", ".join(
        f"{m.model_name} {m.net_score:+.1f}" for m in per_model
    )
    rationale = (
        f"Composite net sentiment {composite:+.1f} across {len(per_model)} "
        f"model(s) on {n_articles} live headline(s) "
        f"({live_comparison.full_agreement_count()}/{n_articles} in full 3-way "
        f"agreement; effective sample ≈ {effective_n:.1f}). Method: {method}. "
        f"Per-model net sentiment: {model_summary}."
    )

    return RatingResult(
        rating=rating,
        composite_score=composite,
        confidence=confidence,
        agreement_rate=agreement_rate,
        n_articles=n_articles,
        per_model=per_model,
        rationale=rationale,
        method=method,
    )
