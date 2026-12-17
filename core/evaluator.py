"""
core/evaluator.py

Evaluates the three primary models (plus the soft-vote ensemble) on the
SAME held-out test set using the SAME methodology, so the comparison is
fair. Produces only actually-measured numbers - nothing here invents a
metric.

v3 additions over plain accuracy/F1: ROC-AUC, log-loss, Brier score,
Expected Calibration Error (before AND after temperature scaling),
Matthews correlation, Cohen's kappa, exact-McNemar significance tests
between models, most-confident-mistake lists, and metrics on the
leakage-free subset of the test set. Inference is batched.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report, roc_auc_score, matthews_corrcoef, cohen_kappa_score, f1_score,
)

import config
from core.calibration import softmax, nll, expected_calibration_error, reliability_curve
from logger import get_logger

log = get_logger(__name__)


@dataclass
class EvaluationResult:
    model_name: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    f1_weighted: float
    precision_weighted: float
    recall_weighted: float
    confusion: np.ndarray
    labels: List[str]
    classification_report: dict
    n_test_samples: int
    # ---- v3 extras (all optional so old callers keep working) ----
    roc_auc: Optional[float] = None
    log_loss: Optional[float] = None
    log_loss_raw: Optional[float] = None
    brier: Optional[float] = None
    ece: Optional[float] = None
    ece_raw: Optional[float] = None
    mcc: Optional[float] = None
    kappa: Optional[float] = None
    f1_macro_clean: Optional[float] = None
    accuracy_clean: Optional[float] = None
    temperature: Optional[float] = None
    y_true: Optional[np.ndarray] = None
    y_pred: Optional[np.ndarray] = None
    probs: Optional[np.ndarray] = None
    probs_raw: Optional[np.ndarray] = None
    reliability: list = field(default_factory=list)
    reliability_raw: list = field(default_factory=list)


def evaluate_probs(name: str, y_idx: np.ndarray, probs: np.ndarray,
                   probs_raw: Optional[np.ndarray] = None,
                   labels: List[str] = None, clean_mask: Optional[np.ndarray] = None,
                   temperature: Optional[float] = None) -> EvaluationResult:
    labels = labels or config.CLASS_LABELS
    n_cls = len(labels)
    pred = probs.argmax(axis=1)
    y_true = [labels[i] for i in y_idx]
    y_pred = [labels[i] for i in pred]

    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    onehot = np.eye(n_cls)[y_idx]
    try:
        auc = float(roc_auc_score(onehot, probs, average="macro"))
    except ValueError:
        auc = None
    raw = probs_raw if probs_raw is not None else probs

    f1_clean = acc_clean = None
    if clean_mask is not None and clean_mask.sum() > 10:
        f1_clean = float(f1_score(y_idx[clean_mask], pred[clean_mask], average="macro", labels=list(range(n_cls)), zero_division=0))
        acc_clean = float(accuracy_score(y_idx[clean_mask], pred[clean_mask]))

    log.info("%s evaluated on %d samples: acc=%.4f macro_f1=%.4f", name, len(y_idx),
             accuracy_score(y_true, y_pred), f_m)
    return EvaluationResult(
        model_name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_macro=float(p_m), recall_macro=float(r_m), f1_macro=float(f_m),
        f1_weighted=float(f_w), precision_weighted=float(p_w), recall_weighted=float(r_w),
        confusion=confusion_matrix(y_true, y_pred, labels=labels),
        labels=labels,
        classification_report=classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        n_test_samples=len(y_idx),
        roc_auc=auc,
        log_loss=nll(probs, y_idx), log_loss_raw=nll(raw, y_idx),
        brier=float(((probs - onehot) ** 2).sum(axis=1).mean()),
        ece=expected_calibration_error(probs, y_idx), ece_raw=expected_calibration_error(raw, y_idx),
        mcc=float(matthews_corrcoef(y_idx, pred)), kappa=float(cohen_kappa_score(y_idx, pred)),
        f1_macro_clean=f1_clean, accuracy_clean=acc_clean, temperature=temperature,
        y_true=y_idx, y_pred=pred, probs=probs, probs_raw=raw,
        reliability=reliability_curve(probs, y_idx), reliability_raw=reliability_curve(raw, y_idx),
    )


def pairwise_mcnemar(results: Dict[str, EvaluationResult]) -> dict:
    """Exact two-sided McNemar test for every model pair on the shared test
    set: do the two models differ in WHICH items they get wrong more than
    chance would explain? {(a, b): {"a_only": n, "b_only": n, "p": float}}"""
    out = {}
    names = [n for n, r in results.items() if r is not None]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ca = results[a].y_pred == results[a].y_true
            cb = results[b].y_pred == results[b].y_true
            a_only, b_only = int((ca & ~cb).sum()), int((~ca & cb).sum())
            n = a_only + b_only
            p = float(binomtest(min(a_only, b_only), n, 0.5).pvalue) if n else 1.0
            out[(a, b)] = {"a_only": a_only, "b_only": b_only, "p": p}
    return out


def top_errors(result: EvaluationResult, test_df: pd.DataFrame, k: int = 15) -> list:
    """The k most CONFIDENT mistakes - usually label noise or genuinely
    ambiguous sentences, and the fastest way to understand a model."""
    wrong = np.where(result.y_pred != result.y_true)[0]
    conf = result.probs[wrong, result.y_pred[wrong]]
    order = wrong[np.argsort(-conf)][:k]
    labels = result.labels
    return [{"text": test_df["text"].iloc[i], "true": labels[result.y_true[i]],
             "pred": labels[result.y_pred[i]], "confidence": float(result.probs[i, result.y_pred[i]])}
            for i in order]


def evaluate_all(models: dict, test_df: pd.DataFrame, labels: List[str] = None,
                 ensemble=None, clean_mask: Optional[np.ndarray] = None) -> dict:
    """models: {"Naive Bayes": nb_instance, "BERT": bert_instance, ...}

    Returns {"results": {name: EvaluationResult|None}, "errors": {name: str},
             "pairwise": {...}, "top_errors": {name: [...]}}.
    A model that raises gets `results[name] = None` AND a plain-text
    `errors[name]` - callers must surface `errors` rather than letting a
    failed model silently vanish from the comparison.
    """
    labels = labels or config.CLASS_LABELS
    idx = {c: i for i, c in enumerate(labels)}
    y = test_df["label"].map(idx).values
    texts = test_df["text"].tolist()

    results, errors, cal_probs = {}, {}, {}
    for name, model in models.items():
        try:
            logits = model.predict_logits_batch(texts)
            t = model.temperature
            cal = softmax(logits / t)
            cal_probs[name] = cal
            results[name] = evaluate_probs(name, y, cal, softmax(logits), labels, clean_mask, t)
        except Exception as exc:  # noqa: BLE001
            log.exception("Evaluation failed for %s", name)
            results[name] = None
            errors[name] = f"{type(exc).__name__}: {exc}"

    if ensemble is not None and len(cal_probs) >= 2:
        try:
            results["Ensemble"] = evaluate_probs("Ensemble", y, ensemble.combine(cal_probs), None, labels, clean_mask)
        except Exception as exc:  # noqa: BLE001
            log.exception("Ensemble evaluation failed")
            errors["Ensemble"] = f"{type(exc).__name__}: {exc}"

    valid = {n: r for n, r in results.items() if r is not None}
    return {
        "results": results, "errors": errors,
        "pairwise": pairwise_mcnemar(valid),
        "top_errors": {n: top_errors(r, test_df) for n, r in valid.items()},
    }
