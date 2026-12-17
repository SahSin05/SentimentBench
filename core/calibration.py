"""core/calibration.py

Probability calibration + calibration metrics.

Raw softmax outputs of fine-tuned transformers (and especially Naive
Bayes) are over-confident: "0.97 confident" is right far less than 97% of
the time. Temperature scaling fits ONE scalar T on the held-out
VALIDATION set (never the test set) so that softmax(logits / T)
minimises log-loss. It does not change the predicted class, so accuracy
and F1 are untouched - only the confidence numbers become honest.
"""

import numpy as np
from scipy.optimize import minimize_scalar


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Return the T in [0.05, 10] minimising validation NLL."""
    logits = np.asarray(logits, dtype=np.float64)
    res = minimize_scalar(lambda t: nll(softmax(logits / t), y),
                          bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Weighted mean |accuracy - confidence| over equal-width confidence bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_curve(probs: np.ndarray, y: np.ndarray, bins: int = 10):
    """(mean_confidence, accuracy, count) per non-empty bin, for plotting."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return out
