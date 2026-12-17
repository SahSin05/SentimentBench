"""core/calibrate.py

One-off (per dataset hash) calibration of the three primary models on the
VALIDATION split: fits a temperature for each, stores it in the model's
metadata.json (no retraining, accuracy unchanged), and sets the soft-vote
ensemble weights from validation macro-F1.
"""

from typing import Dict

import numpy as np
from sklearn.metrics import f1_score

import config
from core.calibration import (
    softmax, fit_temperature, expected_calibration_error,
)
from logger import get_logger

log = get_logger(__name__)


def needs_calibration(models: Dict[str, object], dataset_hash: str) -> bool:
    return any(m.metadata.get("calibrated_on") != dataset_hash for m in models.values())


def calibrate_models(models: Dict[str, object], ensemble, val_df, dataset_hash: str,
                     force: bool = False, log_fn=None) -> dict:
    say = log_fn or (lambda m: None)
    label_idx = {c: i for i, c in enumerate(config.CLASS_LABELS)}
    y = val_df["label"].map(label_idx).values
    texts = val_df["text"].tolist()
    summary, weights = {}, {}

    for name, model in models.items():
        if not force and model.metadata.get("calibrated_on") == dataset_hash:
            weights[name] = float(model.metadata.get("val_macro_f1_calib", 1.0))
            summary[name] = {"skipped": True, "temperature": model.temperature}
            continue
        say(f"Calibrating {name} on {len(texts):,} validation samples...")
        logits = model.predict_logits_batch(texts)
        raw = softmax(logits)
        t = fit_temperature(logits, y)
        cal = softmax(logits / t)
        f1 = float(f1_score(y, logits.argmax(1), average="macro"))
        model.metadata.update({
            "temperature": round(t, 4),
            "calibrated_on": dataset_hash,
            "val_macro_f1_calib": round(f1, 4),
            "val_ece_before": round(expected_calibration_error(raw, y), 4),
            "val_ece_after": round(expected_calibration_error(cal, y), 4),
        })
        model.save_metadata()
        weights[name] = f1
        summary[name] = {"skipped": False, "temperature": t, "val_f1": f1,
                         "ece_before": model.metadata["val_ece_before"],
                         "ece_after": model.metadata["val_ece_after"]}
        log.info("%s calibrated: T=%.3f ECE %.4f -> %.4f", name, t,
                 model.metadata["val_ece_before"], model.metadata["val_ece_after"])
        say(f"{name}: temperature {t:.2f}, validation ECE "
            f"{model.metadata['val_ece_before']:.3f} → {model.metadata['val_ece_after']:.3f}")

    if ensemble is not None and weights:
        ensemble.set_weights(weights, dataset_hash)
    return summary
