"""
models/naive_bayes_model.py

TF-IDF + Multinomial Naive Bayes. Trained ONLY on the labelled dataset.
Never trained/retrained from live NewsAPI headlines, never labeled via VADER.
"""

from pathlib import Path
from typing import Optional
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import config
from core.calibration import softmax
from core.preprocessing import clean_for_classical_model
from logger import get_logger

log = get_logger(__name__)

MODEL_FILE = config.NAIVE_BAYES_MODEL_DIR / "pipeline.joblib"
METADATA_FILE = config.NAIVE_BAYES_MODEL_DIR / "metadata.json"


class NaiveBayesModel:
    name = "Naive Bayes"

    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self.metadata: dict = {}

    # ---------------------------------------------------------------
    # Training
    # ---------------------------------------------------------------
    # Small, honest hyper-parameter search: every candidate is scored on
    # the VALIDATION split only (never the test set).
    _NGRAMS = ((1, 1), (1, 2), (1, 3))
    _ALPHAS = (0.05, 0.1, 0.3, 1.0)

    def train(self, train_df: pd.DataFrame, dataset_hash: str,
              random_seed: int = config.RANDOM_SEED,
              val_df: Optional[pd.DataFrame] = None, metrics_callback=None) -> None:
        texts = train_df["text"].map(clean_for_classical_model)
        labels = train_df["label"]
        start = time.time()
        tuning = []
        best = {"ngram": (1, 2), "alpha": 1.0, "f1": None}

        if val_df is not None and len(val_df):
            vtexts = val_df["text"].map(clean_for_classical_model)
            for ngram in self._NGRAMS:
                vec = TfidfVectorizer(max_features=50000, ngram_range=ngram, min_df=2, sublinear_tf=True)
                xtr = vec.fit_transform(texts)
                xva = vec.transform(vtexts)
                for alpha in self._ALPHAS:
                    clf = MultinomialNB(alpha=alpha).fit(xtr, labels)
                    f1 = f1_score(val_df["label"], clf.predict(xva), average="macro")
                    tuning.append({"ngram": list(ngram), "alpha": alpha, "val_f1_macro": round(float(f1), 4)})
                    if metrics_callback:
                        metrics_callback({"type": "grid", "ngram": list(ngram), "alpha": alpha, "f1": float(f1),
                                          "ngrams": [list(n) for n in self._NGRAMS], "alphas": list(self._ALPHAS)})
                    if best["f1"] is None or f1 > best["f1"]:
                        best = {"ngram": ngram, "alpha": alpha, "f1": float(f1)}
            if metrics_callback:
                metrics_callback({"type": "grid_done", "ngram": list(best["ngram"]),
                                  "alpha": best["alpha"], "f1": best["f1"]})
            log.info("Naive Bayes tuning picked ngram=%s alpha=%s (val macro-F1=%.4f)",
                     best["ngram"], best["alpha"], best["f1"])

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=best["ngram"],
                                      min_df=2, sublinear_tf=True)),
            ("clf", MultinomialNB(alpha=best["alpha"])),
        ])
        self.pipeline.fit(texts, labels)
        elapsed = time.time() - start

        self.metadata = {
            "model_name": "naive_bayes",
            "model_version": "2.0",
            "dataset_hash": dataset_hash,
            "training_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "random_seed": random_seed,
            "training_samples": len(train_df),
            "training_seconds": round(elapsed, 2),
            "fine_tuned": True,
            "ngram_range": list(best["ngram"]),
            "alpha": best["alpha"],
            "val_macro_f1": best["f1"],
            "tuning": tuning,
            "temperature": 1.0,
        }
        log.info("Naive Bayes trained on %d samples in %.2fs", len(train_df), elapsed)

    # ---------------------------------------------------------------
    # Inference (batched; probabilities are temperature-calibrated)
    # ---------------------------------------------------------------
    @property
    def temperature(self) -> float:
        return float(self.metadata.get("temperature", 1.0) or 1.0)

    def predict_logits_batch(self, texts: list) -> np.ndarray:
        """Log-probabilities as logits, columns ordered as config.CLASS_LABELS."""
        if self.pipeline is None:
            raise RuntimeError("Naive Bayes model is not loaded/trained")
        cleaned = [clean_for_classical_model(t) for t in texts]
        proba = self.pipeline.predict_proba(cleaned)
        order = [list(self.pipeline.classes_).index(c) for c in config.CLASS_LABELS]
        return np.log(proba[:, order] + 1e-12)

    def predict_proba_batch(self, texts: list, calibrated: bool = True) -> np.ndarray:
        logits = self.predict_logits_batch(texts)
        return softmax(logits / (self.temperature if calibrated else 1.0))

    def _to_dicts(self, probs: np.ndarray) -> list:
        out = []
        for row in probs:
            i = int(row.argmax())
            out.append({
                "label": config.CLASS_LABELS[i],
                "confidence": float(row[i]),
                "distribution": {c: float(p) for c, p in zip(config.CLASS_LABELS, row)},
            })
        return out

    def predict(self, text: str) -> dict:
        return self._to_dicts(self.predict_proba_batch([text]))[0]

    def predict_batch(self, texts: list) -> list:
        return self._to_dicts(self.predict_proba_batch(list(texts))) if texts else []

    # ---------------------------------------------------------------
    # Persistence
    # ---------------------------------------------------------------
    def save_metadata(self) -> None:
        """Persist metadata only (e.g. after calibration) - no retraining."""
        METADATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

    def save(self) -> None:
        if self.pipeline is None:
            raise RuntimeError("Nothing to save - model not trained")
        MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, MODEL_FILE)
        self.save_metadata()
        log.info("Naive Bayes pipeline saved to %s", MODEL_FILE)

    def load(self) -> bool:
        if not MODEL_FILE.exists():
            return False
        self.pipeline = joblib.load(MODEL_FILE)
        if METADATA_FILE.exists():
            with open(METADATA_FILE, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        log.info("Naive Bayes pipeline loaded from %s", MODEL_FILE)
        return True

    def is_compatible_with(self, dataset_hash: str) -> bool:
        return self.metadata.get("dataset_hash") == dataset_hash

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None
