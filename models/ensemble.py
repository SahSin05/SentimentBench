"""models/ensemble.py

Soft-voting ensemble of the three primary models: a weighted average of
their *calibrated* class probabilities. Weights are proportional to each
member's macro-F1 on the VALIDATION split (set by core/calibrate.py),
never the test set. Nothing is trained here - it only combines the
members, so it is always labelled "Ensemble" and kept separate from the
three-model comparison logic (it cannot win "best single model").
"""

import json
from typing import Dict, Optional

import numpy as np

import config
from logger import get_logger

log = get_logger(__name__)

WEIGHTS_FILE = config.TRAINED_MODEL_PATH / "ensemble.json"


class EnsembleModel:
    name = "Ensemble"

    def __init__(self, members: Dict[str, object]):
        self.members = members
        self.weights = {k: 1.0 for k in members}
        self.dataset_hash: Optional[str] = None
        self.load_weights()

    # ---- weights ----
    def load_weights(self) -> bool:
        if not WEIGHTS_FILE.exists():
            return False
        try:
            data = json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))
            w = data.get("weights", {})
            if set(w) >= set(self.members):
                self.weights = {k: float(w[k]) for k in self.members}
                self.dataset_hash = data.get("dataset_hash")
                return True
        except Exception:  # noqa: BLE001
            log.exception("Could not read ensemble weights")
        return False

    def set_weights(self, weights: Dict[str, float], dataset_hash: str) -> None:
        total = sum(max(v, 1e-6) for v in weights.values())
        self.weights = {k: max(v, 1e-6) / total for k, v in weights.items()}
        self.dataset_hash = dataset_hash
        WEIGHTS_FILE.write_text(json.dumps(
            {"weights": self.weights, "dataset_hash": dataset_hash,
             "method": "validation macro-F1, normalised"}, indent=2), encoding="utf-8")

    # ---- inference ----
    def combine(self, probs_by_name: Dict[str, np.ndarray]) -> np.ndarray:
        names = [n for n in self.members if n in probs_by_name]
        if not names:
            raise RuntimeError("No member probabilities to combine")
        w = np.array([self.weights.get(n, 1.0) for n in names], dtype=np.float64)
        w = w / w.sum()
        return sum(wi * probs_by_name[n] for wi, n in zip(w, names))

    def predict_proba_batch(self, texts: list) -> np.ndarray:
        probs = {n: m.predict_proba_batch(texts) for n, m in self.members.items() if m.is_loaded}
        return self.combine(probs)

    @staticmethod
    def to_dicts(probs: np.ndarray) -> list:
        out = []
        for row in probs:
            i = int(row.argmax())
            out.append({"label": config.CLASS_LABELS[i], "confidence": float(row[i]),
                        "distribution": {c: float(p) for c, p in zip(config.CLASS_LABELS, row)}})
        return out

    def predict(self, text: str) -> dict:
        return self.to_dicts(self.predict_proba_batch([text]))[0]

    def predict_batch(self, texts: list) -> list:
        return self.to_dicts(self.predict_proba_batch(list(texts))) if texts else []

    @property
    def is_loaded(self) -> bool:
        return all(m.is_loaded for m in self.members.values())
