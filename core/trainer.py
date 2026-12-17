"""
core/trainer.py

Orchestrates the three primary models (Naive Bayes, BERT, FinBERT):
  - startup check: is a compatible saved model available? load it.
  - explicit (re)training against the current dataset split.
  - dataset-hash based staleness detection so a stale model is never
    silently used after the dataset changes.

Does not touch the GUI. Callers (typically core/workers.py) drive this
from a background thread and report progress via callbacks.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import config
from core.dataset import DatasetSplits
from models.naive_bayes_model import NaiveBayesModel
from models.bert_model import BertModel
from models.finbert_model import FinBertModel
from models.ensemble import EnsembleModel
from logger import get_logger

log = get_logger(__name__)


class TrainingCancelled(Exception):
    """Raised from a progress callback to stop fine-tuning early. The
    trainer discards the half-trained in-memory model and re-raises so
    it is never mistaken for the 'pretrained fallback' path."""


@dataclass
class ModelStatus:
    name: str
    loaded: bool
    fine_tuned: bool
    stale: bool
    device: Optional[str] = None
    training_timestamp: Optional[str] = None
    dataset_hash: Optional[str] = None
    error: Optional[str] = None


class ModelRegistry:
    """Holds the live instances of the three primary models plus VADER,
    and knows how to load/train/evaluate them consistently."""

    def __init__(self):
        self.naive_bayes = NaiveBayesModel()
        self.bert = BertModel()
        self.finbert = FinBertModel()
        self.ensemble = EnsembleModel(self.core_models)

    @property
    def core_models(self) -> dict:
        return {"Naive Bayes": self.naive_bayes, "BERT": self.bert, "FinBERT": self.finbert}

    # ------------------------------------------------------------
    # Startup: load whatever is already trained and compatible.
    # ------------------------------------------------------------
    def load_available(self, dataset_hash: str) -> dict:
        statuses = {}
        self.ensemble.load_weights()

        nb_loaded = self.naive_bayes.load()
        statuses["naive_bayes"] = ModelStatus(
            name="Naive Bayes",
            loaded=nb_loaded,
            fine_tuned=nb_loaded,
            stale=nb_loaded and not self.naive_bayes.is_compatible_with(dataset_hash),
            training_timestamp=self.naive_bayes.metadata.get("training_timestamp"),
            dataset_hash=self.naive_bayes.metadata.get("dataset_hash"),
        )

        bert_loaded = self.bert.load_fine_tuned()
        statuses["bert"] = ModelStatus(
            name="BERT",
            loaded=bert_loaded,
            fine_tuned=bert_loaded and self.bert.is_fine_tuned,
            stale=bert_loaded and not self.bert.is_compatible_with(dataset_hash),
            device=self.bert.device_name,
            training_timestamp=self.bert.metadata.get("training_timestamp"),
            dataset_hash=self.bert.metadata.get("dataset_hash"),
        )

        finbert_loaded = self.finbert.load_fine_tuned()
        statuses["finbert"] = ModelStatus(
            name="FinBERT",
            loaded=finbert_loaded,
            fine_tuned=finbert_loaded and self.finbert.is_fine_tuned,
            stale=finbert_loaded and not self.finbert.is_compatible_with(dataset_hash),
            device=self.finbert.device_name,
            training_timestamp=self.finbert.metadata.get("training_timestamp"),
            dataset_hash=self.finbert.metadata.get("dataset_hash"),
        )

        for key, status in statuses.items():
            if not status.loaded:
                log.info("%s: no compatible saved model found", status.name)
            elif status.stale:
                log.warning(
                    "%s: saved model is STALE relative to current dataset", status.name
                )

        return statuses

    # ------------------------------------------------------------
    # Explicit training
    # ------------------------------------------------------------
    def train_naive_bayes(self, splits: DatasetSplits, dataset_hash: str, metrics_callback=None) -> None:
        self.naive_bayes.train(splits.train, dataset_hash, val_df=splits.val,
                               metrics_callback=metrics_callback)
        self.naive_bayes.save()

    def train_bert(
        self, splits: DatasetSplits, dataset_hash: str,
        progress_callback: Optional[Callable] = None, **train_kwargs,
    ) -> None:
        try:
            self.bert.fine_tune(
                splits.train, splits.val, dataset_hash,
                progress_callback=progress_callback, **train_kwargs,
            )
            self.bert.save()
        except TrainingCancelled:
            log.info("bert fine-tuning cancelled by user - discarding partial weights")
            self.bert.model = None
            self.bert.metadata = {}
            raise
        except Exception:
            log.exception("BERT fine-tuning failed - falling back to pretrained")
            self.bert.load_pretrained()
            self.bert.metadata["fine_tuned"] = False
            self.bert.metadata["fallback_reason"] = "fine_tuning_failed"

    def train_finbert(
        self, splits: DatasetSplits, dataset_hash: str,
        progress_callback: Optional[Callable] = None, **train_kwargs,
    ) -> None:
        try:
            self.finbert.fine_tune(
                splits.train, splits.val, dataset_hash,
                progress_callback=progress_callback, **train_kwargs,
            )
            self.finbert.save()
        except TrainingCancelled:
            log.info("finbert fine-tuning cancelled by user - discarding partial weights")
            self.finbert.model = None
            self.finbert.metadata = {}
            raise
        except Exception:
            log.exception("FinBERT fine-tuning failed - falling back to pretrained")
            self.finbert.load_pretrained()
            self.finbert.metadata["fine_tuned"] = False
            self.finbert.metadata["fallback_reason"] = "fine_tuning_failed"

    def train_all(
        self, splits: DatasetSplits, dataset_hash: str,
        progress_callback: Optional[Callable] = None,
    ) -> None:
        self.train_naive_bayes(splits, dataset_hash)
        self.train_bert(splits, dataset_hash, progress_callback=progress_callback)
        self.train_finbert(splits, dataset_hash, progress_callback=progress_callback)

    @property
    def all_loaded(self) -> bool:
        return (
            self.naive_bayes.is_loaded
            and self.bert.is_loaded
            and self.finbert.is_loaded
        )
