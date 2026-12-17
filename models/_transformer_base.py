"""
models/_transformer_base.py

Shared logic for the two transformer models (BERT, FinBERT). Not one of
the three "primary models" files itself - bert_model.py and
finbert_model.py subclass this and only differ in model id, save
directory, and the label mapping of their pretrained checkpoint.

Handles:
  - device selection (CPU/GPU) with clear reporting
  - loading a pretrained checkpoint from Hugging Face
  - fine-tuning on the labelled dataset (when feasible)
  - saving/loading a fine-tuned checkpoint locally
  - clearly distinguishing pretrained vs fine-tuned vs evaluated state
  - inference with confidence scores
"""

import json
import time
from pathlib import Path
from typing import Optional

import copy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

import config
from core.calibration import softmax
from core.preprocessing import light_clean_for_transformer
from logger import get_logger

log = get_logger(__name__)


class _HeadlineDataset(Dataset):
    """Pre-tokenised (no padding). Batches are padded to their own longest
    sequence by `_make_collate`, which is several times faster than
    padding every headline to max_length."""

    def __init__(self, texts, labels, tokenizer, max_length):
        enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.enc = enc
        self.labels = [int(x) for x in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.enc.items()}
        item["labels"] = self.labels[idx]
        return item


def _make_collate(tokenizer):
    def collate(batch):
        labels = torch.tensor([b.pop("labels") for b in batch], dtype=torch.long)
        out = tokenizer.pad(batch, return_tensors="pt")
        out["labels"] = labels
        return out
    return collate


class TransformerSentimentModel:
    """Base class. Subclasses set: display_name, hf_model_id, save_dir."""

    display_name = "Transformer"
    hf_model_id = ""
    save_dir: Path = None
    # Label set the application uses everywhere (must match dataset labels).
    label_set = config.CLASS_LABELS

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metadata: dict = {"fine_tuned": False}
        self.label2id = {lbl: i for i, lbl in enumerate(self.label_set)}
        self.id2label = {i: lbl for lbl, i in self.label2id.items()}

    @property
    def device_name(self) -> str:
        return "CUDA/GPU" if self.device.type == "cuda" else "CPU"

    # ---------------------------------------------------------------
    # Loading a pretrained checkpoint (starting point, before any
    # fine-tuning has happened / when fine-tuning is not feasible).
    # ---------------------------------------------------------------
    def load_pretrained(self) -> None:
        log.info("Loading pretrained %s (%s) on %s",
                  self.display_name, self.hf_model_id, self.device_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.hf_model_id,
            num_labels=len(self.label_set),
            ignore_mismatched_sizes=True,
            # Explicitly disabled: transformers' default fast-load path
            # (on by default whenever `accelerate` is installed) can, when
            # combined with ignore_mismatched_sizes's on-the-fly weight
            # resizing, leave the resized classifier head on a different
            # device than the rest of the checkpoint. The plain full
            # materialize-then-.to(device) path below is what keeps the
            # whole model on one consistent device.
            low_cpu_mem_usage=False,
        )
        self.model = self.model.to(self.device)
        self._assert_single_device()
        self.model.eval()
        self.metadata = {
            "model_name": self.display_name.lower().replace(" ", "_"),
            "hf_model_id": self.hf_model_id,
            "fine_tuned": False,
            "device": self.device_name,
            "loaded_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

    # ---------------------------------------------------------------
    # Fine-tuning on the labelled dataset (real labels only).
    # ---------------------------------------------------------------
    def fine_tune(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        dataset_hash: str,
        epochs: int = config.EPOCHS,
        batch_size: int = config.BATCH_SIZE,
        learning_rate: float = config.LEARNING_RATE,
        max_length: int = config.MAX_TOKEN_LENGTH,
        random_seed: int = config.RANDOM_SEED,
        progress_callback=None,
        patience: int = config.EARLY_STOP_PATIENCE,
        warmup_ratio: float = config.WARMUP_RATIO,
        fp16: bool = True,
        metrics_callback=None,
    ) -> None:
        """
        progress_callback(epoch, total_epochs, step, total_steps, loss)
        may be provided by the caller (e.g. a QThread worker) to report
        progress back to the GUI without blocking it.

        v3 training loop: dynamic padding, mixed precision on CUDA, linear
        warm-up + decay, validation macro-F1 after every epoch, early
        stopping, and the BEST epoch's weights are restored at the end
        (the old loop silently kept the last epoch even if it was worse).
        """
        torch.manual_seed(random_seed)

        if self.tokenizer is None or self.model is None:
            self.load_pretrained()

        train_texts = train_df["text"].map(light_clean_for_transformer)
        train_labels = train_df["label"].map(self.label2id)
        val_texts = val_df["text"].map(light_clean_for_transformer)
        val_labels = val_df["label"].map(self.label2id)

        train_ds = _HeadlineDataset(train_texts, train_labels, self.tokenizer, max_length)
        val_ds = _HeadlineDataset(val_texts, val_labels, self.tokenizer, max_length)
        collate = _make_collate(self.tokenizer)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
        val_loader = DataLoader(val_ds, batch_size=max(batch_size, 32), shuffle=False, collate_fn=collate)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(warmup_ratio * total_steps), num_training_steps=total_steps
        )
        use_amp = bool(fp16 and self.device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        self.model.train()
        start = time.time()
        global_step = 0
        history, best_f1, best_epoch, best_state, bad = [], -1.0, 0, None, 0

        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch in train_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = self.model(**batch).loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                epoch_loss += loss.item()
                global_step += 1
                if progress_callback:
                    progress_callback(epoch + 1, epochs, global_step, total_steps, loss.item())
                if metrics_callback:
                    metrics_callback({
                        "type": "step", "epoch": epoch + 1, "epochs": epochs,
                        "step": global_step, "total_steps": total_steps,
                        "loss": loss.item(), "lr": scheduler.get_last_lr()[0],
                        "grad_norm": float(gnorm), "batch_size": int(batch["labels"].shape[0]),
                        "gpu_mb": (torch.cuda.memory_allocated() / 1048576) if use_amp else 0.0,
                    })

            avg_loss = epoch_loss / max(len(train_loader), 1)
            val_acc, val_f1, val_cm = self._val_metrics(val_loader, use_amp)
            if metrics_callback:
                metrics_callback({"type": "epoch", "epoch": epoch + 1, "epochs": epochs,
                                  "train_loss": avg_loss, "val_acc": val_acc, "val_macro_f1": val_f1,
                                  "confusion": val_cm, "labels": list(self.label_set)})
            history.append({"epoch": epoch + 1, "train_loss": round(avg_loss, 4),
                            "val_acc": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)})
            log.info("%s epoch %d/%d - avg_loss=%.4f val_acc=%.4f val_macro_f1=%.4f",
                     self.display_name, epoch + 1, epochs, avg_loss, val_acc, val_f1)

            if val_f1 > best_f1:
                best_f1, best_epoch, bad = val_f1, epoch + 1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if patience and bad >= patience:
                    log.info("%s early stopping after epoch %d (best was %d)",
                             self.display_name, epoch + 1, best_epoch)
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.to(self.device)
        elapsed = time.time() - start
        self.model.eval()

        self.metadata = {
            "model_name": self.display_name.lower().replace(" ", "_"),
            "hf_model_id": self.hf_model_id,
            "fine_tuned": True,
            "dataset_hash": dataset_hash,
            "training_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "random_seed": random_seed,
            "epochs": epochs,
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "val_macro_f1": round(best_f1, 4),
            "history": history,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "warmup_ratio": warmup_ratio,
            "patience": patience,
            "mixed_precision": use_amp,
            "max_token_length": max_length,
            "training_samples": len(train_df),
            "training_seconds": round(elapsed, 2),
            "device": self.device_name,
            "temperature": 1.0,
        }

    @torch.no_grad()
    def _val_metrics(self, val_loader, use_amp: bool = False):
        self.model.eval()
        preds, golds = [], []
        for batch in val_loader:
            labels = batch.pop("labels")
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = self.model(**batch).logits
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            golds.extend(labels.tolist())
        self.model.train()
        acc = float(np.mean(np.array(preds) == np.array(golds))) if golds else 0.0
        f1 = float(f1_score(golds, preds, average="macro")) if golds else 0.0
        n = len(self.id2label)
        cm = [[0] * n for _ in range(n)]
        for g, p in zip(golds, preds):
            cm[g][p] += 1
        return acc, f1, cm

    # ---------------------------------------------------------------
    # Inference
    # ---------------------------------------------------------------
    @property
    def temperature(self) -> float:
        return float(self.metadata.get("temperature", 1.0) or 1.0)

    @torch.no_grad()
    def predict_logits_batch(self, texts: list, batch_size: int = 32,
                             max_length: int = config.MAX_TOKEN_LENGTH) -> np.ndarray:
        """Raw logits (n, classes) in config.CLASS_LABELS order. Texts are
        length-sorted so each batch pads minimally, then restored to the
        caller's order."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError(f"{self.display_name} is not loaded")
        texts = [light_clean_for_transformer(t) for t in texts]
        if not texts:
            return np.zeros((0, len(self.label_set)))
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), self.model.config.num_labels), dtype=np.float64)
        self.model.eval()
        use_amp = self.device.type == "cuda"
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            enc = self.tokenizer([texts[j] for j in idx], truncation=True, padding=True,
                                 max_length=max_length, return_tensors="pt").to(self.device)
            try:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    logits = self.model(**enc).logits
            except RuntimeError as exc:
                if "same device" not in str(exc):
                    raise
                # Last-resort recovery for split-device checkpoints (see load_fine_tuned).
                log.warning("%s: split-device tensors detected mid-inference, re-syncing to %s",
                            self.display_name, self.device)
                self.model = self.model.to(self.device)
                logits = self.model(**enc).logits
            out[idx] = logits.float().cpu().numpy()
        return out

    def predict_proba_batch(self, texts: list, calibrated: bool = True) -> np.ndarray:
        logits = self.predict_logits_batch(texts)
        return softmax(logits / (self.temperature if calibrated else 1.0))

    def _to_dicts(self, probs: np.ndarray) -> list:
        out = []
        for row in probs:
            i = int(row.argmax())
            out.append({
                "label": self.id2label[i],
                "confidence": float(row[i]),
                "distribution": {self.id2label[k]: float(p) for k, p in enumerate(row)},
            })
        return out

    def predict(self, text: str, max_length: int = config.MAX_TOKEN_LENGTH) -> dict:
        return self._to_dicts(self.predict_proba_batch([text]))[0]

    def predict_batch(self, texts: list, batch_size: int = 32) -> list:
        texts = list(texts)
        return self._to_dicts(self.predict_proba_batch(texts)) if texts else []

    # ---------------------------------------------------------------
    # Persistence
    # ---------------------------------------------------------------
    def save_metadata(self) -> None:
        """Persist metadata only (e.g. after calibration) - no retraining."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        with open(self.save_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

    def save(self) -> None:
        if self.model is None:
            raise RuntimeError("Nothing to save - model not loaded/trained")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(self.save_dir)
        self.tokenizer.save_pretrained(self.save_dir)
        self.save_metadata()
        log.info("%s saved to %s", self.display_name, self.save_dir)

    def load_fine_tuned(self) -> bool:
        meta_file = self.save_dir / "metadata.json"
        if not (self.save_dir.exists() and meta_file.exists()):
            return False
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.save_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.save_dir,
                # See load_pretrained() for why this is forced off: without
                # it, a reloaded local checkpoint can end up split across
                # cuda:0/cpu even after an explicit .to(device) call.
                low_cpu_mem_usage=False,
            )
            self.model = self.model.to(self.device)
            self._assert_single_device()
            self.model.eval()
            with open(meta_file, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            log.info("%s loaded fine-tuned checkpoint from %s",
                      self.display_name, self.save_dir)
            return True
        except Exception:  # noqa: BLE001
            log.exception("Failed loading fine-tuned %s checkpoint", self.display_name)
            return False

    def _assert_single_device(self) -> None:
        """Defensive safety net: verify every parameter and buffer in the
        model actually ended up on self.device, and force any stragglers
        back onto it. Cheap (a handful of tensor .device checks) and
        guarantees predict() never hits a split-device RuntimeError even
        if a future transformers/accelerate version reintroduces this
        class of bug."""
        if self.model is None:
            return
        stray = [
            n for n, p in list(self.model.named_parameters()) + list(self.model.named_buffers())
            if p.device.type != self.device.type
        ]
        if stray:
            log.warning(
                "%s: %d tensor(s) were not on %s after load (%s...) - forcing them over",
                self.display_name, len(stray), self.device, ", ".join(stray[:3]),
            )
            self.model = self.model.to(self.device)

    def is_compatible_with(self, dataset_hash: str) -> bool:
        return self.metadata.get("dataset_hash") == dataset_hash

    @property
    def is_fine_tuned(self) -> bool:
        return bool(self.metadata.get("fine_tuned"))

    @property
    def is_loaded(self) -> bool:
        return self.model is not None
