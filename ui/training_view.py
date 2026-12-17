"""ui/training_view.py - Dataset & Training tab: dataset inspection,
split/seed/device display, per-model training status, and the buttons
that drive the whole training/evaluation workflow."""

import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QProgressBar,
    QTextEdit, QScrollArea, QSpinBox, QDoubleSpinBox, QComboBox
)

import config
from ui import theme
from ui.widgets import label, chip, button, tone, Card, StatTile
from ui.training_dashboard import TrainingDashboard, ShowcaseWindow


def _fmt_secs(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 60}m {s % 60:02d}s" if s >= 60 else f"{s}s"


class TrainingView(QWidget):
    # Callbacks wired by main_window
    on_load_dataset = None
    on_train_models = None
    on_evaluate_models = None
    on_load_saved_models = None
    on_retrain_models = None
    on_run_pipeline = None
    on_recalibrate = None
    on_cancel = None
    on_browse_dataset = None

    def __init__(self):
        super().__init__()
        self._t0 = None
        self._busy = False
        self._step0 = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        root = QVBoxLayout(inner)
        root.setSpacing(12)
        scroll.setWidget(inner)
        outer.addWidget(scroll)

        # ---------------- primary action row ----------------
        action_card = Card()
        al = QVBoxLayout(action_card)
        al.setContentsMargins(16, 12, 16, 12)
        top = QHBoxLayout()
        top.addWidget(label("Workflow", "h2"))
        top.addStretch()
        self.pipeline_btn = button("▶  Run full pipeline", None,
                                   "Load dataset → train (or reuse saved) models → evaluate, in one click")
        self.cancel_btn = button("■  Cancel", "danger", "Stop after the current training step")
        self.cancel_btn.hide()
        top.addWidget(self.pipeline_btn)
        top.addWidget(self.cancel_btn)
        al.addLayout(top)
        al.addWidget(label(
            "Training never starts automatically. Saved models are reused until you retrain or the dataset changes.",
            "faint"))
        btn_row = QHBoxLayout()
        self.load_dataset_btn = button("Load dataset", "secondary")
        self.train_btn = button("Train models", "secondary")
        self.retrain_btn = button("Retrain from scratch", "secondary")
        self.load_saved_btn = button("Load saved models", "secondary")
        self.evaluate_btn = button("Evaluate models", "secondary")
        self.recalibrate_btn = button("Recalibrate && evaluate", "secondary",
                                      "Refit the confidence calibration on the validation split, then evaluate")
        for b in (self.load_dataset_btn, self.train_btn, self.retrain_btn,
                  self.load_saved_btn, self.evaluate_btn, self.recalibrate_btn):
            btn_row.addWidget(b)
        btn_row.addStretch()
        al.addLayout(btn_row)
        root.addWidget(action_card)

        self.pipeline_btn.clicked.connect(lambda: self.on_run_pipeline and self.on_run_pipeline())
        self.cancel_btn.clicked.connect(lambda: self.on_cancel and self.on_cancel())
        self.load_dataset_btn.clicked.connect(lambda: self.on_load_dataset and self.on_load_dataset())
        self.train_btn.clicked.connect(lambda: self.on_train_models and self.on_train_models())
        self.evaluate_btn.clicked.connect(lambda: self.on_evaluate_models and self.on_evaluate_models())
        self.load_saved_btn.clicked.connect(lambda: self.on_load_saved_models and self.on_load_saved_models())
        self.retrain_btn.clicked.connect(lambda: self.on_retrain_models and self.on_retrain_models())
        self.recalibrate_btn.clicked.connect(lambda: self.on_recalibrate and self.on_recalibrate())

        # ---------------- live dashboard ----------------
        dash_row = QHBoxLayout()
        dash_row.addWidget(label("Live training dashboard", "h2"))
        dash_row.addStretch()
        self.showcase_btn = button("⛶  Showcase mode", "secondary",
                                   "Full-screen presentation view that mirrors the live run (Esc to exit)")
        self.showcase_btn.clicked.connect(self._open_showcase)
        dash_row.addWidget(self.showcase_btn)
        root.addLayout(dash_row)
        self.dashboard = TrainingDashboard()
        root.addWidget(self.dashboard)
        self._showcase = None

        # ---------------- hyper-parameters ----------------
        hp_box = QGroupBox("Fine-tuning hyper-parameters (BERT / FinBERT)")
        hp = QGridLayout(hp_box)
        hp.setHorizontalSpacing(14)
        self.epochs_spin = QSpinBox(); self.epochs_spin.setRange(1, 10); self.epochs_spin.setValue(config.EPOCHS)
        self.batch_combo = QComboBox(); self.batch_combo.addItems(["8", "16", "32", "64"])
        self.batch_combo.setCurrentText(str(config.BATCH_SIZE))
        self.lr_spin = QDoubleSpinBox(); self.lr_spin.setDecimals(6); self.lr_spin.setRange(1e-6, 1e-3)
        self.lr_spin.setSingleStep(5e-6); self.lr_spin.setValue(config.LEARNING_RATE)
        self.len_spin = QSpinBox(); self.len_spin.setRange(32, 256); self.len_spin.setSingleStep(16)
        self.len_spin.setValue(config.MAX_TOKEN_LENGTH)
        self.patience_spin = QSpinBox(); self.patience_spin.setRange(0, 5); self.patience_spin.setValue(config.EARLY_STOP_PATIENCE)
        self.patience_spin.setToolTip("Stop after this many epochs without validation macro-F1 improvement (0 = never)")
        for col, (text, w) in enumerate((("Epochs", self.epochs_spin), ("Batch size", self.batch_combo),
                                         ("Learning rate", self.lr_spin), ("Max tokens", self.len_spin),
                                         ("Early-stop patience", self.patience_spin))):
            hp.addWidget(label(text, "stat-title"), 0, col)
            hp.addWidget(w, 1, col)
        hp.addWidget(label("Naive Bayes tunes its own n-grams and smoothing on the validation split. "
                           "The best-validation epoch is the one that gets kept and saved.", "faint", wrap=True), 2, 0, 1, 5)
        root.addWidget(hp_box)
        # ---------------- dataset ----------------
        dataset_box = QGroupBox("Dataset")
        dl = QVBoxLayout(dataset_box)
        self.dataset_path_label = label(f"{config.DATASET_PATH}", "mono")
        self.dataset_path_label.setStyleSheet("font-size: 11px;")
        self.dataset_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        dl.addWidget(self.dataset_path_label)
        browse_row = QHBoxLayout()
        self.browse_btn = button("Choose dataset file…", "secondary",
                                 "Pick any CSV with a text/headline column and a sentiment/label column")
        self.browse_btn.clicked.connect(lambda: self.on_browse_dataset and self.on_browse_dataset())
        browse_row.addWidget(self.browse_btn)
        browse_row.addWidget(label("Labels: positive / neutral / negative (bullish/bearish auto-mapped).", "faint"))
        browse_row.addStretch()
        dl.addLayout(browse_row)
        self.dataset_banner = label("", "banner", wrap=True)
        self.dataset_banner.hide()
        dl.addWidget(self.dataset_banner)
        tiles = QGridLayout()
        tiles.setSpacing(10)
        self.records_tile = StatTile("Records")
        self.missing_tile = StatTile("Missing / dupes")
        self.cols_tile = StatTile("Text / label columns")
        self.cols_tile.value_lbl.setStyleSheet("font-size: 15px;")
        for i, t in enumerate((self.records_tile, self.missing_tile, self.cols_tile)):
            tiles.addWidget(t, 0, i)
        dl.addLayout(tiles)
        self.class_row = QHBoxLayout()
        self.class_row.addWidget(label("Classes:", "muted"))
        self._class_chips = []
        self.class_row.addStretch()
        dl.addLayout(self.class_row)
        self.hash_lbl = label("", "faint")
        dl.addWidget(self.hash_lbl)
        root.addWidget(dataset_box)

        # ---------------- split / device ----------------
        split_box = QGroupBox("Split / seed / device")
        sl = QHBoxLayout(split_box)
        self.split_tile = StatTile("Train / Val / Test", "-- / -- / --")
        self.split_tile.value_lbl.setStyleSheet("font-size: 17px;")
        self.seed_tile = StatTile("Random seed", str(config.RANDOM_SEED))
        self.device_tile = StatTile("Device", "--")
        for t in (self.split_tile, self.seed_tile, self.device_tile):
            sl.addWidget(t, 1)
        root.addWidget(split_box)

        # ---------------- model status ----------------
        models_box = QGroupBox("Model status")
        ml = QGridLayout(models_box)
        ml.setHorizontalSpacing(12)
        self.model_status = {}
        for r, (key, name) in enumerate((("naive_bayes", "Naive Bayes"), ("bert", "BERT"),
                                         ("finbert", "FinBERT"))):
            n = label(name)
            n.setStyleSheet(f"font-weight: 700; border-left: 4px solid {theme.MODEL_COLORS[name]}; padding-left: 8px;")
            n.setFixedWidth(120)
            c = chip("not checked")
            d = label("", "faint")
            ml.addWidget(n, r, 0)
            ml.addWidget(c, r, 1)
            ml.addWidget(d, r, 2)
            ml.setColumnStretch(2, 1)
            self.model_status[key] = (c, d)
        root.addWidget(models_box)

        # ---------------- progress ----------------
        progress_box = QGroupBox("Progress")
        pl = QVBoxLayout(progress_box)
        self.stage_label = label("Idle.", "muted")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFormat("%p%")
        self.eta_label = label("", "faint")
        pl.addWidget(self.stage_label)
        pl.addWidget(self.progress_bar)
        pl.addWidget(self.eta_label)
        root.addWidget(progress_box)

        # ---------------- log ----------------
        log_box = QGroupBox("Log")
        ll = QVBoxLayout(log_box)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(110)
        self.log_view.setMaximumHeight(170)
        ll.addWidget(self.log_view)
        clear = button("Clear log", "ghost")
        clear.clicked.connect(self.log_view.clear)
        ll.addWidget(clear, alignment=Qt.AlignRight)
        root.addWidget(log_box)
        root.addStretch()

        self.set_state(dataset_loaded=False, models_ready=False, busy=False)

    # -----------------------------------------------------------
    def append_log(self, message: str):
        self.log_view.append(f"[{time.strftime('%H:%M:%S')}] {message}")

    def show_dataset_problem(self, message: str):
        self.dataset_banner.setText(message)
        self.dataset_banner.show()

    def show_dataset_report(self, report):
        self.dataset_path_label.setText(str(report.path))
        if not report.is_valid:
            self.show_dataset_problem(f"Invalid dataset: {report.error}")
            return
        self.dataset_banner.hide()
        self.records_tile.set_value(f"{report.total_records:,}")
        bad = report.missing_values + report.duplicate_rows + report.malformed_records
        self.missing_tile.set_value(
            f"{report.missing_values} / {report.duplicate_rows}",
            "warn" if bad else "pos",
            sub=f"malformed: {report.malformed_records}")
        self.cols_tile.set_value(f"{report.text_column} / {report.label_column}")
        for c in self._class_chips:
            c.deleteLater()
        self._class_chips = []
        for cls, count in report.class_distribution.items():
            tn = {"positive": "pos", "negative": "neg"}.get(str(cls).lower())
            c = chip(f"{cls}: {count:,}", tn)
            self.class_row.insertWidget(self.class_row.count() - 1, c)
            self._class_chips.append(c)
        self.hash_lbl.setText(f"Content hash: {report.dataset_hash}")

    def show_splits(self, splits):
        self.split_tile.set_value(f"{len(splits.train):,} / {len(splits.val):,} / {len(splits.test):,}")
        self.seed_tile.set_value(str(splits.random_seed))

    def show_device(self, device_name: str):
        self.device_tile.set_value(device_name, "pos" if "cuda" in device_name.lower()
                                   or "gpu" in device_name.lower() else None)

    def show_model_statuses(self, statuses: dict):
        for key, status in statuses.items():
            pair = self.model_status.get(key)
            if pair is None:
                continue
            c, d = pair
            if not status.loaded:
                c.setText("NOT LOADED")
                tone(c, None)
                d.setText("Train (or load saved) to create")
            elif status.stale:
                c.setText("STALE")
                tone(c, "warn")
                d.setText("Dataset changed since training — retrain recommended")
            elif status.fine_tuned:
                c.setText("FINE-TUNED")
                tone(c, "pos")
                d.setText(f"trained {status.training_timestamp or 'n/a'}")
            else:
                c.setText("PRETRAINED ONLY")
                tone(c, "warn")
                d.setText("NOT fine-tuned on this dataset")

    # -----------------------------------------------------------
    def set_state(self, dataset_loaded: bool, models_ready: bool, busy: bool):
        """Single place that decides which buttons are usable."""
        self._busy = busy
        self.pipeline_btn.setEnabled(not busy)
        self.load_dataset_btn.setEnabled(not busy)
        self.train_btn.setEnabled(not busy)
        self.retrain_btn.setEnabled(not busy and dataset_loaded)
        self.load_saved_btn.setEnabled(not busy)
        self.evaluate_btn.setEnabled(not busy and models_ready and dataset_loaded)
        self.recalibrate_btn.setEnabled(not busy and models_ready and dataset_loaded)
        for w in (self.epochs_spin, self.batch_combo, self.lr_spin, self.len_spin, self.patience_spin):
            w.setEnabled(not busy)
        self.retrain_btn.setToolTip("" if dataset_loaded else "Load the dataset first")
        self.evaluate_btn.setToolTip(
            "" if (models_ready and dataset_loaded)
            else "Needs the dataset loaded and all three models trained or loaded")
        self.cancel_btn.setVisible(busy)
        self.pipeline_btn.setVisible(not busy)

    def _open_showcase(self):
        self._showcase = ShowcaseWindow(self.dashboard)
        self._showcase.showFullScreen()

    def get_hparams(self) -> dict:
        return {"epochs": self.epochs_spin.value(), "batch_size": int(self.batch_combo.currentText()),
                "learning_rate": self.lr_spin.value(), "max_length": self.len_spin.value(),
                "patience": self.patience_spin.value()}

    def set_training_active(self, active: bool):
        self.cancel_btn.setEnabled(True)
        if active:
            self._t0 = time.time()
            self.progress_bar.setRange(0, 0)  # busy
            self.eta_label.setText("")
        else:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.eta_label.setText("")
            self.stage_label.setText("Idle.")

    def update_progress(self, model_name, epoch, total_epochs, step, total_steps, loss):
        self.progress_bar.setRange(0, 100)
        pct = int(100 * step / max(total_steps, 1))
        self.progress_bar.setValue(pct)
        self.stage_label.setText(
            f"{model_name}: epoch {epoch}/{total_epochs}  ·  step {step}/{total_steps}  ·  loss {loss:.4f}")
        # _step0 is reset by set_stage() each time a new model starts
        if self._step0 is None:
            self._step0 = time.time()
        elapsed = time.time() - self._step0
        if step > 3 and elapsed > 0:
            remaining = elapsed / step * (total_steps - step)
            self.eta_label.setText(f"elapsed {_fmt_secs(elapsed)}  ·  about {_fmt_secs(remaining)} left for {model_name}")

    def set_stage(self, text: str):
        self.stage_label.setText(text)
        self._step0 = time.time()
        self.append_log(text)
