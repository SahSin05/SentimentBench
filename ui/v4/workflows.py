"""ui/v4/workflows.py - dataset / training / evaluation / playground wiring carried over unchanged from v3.

Only the view hand-offs differ: results also go to the Hub, and the old tab switch becomes a workspace switch.
"""
import json
from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMessageBox

import config
from core import dataset as dataset_core
from core import comparator
from core.workers import (DatasetLoadWorker, TrainingWorker, EvaluationWorker, PlaygroundWorker, ExplainWorker)
from logger import get_logger

log = get_logger(__name__)
TAB_COMPARE = 2


class Workflows:
    def _startup_check(self):
        report = dataset_core.inspect_dataset()
        if report.is_valid:
            self.training_view.show_dataset_report(report)
            self.current_dataset_report = report
            self._last_statuses = self.registry.load_available(report.dataset_hash)
            self.training_view.show_model_statuses(self._last_statuses)
        else:
            self.training_view.show_dataset_problem(
                f"Dataset not found or invalid at startup: {report.error or 'unknown error'}. "
                f"Place your CSV at {config.DATASET_PATH} (or set SENTIMENTBENCH_DATASET_PATH) and click Load dataset."
            )

    # =================================================================
    # Dataset & Training tab wiring
    def _wire_training_tab(self):
        tv = self.training_view
        tv.on_load_dataset = self._load_dataset
        tv.on_train_models = lambda: self._train_models(retrain=False)
        tv.on_retrain_models = lambda: self._train_models(retrain=True)
        tv.on_evaluate_models = self._evaluate_models
        tv.on_recalibrate = lambda: self._evaluate_models(force_calibration=True)
        tv.on_load_saved_models = self._load_saved_models
        tv.on_run_pipeline = self._run_pipeline
        tv.on_cancel = self._cancel_training
        tv.on_browse_dataset = self._browse_dataset

    def _run_pipeline(self):
        """Dataset -> (train unless fresh models already loaded) -> evaluate."""
        self._pipeline_active = True
        self._refresh_state()
        self.training_view.append_log("Pipeline started.")
        if self.current_dataset_df is None:
            self._load_dataset()
        else:
            self._pipeline_after_dataset()

    def _pipeline_after_dataset(self):
        statuses = self._last_statuses
        fresh = self.registry.all_loaded and statuses and not any(s.stale for s in statuses.values())
        if fresh:
            self.training_view.append_log("Saved models are up to date — skipping training.")
            self._evaluate_models()
        else:
            self._train_models(retrain=False, force=True)

    def _end_pipeline(self):
        self._pipeline_active = False
        self._refresh_state()

    def _browse_dataset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose dataset CSV", str(self.dataset_path.parent),
                                              "CSV files (*.csv *.tsv *.txt)")
        if not path:
            return
        from pathlib import Path
        self.dataset_path = Path(path)
        self.settings.setValue("dataset_path", str(self.dataset_path))
        self.current_splits = None
        self.training_view.append_log(
            f"Dataset file set to {path}. Saved models were trained on a different dataset hash and will be "
            "marked stale; retraining overwrites them.")
        self._load_dataset()

    def _load_dataset(self):
        self.training_view.append_log("Loading dataset...")
        self.training_view.set_state(False, self.registry.all_loaded, True)
        worker = DatasetLoadWorker(self.dataset_path)
        worker.finished_ok.connect(self._on_dataset_loaded)
        worker.failed.connect(self._on_dataset_load_failed)
        self._run_worker(worker)

    def _on_dataset_loaded(self, df, report):
        self.current_dataset_df = df
        self.current_dataset_report = report
        self.settings.setValue("last_rows", int(len(df)))
        self.hub.dataset_info = (len(df), self.registry.bert.device_name)
        self.training_view.show_dataset_report(report)
        self.current_splits = dataset_core.make_splits(df, random_seed=config.RANDOM_SEED)
        self.training_view.show_splits(self.current_splits)
        self.training_view.append_log(f"Dataset loaded: {len(df):,} cleaned records.")
        self._last_statuses = self.registry.load_available(report.dataset_hash)
        self.training_view.show_model_statuses(self._last_statuses)
        if self._pipeline_active:
            self._pipeline_after_dataset()
        else:
            self._refresh_state()

    def _on_dataset_load_failed(self, error: str):
        self._pipeline_active = False
        self._refresh_state()
        QMessageBox.warning(self, "Dataset Error", error)
        self.training_view.append_log(f"ERROR loading dataset: {error}")

    def _load_saved_models(self):
        if self.current_dataset_report is None or not self.current_dataset_report.is_valid:
            QMessageBox.information(self, "Load dataset first",
                                    "Load the dataset before checking for saved models.")
            return
        self._last_statuses = self.registry.load_available(self.current_dataset_report.dataset_hash)
        self.training_view.show_model_statuses(self._last_statuses)
        self.training_view.append_log("Checked for saved models.")
        self._refresh_state()

    def _train_models(self, retrain: bool, force: bool = False):
        if self.current_dataset_df is None:
            # chain instead of making the user click twice
            self._pipeline_active = True
            self._load_dataset()
            return
        if self.current_splits is None:
            self.current_splits = dataset_core.make_splits(self.current_dataset_df)

        if not retrain and not force:
            statuses = self._last_statuses
            if self.registry.all_loaded and statuses and not any(s.stale for s in statuses.values()):
                reply = QMessageBox.question(
                    self, "Models already trained",
                    "Fresh trained models are already loaded. Train again anyway?\n"
                    "(This overwrites the saved models and can take a long time on CPU.)",
                )
                if reply != QMessageBox.Yes:
                    return

        self.training_view.set_state(True, self.registry.all_loaded, True)
        self.training_view.set_training_active(True)
        self.training_view.append_log("Retraining started..." if retrain else "Training started...")

        hp = self.training_view.get_hparams()
        self.training_view.append_log(
            f"Hyper-parameters: epochs={hp['epochs']}, batch={hp['batch_size']}, lr={hp['learning_rate']:g}, "
            f"max tokens={hp['max_length']}, early-stop patience={hp['patience']}")
        worker = TrainingWorker(
            self.registry, self.current_splits, self.current_dataset_report.dataset_hash, hparams=hp
        )
        worker.stage_changed.connect(self.training_view.set_stage)
        worker.progress.connect(self.training_view.update_progress)
        self.training_view.dashboard.reset()
        worker.metrics.connect(self.training_view.dashboard.feed)
        worker.finished_ok.connect(self._on_training_finished)
        worker.cancelled.connect(self._on_training_cancelled)
        worker.failed.connect(self._on_training_failed)
        self._training_worker = worker
        self._run_worker(worker)
        self.statusBar().showMessage("Training in progress — you can keep browsing other tabs.")

    def _cancel_training(self):
        if self._training_worker and self._training_worker.isRunning():
            self._training_worker.cancel()
            self.training_view.cancel_btn.setEnabled(False)
            self.training_view.append_log("Cancel requested — stopping after the current step...")

    def _on_training_finished(self, registry):
        self._training_worker = None
        self.training_view.set_training_active(False)
        self.training_view.append_log("Training complete.")
        # load_available reloads from disk; since we just trained in-memory
        # and saved, re-checking status against the freshly saved metadata
        # keeps the displayed state honest.
        self._last_statuses = self.registry.load_available(self.current_dataset_report.dataset_hash)
        self.training_view.show_model_statuses(self._last_statuses)
        self.statusBar().showMessage("Training complete", 5000)
        self._evaluate_models()

    def _on_training_cancelled(self):
        self._training_worker = None
        self._pipeline_active = False
        self.training_view.set_training_active(False)
        self.training_view.append_log("Training cancelled. Previously saved models (if any) were reloaded.")
        if self.current_dataset_report is not None:
            self._last_statuses = self.registry.load_available(self.current_dataset_report.dataset_hash)
            self.training_view.show_model_statuses(self._last_statuses)
        self.statusBar().showMessage("Training cancelled", 5000)
        self._refresh_state()

    def _on_training_failed(self, error: str):
        self._training_worker = None
        self._pipeline_active = False
        self.training_view.set_training_active(False)
        self._refresh_state()
        QMessageBox.warning(self, "Training Error", error)
        self.training_view.append_log(f"ERROR during training: {error}")

    def _evaluate_models(self, force_calibration: bool = False):
        if self.current_splits is None or not self.registry.all_loaded:
            self._pipeline_active = False
            self._refresh_state()
            QMessageBox.information(self, "Not ready",
                                    "Load the dataset and train/load all three models before evaluating.")
            return
        self.training_view.append_log("Evaluating models on held-out test set...")
        self.training_view.set_stage("Evaluating on the held-out test set...")
        self.training_view.progress_bar.setRange(0, 0)
        self.training_view.set_state(True, True, True)
        self.training_view.cancel_btn.setEnabled(False)
        worker = EvaluationWorker(self.registry, self.current_splits,
                                  self.current_dataset_report.dataset_hash, bool(force_calibration))
        worker.stage_changed.connect(self.training_view.set_stage)
        worker.stage_changed.connect(self.training_view.append_log)
        worker.finished_ok.connect(self._on_evaluation_finished)
        worker.failed.connect(self._on_evaluation_failed)
        self._run_worker(worker)

    def _after_evaluation_ui(self):
        self.training_view.progress_bar.setRange(0, 100)
        self.training_view.progress_bar.setValue(0)
        self.training_view.stage_label.setText("Idle.")
        self._pipeline_active = False
        self._refresh_state()

    def _on_evaluation_finished(self, results: dict, errors: dict, extras: dict = None):
        self.latest_evaluation_results = results
        self.latest_best_model_info = comparator.offline_best_model(results)
        self.comparison_view.display_results(results, self.latest_best_model_info, self.registry, errors, extras)
        self.hub.set_evaluation(results, extras, self.latest_best_model_info)
        import json
        self.settings.setValue("last_eval", json.dumps({
            n: {"f1": r.f1_macro, "acc": r.accuracy, "auc": r.roc_auc} for n, r in results.items() if r is not None}))
        if errors:
            for name, msg in errors.items():
                self.training_view.append_log(f"ERROR evaluating {name}: {msg}")
            failed_names = ", ".join(errors.keys())
            self.training_view.append_log(
                f"Evaluation complete with failures ({failed_names}). "
                f"See Model Comparison tab for details."
            )
        else:
            self.training_view.append_log("Evaluation complete. See Model Comparison tab.")
            self.statusBar().showMessage("Evaluation complete — opened Model Comparison", 5000)
            self.switch_workspace('Model Lab')
        self._after_evaluation_ui()

    # ---- Playground ----
    def _playground_analyze(self, lines: list):
        if not self.registry.all_loaded:
            self.playground_view.set_busy(False, "Models are not loaded yet — train or load them first.")
            return
        w = PlaygroundWorker(self.registry, lines)
        w.finished_ok.connect(self.playground_view.show_results)
        w.failed.connect(lambda e: self.playground_view.set_busy(False, f"Error: {e}"))
        self._playground_worker = w
        self._run_worker(w)

    def _playground_explain(self, text: str):
        if not self.registry.all_loaded:
            return
        w = ExplainWorker(self.registry, text)
        w.finished_ok.connect(self.playground_view.show_explanations)
        w.failed.connect(lambda e: self.playground_view.attr_view.setHtml(f"Could not explain: {e}"))
        self._explain_worker = w
        self._run_worker(w)

    def _on_evaluation_failed(self, error: str):
        self._after_evaluation_ui()
        QMessageBox.warning(self, "Evaluation Error", error)
        self.training_view.append_log(f"ERROR during evaluation: {error}")

    # =================================================================
    def _run_worker(self, worker):
        self._active_workers.append(worker)
        worker.finished.connect(lambda: self._cleanup_worker(worker))
        worker.start()

    def _cleanup_worker(self, worker):
        if worker in self._active_workers:
            self._active_workers.remove(worker)
        if worker is self._training_worker and not worker.isRunning():
            self._training_worker = None
        self._refresh_state()
