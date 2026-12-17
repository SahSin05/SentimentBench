"""
core/workers.py

QThread-based workers. Every operation that could block (dataset I/O,
model training, transformer inference, API calls) runs here, never
directly on the GUI thread. Each worker communicates back to the GUI
purely through Qt signals.
"""

import re

from PySide6.QtCore import QThread, Signal

import config
from core import dataset as dataset_core
from core import evaluator
from core import comparator
from core import news_api
from core import alpaca_data
from core import stock_search
from core import calibrate as calibrate_core
from core import audit as audit_core
from core import explain as explain_core
from core.trainer import ModelRegistry, TrainingCancelled
from models.vader_baseline import VaderBaseline
from logger import get_logger

log = get_logger(__name__)


def _company_terms(resolved) -> list:
    """Lower-case tokens that indicate a headline is about this company."""
    terms = set()
    if resolved.ticker:
        terms.add(resolved.ticker.lower())
    name = (resolved.company_name or "").lower()
    stop = {"inc", "corp", "corporation", "co", "ltd", "plc", "the", "company", "holdings", "group",
            "class", "common", "stock", "ordinary", "shares", "llc", "sa", "nv", "ag"}
    words = [w for w in re.sub(r"[^a-z0-9 ]+", " ", name).split() if w not in stop and len(w) > 2]
    if words:
        terms.add(words[0])
        if len(words) > 1:
            terms.add(" ".join(words[:2]))
    return sorted(terms)


class DatasetLoadWorker(QThread):
    finished_ok = Signal(object, object)   # (cleaned_df, report)
    failed = Signal(str)

    def __init__(self, path=None):
        super().__init__()
        self.path = path

    def run(self):
        try:
            df, report = dataset_core.load_clean_dataset(self.path)
            self.finished_ok.emit(df, report)
        except Exception as exc:  # noqa: BLE001
            log.exception("Dataset load failed")
            self.failed.emit(str(exc))


class TrainingWorker(QThread):
    progress = Signal(str, int, int, int, int, float)  # model_name, epoch, total_epochs, step, total_steps, loss
    stage_changed = Signal(str)  # human-readable stage description
    metrics = Signal(str, dict)   # (model_name, event) - drives the live training dashboard
    finished_ok = Signal(object)  # ModelRegistry
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, registry: ModelRegistry, splits, dataset_hash: str,
                 targets=("nb", "bert", "finbert"), hparams: dict = None):
        super().__init__()
        self.registry = registry
        self.splits = splits
        self.dataset_hash = dataset_hash
        self.targets = targets
        self.hparams = hparams or {}  # epochs / batch_size / learning_rate / max_length / patience
        self._cancelled = False

    def cancel(self):
        """Request a stop. Honoured between models AND on every
        fine-tuning step (via the progress callback)."""
        self._cancelled = True

    def _make_cb(self, name: str):
        def cb(epoch, total_epochs, step, total_steps, loss):
            if self._cancelled:
                raise TrainingCancelled()
            self.progress.emit(name, epoch, total_epochs, step, total_steps, loss)
        return cb

    def _make_mcb(self, name: str):
        def mcb(event: dict):
            self.metrics.emit(name, event)
        return mcb

    def run(self):
        try:
            if "nb" in self.targets:
                self.stage_changed.emit("Training Naive Bayes...")
                self.metrics.emit("Naive Bayes", {"type": "start", "n_train": len(self.splits.train),
                                                  "n_val": len(self.splits.val)})
                self.registry.train_naive_bayes(self.splits, self.dataset_hash,
                                                metrics_callback=self._make_mcb("Naive Bayes"))
                self.metrics.emit("Naive Bayes", {"type": "done"})

            if self._cancelled:
                self.cancelled.emit()
                return

            if "bert" in self.targets:
                self.stage_changed.emit("Fine-tuning BERT...")
                self.metrics.emit("BERT", {"type": "start", "n_train": len(self.splits.train),
                                           "n_val": len(self.splits.val)})
                self.registry.train_bert(self.splits, self.dataset_hash,
                                         progress_callback=self._make_cb("BERT"),
                                         metrics_callback=self._make_mcb("BERT"), **self.hparams)
                self.metrics.emit("BERT", {"type": "done"})

            if self._cancelled:
                self.cancelled.emit()
                return

            if "finbert" in self.targets:
                self.stage_changed.emit("Fine-tuning FinBERT...")
                self.metrics.emit("FinBERT", {"type": "start", "n_train": len(self.splits.train),
                                              "n_val": len(self.splits.val)})
                self.registry.train_finbert(self.splits, self.dataset_hash,
                                            progress_callback=self._make_cb("FinBERT"),
                                            metrics_callback=self._make_mcb("FinBERT"), **self.hparams)
                self.metrics.emit("FinBERT", {"type": "done"})

            self.stage_changed.emit("Training complete.")
            self.finished_ok.emit(self.registry)
        except TrainingCancelled:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            log.exception("Training failed")
            self.failed.emit(str(exc))


class EvaluationWorker(QThread):
    """Calibrate (once per dataset hash) -> leakage audit -> evaluate the
    three models + ensemble on the held-out test set."""
    finished_ok = Signal(dict, dict, dict)  # (results, errors, extras)
    stage_changed = Signal(str)
    failed = Signal(str)

    def __init__(self, registry: ModelRegistry, splits, dataset_hash: str = None, force_calibration: bool = False):
        super().__init__()
        self.registry = registry
        self.splits = splits
        self.dataset_hash = dataset_hash
        self.force_calibration = force_calibration

    def run(self):
        try:
            models = self.registry.core_models
            extras = {}
            if self.dataset_hash and (self.force_calibration or
                                      calibrate_core.needs_calibration(models, self.dataset_hash)):
                self.stage_changed.emit("Calibrating probabilities on the validation split...")
                extras["calibration"] = calibrate_core.calibrate_models(
                    models, self.registry.ensemble, self.splits.val, self.dataset_hash,
                    force=self.force_calibration, log_fn=self.stage_changed.emit)

            self.stage_changed.emit("Auditing train/test leakage...")
            mask = audit_core.near_duplicate_mask(self.splits.train["text"], self.splits.test["text"])
            extras["audit"] = {"near_duplicates": int(mask.sum()), "n_test": int(len(mask)),
                               "threshold": config.LEAKAGE_COSINE_THRESHOLD,
                               "pct": float(100 * mask.mean())}

            self.stage_changed.emit("Evaluating on the held-out test set (batched)...")
            outcome = evaluator.evaluate_all(models, self.splits.test, ensemble=self.registry.ensemble,
                                             clean_mask=~mask)
            extras["pairwise"] = outcome["pairwise"]
            extras["top_errors"] = outcome["top_errors"]
            extras["test_df"] = self.splits.test
            self.finished_ok.emit(outcome["results"], outcome["errors"], extras)
        except Exception as exc:  # noqa: BLE001
            log.exception("Evaluation failed")
            self.failed.emit(str(exc))


class LiveAnalysisWorker(QThread):
    """Resolves the ticker, then fetches market data + news + runs all
    models on the retrieved headlines - all off the GUI thread."""
    finished_ok = Signal(object, object, object)  # (resolved_symbol, market_result, live_comparison)
    news_error = Signal(str)
    market_error = Signal(str)
    stage_changed = Signal(str)
    failed = Signal(str)

    def __init__(self, registry: ModelRegistry, query: str,
                 chart_period: str = config.DEFAULT_CHART_PERIOD,
                 include_vader: bool = True):
        super().__init__()
        self.registry = registry
        self.query = query
        self.chart_period = chart_period
        self.include_vader = include_vader

    def run(self):
        try:
            self.stage_changed.emit(f"Resolving '{self.query}'...")
            resolved = stock_search.resolve(self.query)
            if not resolved.ok:
                self.failed.emit(resolved.error or "Could not resolve symbol.")
                return

            self.stage_changed.emit(f"Fetching {resolved.ticker} market data...")
            market_result = alpaca_data.get_historical_bars(resolved.ticker, self.chart_period)
            if not market_result.ok:
                self.market_error.emit(market_result.error)

            self.stage_changed.emit(f"Fetching {resolved.ticker} news...")
            news_result = news_api.fetch_news_for_company(
                resolved.company_name or resolved.ticker, resolved.ticker
            )
            if news_result.error and news_result.error_code != "no_results":
                self.news_error.emit(news_result.error)

            articles, removed = news_api.dedupe_articles(news_result.articles)
            headlines = [a.headline for a in articles]
            self.stage_changed.emit(f"Scoring {len(headlines)} headlines with 3 models"
                                    + (f" ({removed} duplicate(s) removed)..." if removed else "..."))
            vader = VaderBaseline() if self.include_vader else None
            live_comparison = comparator.build_live_comparison(
                headlines, self.registry.core_models, vader, ensemble=self.registry.ensemble)
            # attach articles for GUI display (url/source/date alongside prediction)
            live_comparison.articles = articles
            live_comparison.duplicates_removed = removed
            live_comparison.company_terms = _company_terms(resolved)

            self.finished_ok.emit(resolved, market_result, live_comparison)
        except Exception as exc:  # noqa: BLE001
            log.exception("Live analysis failed")
            self.failed.emit(str(exc))


class MarketWorker(QThread):
    """Fetches historical bars (period change) or the latest trade
    (refresh) off the GUI thread. Previously these ran on the UI thread
    and froze the window for the length of the network call."""
    finished_ok = Signal(str, object)  # (kind: "bars"|"latest", MarketDataResult)

    def __init__(self, ticker: str, kind: str = "bars", period: str = config.DEFAULT_CHART_PERIOD):
        super().__init__()
        self.ticker = ticker
        self.kind = kind
        self.period = period

    def run(self):
        try:
            if self.kind == "latest":
                result = alpaca_data.get_latest_trade(self.ticker)
            else:
                result = alpaca_data.get_historical_bars(self.ticker, self.period)
        except Exception as exc:  # noqa: BLE001
            log.exception("Market fetch failed")
            result = alpaca_data.MarketDataResult(ticker=self.ticker, error=str(exc), error_code="unknown")
        self.finished_ok.emit(self.kind, result)


class PlaygroundWorker(QThread):
    """Score free-text lines with all models (+ensemble +VADER), batched."""
    finished_ok = Signal(list)  # [{"text", "models": {name: pred}, "extras": {...}}]
    failed = Signal(str)

    def __init__(self, registry: ModelRegistry, texts: list):
        super().__init__()
        self.registry = registry
        self.texts = texts

    def run(self):
        try:
            lc = comparator.build_live_comparison(self.texts, self.registry.core_models,
                                                  VaderBaseline(), ensemble=self.registry.ensemble)
            rows = [{"text": hp.headline, "models": hp.model_predictions, "extras": hp.extras,
                     "agreement": f"{hp.agreement_count}/{hp.total_models}", "full": hp.full_agreement}
                    for hp in lc.headline_predictions]
            self.finished_ok.emit(rows)
        except Exception as exc:  # noqa: BLE001
            log.exception("Playground analysis failed")
            self.failed.emit(str(exc))


class ExplainWorker(QThread):
    """Word-level occlusion attributions for one text, for every model."""
    finished_ok = Signal(str, dict)  # (text, {model_name: explanation})
    failed = Signal(str)

    def __init__(self, registry: ModelRegistry, text: str):
        super().__init__()
        self.registry = registry
        self.text = text

    def run(self):
        try:
            out = {}
            for name, model in {**self.registry.core_models, "Ensemble": self.registry.ensemble}.items():
                if model.is_loaded:
                    out[name] = explain_core.explain(model, self.text)
            self.finished_ok.emit(self.text, out)
        except Exception as exc:  # noqa: BLE001
            log.exception("Explanation failed")
            self.failed.emit(str(exc))
