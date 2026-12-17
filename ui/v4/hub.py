"""ui/v4/hub.py - shared application state for the dockable workstation.

Panels never talk to each other or to the network: they read from the Hub and
listen to its signals. The Hub owns the active symbol (the "link group"), the
latest live analysis / market data / rating / evaluation, the watchlists and
per-symbol snapshots, and starts the existing core workers off the GUI thread.
No business logic lives here: scoring, rating, evaluation stay in core/.
"""

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd
from PySide6.QtCore import QObject, QThread, QTimer, Signal

import config
from core import alpaca_data, news_api, stock_search
from core import comparator
from core import rating as rating_core
from core.workers import LiveAnalysisWorker, MarketWorker, _company_terms
from logger import get_logger

log = get_logger(__name__)

DEFAULT_WATCHLIST = ["NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "META", "GOOGL"]
SNAPSHOT_TTL_S = 20 * 60
LIVE_TTL_S = 10 * 60
PERIODS = {"1D": "1D", "1W": "5D", "1M": "1M", "3M": "3M", "1Y": "1Y"}
CORE = ("Naive Bayes", "BERT", "FinBERT")
_SIGN = {"positive": 1.0, "negative": -1.0}


def keys_ok() -> dict:
    return {"alpaca": bool(config.ALPACA_API_KEY and config.ALPACA_SECRET_KEY), "news": bool(config.NEWS_API_KEY)}


def time_ago(ts) -> str:
    t = pd.to_datetime(ts, utc=True, errors="coerce")
    if pd.isna(t):
        return "-"
    s = max((pd.Timestamp.now(tz="UTC") - t).total_seconds(), 0)
    if s < 90:
        return "now"
    if s < 3600:
        return f"{int(s // 60)}m ago"
    if s < 86400:
        return f"{int(s // 3600)}h ago"
    return f"{int(s // 86400)}d ago"


def consensus_label(net: float) -> str:
    return "positive" if net > 0.2 else ("negative" if net < -0.2 else "neutral")


def score_label(score: float) -> str:
    """Per-model glyph from a -100..100 net score, using the rating thresholds from config."""
    return ("positive" if score >= config.RATING_BUY_THRESHOLD
            else "negative" if score <= config.RATING_SELL_THRESHOLD else "neutral")


@dataclass
class NewsRow:
    idx: int
    time: object
    source: str
    headline: str
    url: str
    preds: dict            # core model -> {"label","confidence","distribution"}
    ensemble: dict
    agree: int
    total: int
    net: float
    label: str
    relevant: bool = True

    @property
    def full(self) -> bool:
        return self.agree == self.total and self.total > 0


@dataclass
class Snapshot:
    symbol: str
    company: str = ""
    last: float = None
    prev: float = None
    spark: list = field(default_factory=list)
    mix: dict = field(default_factory=lambda: {"positive": 0, "neutral": 0, "negative": 0})
    models: dict = field(default_factory=dict)       # model -> label
    nets: dict = field(default_factory=dict)         # model -> net score
    n: int = 0
    agree: float = 0.0
    score: float = None
    rating: str = "N/A"
    confidence: str = "--"
    headlines: list = field(default_factory=list)    # [{"text","score","source","time"}]
    ts: float = 0.0
    error: str = ""

    @property
    def chg_pct(self):
        return None if (self.last is None or not self.prev) else (self.last - self.prev) / self.prev * 100

    @property
    def consensus(self) -> str:
        m = self.mix
        if not self.n:
            return "neutral"
        return max(("positive", "neutral", "negative"), key=lambda k: m.get(k, 0))


def build_news_rows(live) -> list:
    rows = []
    arts = list(getattr(live, "articles", []) or [])
    for i, hp in enumerate(live.headline_predictions):
        art = arts[i] if i < len(arts) else None
        net = hp.consensus_net()
        rows.append(NewsRow(
            idx=i, time=pd.to_datetime(getattr(art, "published_at", None), utc=True, errors="coerce"),
            source=getattr(art, "source", "") or "", headline=hp.headline, url=getattr(art, "url", "") or "",
            preds=hp.model_predictions, ensemble=hp.extras.get("Ensemble") or {},
            agree=hp.agreement_count, total=hp.total_models, net=net, label=consensus_label(net),
            relevant=live.is_relevant(i)))
    return rows


def snapshot_from(symbol, company, market, live, rating) -> Snapshot:
    s = Snapshot(symbol=symbol, company=company or "", ts=time.time())
    if market is not None and getattr(market, "bars", None) is not None and not market.bars.empty:
        closes = [float(x) for x in market.bars["Close"].tolist()]
        s.last = market.latest_price if market.latest_price is not None else closes[-1]
        s.prev = market.previous_close
        s.spark = closes[-5:]
    elif market is not None and market.latest_price is not None:
        s.last, s.prev = market.latest_price, market.previous_close
    if live is not None and live.headline_predictions:
        s.n = len(live.headline_predictions)
        s.agree = live.overall_agreement_rate()
        for hp in live.headline_predictions:
            s.mix[consensus_label(hp.consensus_net())] += 1
        arts = list(getattr(live, "articles", []) or [])
        order = sorted(range(s.n), key=lambda i: -abs(live.headline_predictions[i].consensus_net()))[:3]
        for i in order:
            hp = live.headline_predictions[i]
            a = arts[i] if i < len(arts) else None
            s.headlines.append({"text": hp.headline, "score": 100 * hp.consensus_net(),
                                "source": getattr(a, "source", "") or "", "time": str(getattr(a, "published_at", "") or "")})
    if rating is not None and rating.is_valid:
        s.score, s.rating, s.confidence = rating.composite_score, rating.rating, rating.confidence
        for m in rating.per_model:
            s.nets[m.model_name] = m.net_score
            s.models[m.model_name] = score_label(m.net_score)
    return s


class SnapshotWorker(QThread):
    """Sequentially builds a Snapshot (price + 5-day closes + headline sentiment) for each symbol.
    Inference only - no training, no calibration. Stoppable between symbols."""
    one_done = Signal(object)
    finished_all = Signal()

    def __init__(self, registry, symbols):
        super().__init__()
        self.registry = registry
        self.symbols = list(symbols)
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        for sym in self.symbols:
            if self._stop:
                break
            try:
                self.one_done.emit(self._build(sym))
            except Exception as exc:  # noqa: BLE001
                log.exception("Snapshot failed for %s", sym)
                self.one_done.emit(Snapshot(symbol=sym, error=str(exc), ts=time.time()))
        self.finished_all.emit()

    def _build(self, sym) -> Snapshot:
        company = ""
        try:
            res = stock_search.resolve(sym)
            if res.ok:
                sym, company = res.ticker, res.company_name or ""
        except Exception:  # noqa: BLE001
            pass
        market = alpaca_data.get_historical_bars(sym, "1M")
        live, rating = None, None
        if self.registry.all_loaded:
            news = news_api.fetch_news_for_company(company or sym, sym)
            arts, _ = news_api.dedupe_articles(news.articles)
            if arts:
                live = comparator.build_live_comparison([a.headline for a in arts], self.registry.core_models, None,
                                                        ensemble=self.registry.ensemble)
                live.articles = arts
                live.company_terms = _company_terms(type("R", (), {"ticker": sym, "company_name": company})())
                rating = rating_core.compute_rating(live)
        snap = snapshot_from(sym, company, market, live, rating)
        if not market.ok:
            snap.error = market.error or ""
        return snap


class Hub(QObject):
    symbol_changed = Signal(str)
    live_ready = Signal()
    market_ready = Signal()
    quote_updated = Signal()
    headline_selected = Signal(int)
    snapshots_changed = Signal()
    watchlists_changed = Signal()
    eval_ready = Signal()
    report_ready = Signal()
    status = Signal(str)
    busy_changed = Signal(bool, str)
    error = Signal(str, str)          # (source, message)
    state_changed = Signal()          # models/keys/search busy changed
    theme_changed = Signal()

    def __init__(self, settings, registry):
        super().__init__()
        self.settings = settings
        self.registry = registry
        self.ticker = ""
        self.company = ""
        self.resolved = None
        self.market = None
        self.live = None
        self.rating = None
        self.news_rows = []
        self.selected = -1
        self.news_error = ""
        self.market_error = ""
        self.period = "1M"
        self.results = None
        self.extras = {}
        self.best_info = None
        self.report = {}
        self.snapshots = {}
        self.autoscan = True
        self.offline = False
        self._workers = []
        self._search_worker = None
        self._scan_worker = None
        self._market_worker = None
        self._pending_search = None
        self._live_cache = {}
        self._token = 0
        self.busy = False
        self._load_watchlists()
        self._load_snapshot_cache()
        self.load_report()
        self.timer = QTimer(self)
        self.timer.setInterval(30_000)
        self.timer.timeout.connect(self.refresh_quote)
        self.timer.start()

    # ------------------------------------------------------------------ report
    def load_report(self):
        p = Path(config.BASE_DIR) / "training_report.json"
        try:
            self.report = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        except (OSError, ValueError):
            self.report = {}
        self.report_ready.emit()

    def model_hashes(self) -> dict:
        out = {}
        for name, m in (("Naive Bayes", self.registry.naive_bayes), ("BERT", self.registry.bert),
                        ("FinBERT", self.registry.finbert)):
            out[name] = (m.metadata or {}).get("dataset_hash")
        return out

    def models_match_report(self):
        """(ok, text) - whether the saved models were trained on the dataset the report describes."""
        rh = (self.report.get("dataset") or {}).get("hash")
        hs = {h for h in self.model_hashes().values() if h}
        if not rh:
            return None, "no training report"
        if not hs:
            return None, "models not loaded"
        if hs == {rh}:
            return True, "models fresh · dataset hash matches"
        return False, "report is from a different dataset than the loaded models"

    def test_f1(self, model: str):
        r = (self.report.get("models") or {}).get(model) or {}
        v = r.get("f1")
        if v is None and self.results and self.results.get(model) is not None:
            v = self.results[model].f1_macro
        return v

    # --------------------------------------------------------------- watchlists
    def _load_watchlists(self):
        try:
            data = json.loads(self.settings.value("watchlists", "") or "{}")
        except (ValueError, TypeError):
            data = {}
        self.lists = data.get("lists") or {"Mega-cap tech": list(DEFAULT_WATCHLIST)}
        self.active_list = data.get("active") if data.get("active") in self.lists else next(iter(self.lists))

    def _save_watchlists(self):
        self.settings.setValue("watchlists", json.dumps({"lists": self.lists, "active": self.active_list}))
        self.watchlists_changed.emit()

    def symbols(self) -> list:
        return list(self.lists[self.active_list])

    def set_active_list(self, name):
        if name in self.lists:
            self.active_list = name
            self._save_watchlists()

    def add_symbol(self, sym):
        sym = sym.strip().upper()
        if sym and sym not in self.lists[self.active_list]:
            self.lists[self.active_list].append(sym)
            self._save_watchlists()

    def remove_symbol(self, sym):
        if sym in self.lists[self.active_list]:
            self.lists[self.active_list].remove(sym)
            self._save_watchlists()

    def set_order(self, symbols):
        self.lists[self.active_list] = list(symbols)
        self._save_watchlists()

    def new_list(self, name):
        name = name.strip()
        if name and name not in self.lists:
            self.lists[name] = []
            self.active_list = name
            self._save_watchlists()

    def delete_list(self):
        if len(self.lists) > 1:
            del self.lists[self.active_list]
            self.active_list = next(iter(self.lists))
            self._save_watchlists()

    def rename_list(self, name):
        name = name.strip()
        if name and name not in self.lists:
            self.lists = {(name if k == self.active_list else k): v for k, v in self.lists.items()}
            self.active_list = name
            self._save_watchlists()

    # ----------------------------------------------------------------- snapshots
    def _cache_file(self) -> Path:
        return Path(config.CACHE_PATH) / "v4_snapshots.json"

    def _load_snapshot_cache(self):
        try:
            raw = json.loads(self._cache_file().read_text(encoding="utf-8"))
            for sym, d in raw.items():
                self.snapshots[sym] = Snapshot(**d)
        except (OSError, ValueError, TypeError):
            pass

    def _save_snapshot_cache(self):
        try:
            self._cache_file().write_text(json.dumps({k: asdict(v) for k, v in self.snapshots.items()}),
                                          encoding="utf-8")
        except OSError:
            pass

    def snapshot(self, sym):
        return self.snapshots.get(sym)

    def put_snapshot(self, snap: Snapshot):
        old = self.snapshots.get(snap.symbol)
        if snap.error and old is not None and not old.error:
            return                                      # keep the last good data over a failed refresh
        self.snapshots[snap.symbol] = snap
        self.snapshots_changed.emit()

    def scan(self, symbols=None, force=False):
        if self.offline or (self._scan_worker is not None and self._scan_worker.isRunning()):
            return
        if self._search_worker is not None and self._search_worker.isRunning():
            QTimer.singleShot(1500, lambda: self.scan(symbols, force))
            return
        syms = list(symbols or self.symbols())
        if not force:
            syms = [s for s in syms if not (self.snapshots.get(s) and not self.snapshots[s].error
                                            and time.time() - self.snapshots[s].ts < SNAPSHOT_TTL_S)]
        if not syms:
            return
        w = SnapshotWorker(self.registry, syms)
        w.one_done.connect(self.put_snapshot)
        w.finished_all.connect(self._scan_done)
        self._scan_worker = w
        self.busy_changed.emit(True, f"Scanning {len(syms)} symbols...")
        self._run(w)

    def _scan_done(self):
        self._save_snapshot_cache()
        self._scan_worker = None
        self.busy_changed.emit(False, "")
        if self._pending_search:
            q, self._pending_search = self._pending_search, None
            self.search(q)

    # ------------------------------------------------------------------- search
    def search(self, query: str):
        query = (query or "").strip()
        if not query:
            return
        if self._search_worker is not None and self._search_worker.isRunning():
            return
        if not self.registry.all_loaded:
            self.error.emit("models", "Models are not loaded - open Model Lab > Dataset & Training and load them.")
            return
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.stop()
            self._pending_search = query
            self.status.emit("Finishing the watchlist scan, then loading " + query + "...")
            return
        cached = self._live_cache.get(query.upper())
        if cached and time.time() - cached[0] < LIVE_TTL_S and cached[5] == self.period:
            self._apply(*cached[1:5], query)
            self.status.emit(f"{query.upper()} - cached result ({int(time.time() - cached[0])} s old, F5 refreshes)")
            return
        self._token += 1
        self.news_error = self.market_error = ""
        w = LiveAnalysisWorker(self.registry, query, self.period)
        w.stage_changed.connect(self.status.emit)
        w.news_error.connect(lambda m: setattr(self, "news_error", m))
        w.market_error.connect(lambda m: setattr(self, "market_error", m))
        w.finished_ok.connect(lambda r, m, lc, q=query: self._search_done(r, m, lc, q))
        w.failed.connect(self._search_failed)
        self._search_worker = w
        self.busy = True
        self.busy_changed.emit(True, f"Searching {query}...")
        self.state_changed.emit()
        self._run(w)

    def _search_done(self, resolved, market, live, query):
        self._search_worker = None
        self.busy = False
        rating = rating_core.compute_rating(live)
        self._live_cache[resolved.ticker.upper()] = (time.time(), resolved, market, live, rating, self.period)
        self._apply(resolved, market, live, rating, query)
        self.put_snapshot(snapshot_from(resolved.ticker, resolved.company_name, market, live, rating))
        self.busy_changed.emit(False, "")
        self.state_changed.emit()
        self.status.emit(f"Loaded {resolved.ticker} - {len(live.headline_predictions)} headlines")

    def _apply(self, resolved, market, live, rating, query=""):
        self.resolved, self.market, self.live, self.rating = resolved, market, live, rating
        self.ticker = resolved.ticker
        self.company = resolved.company_name or ""
        self.news_rows = build_news_rows(live)
        self.selected = 0 if self.news_rows else -1
        self.symbol_changed.emit(self.ticker)
        self.market_ready.emit()
        self.live_ready.emit()
        self.headline_selected.emit(self.selected)
        self.settings.setValue("last_symbol", self.ticker)

    def _search_failed(self, msg):
        self._search_worker = None
        self.busy = False
        self.busy_changed.emit(False, "")
        self.state_changed.emit()
        self.error.emit("search", msg)

    def select_headline(self, idx: int):
        if idx != self.selected:
            self.selected = idx
            self.headline_selected.emit(idx)

    def refresh(self):
        if self.ticker:
            self._live_cache.pop(self.ticker.upper(), None)
            self.search(self.ticker)

    # -------------------------------------------------------------------- market
    def set_period(self, key: str):
        if key == self.period:
            return
        self.period = key
        if self.ticker:
            self._market("bars")

    def refresh_quote(self):
        if self.ticker and keys_ok()["alpaca"] and not self.offline:
            self._market("latest")

    def _market(self, kind):
        if self._market_worker is not None and self._market_worker.isRunning():
            return
        t = self.ticker
        w = MarketWorker(t, kind, PERIODS.get(self.period, self.period))
        w.finished_ok.connect(lambda k, res, tk=t: self._market_done(k, res, tk))
        self._market_worker = w
        self._run(w)

    def _market_done(self, kind, result, ticker):
        self._market_worker = None
        if ticker != self.ticker:
            return
        if kind == "latest":
            if result.ok and self.market is not None:
                self.market.latest_price = result.latest_price
                self.market.is_real_time = True
                self.quote_updated.emit()
        else:
            if result.ok:
                self.market = result
                self.market_error = ""
            else:
                self.market_error = result.error or "Market data unavailable."
            self.market_ready.emit()

    # --------------------------------------------------------------- evaluation
    def set_evaluation(self, results, extras, best):
        self.results, self.extras, self.best_info = results, extras or {}, best
        self.eval_ready.emit()

    # ------------------------------------------------------------------- workers
    def _run(self, w):
        self._workers.append(w)
        w.finished.connect(lambda: self._workers.remove(w) if w in self._workers else None)
        w.start()

    def shutdown(self):
        self.timer.stop()
        for w in list(self._workers):
            if hasattr(w, "stop"):
                w.stop()
            w.wait(6000)
        self._save_snapshot_cache()
