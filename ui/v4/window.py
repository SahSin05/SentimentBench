"""ui/v4/window.py - the SentimentBench workstation shell.

Menu bar, module row, ticker tape, dockable panels (7 workspace presets), status bar, command line, theme toggle.
Dataset / training / evaluation / playground wiring is inherited unchanged from v3 (ui/v4/workflows.py).
"""

import json

from PySide6.QtCore import QSettings, QStringListModel, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCompleter, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMenu, QMenuBar, QMessageBox, QProgressBar, QPushButton, QStatusBar, QToolButton,
                               QVBoxLayout, QWidget)
from PySide6.QtCore import QRectF, QPointF
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen

import config
from core import dataset as dataset_core
from core.trainer import ModelRegistry
from core.workers import DatasetLoadWorker, EvaluationWorker, TrainingWorker
from logger import get_logger
from ui import icons, theme
from ui.model_comparison_view import ModelComparisonView
from ui.playground_view import PlaygroundView
from ui.training_view import TrainingView
from ui.v4 import draw
from ui.v4.hub import Hub, keys_ok
from ui.v4.panel import PanelDock, tool_button
from ui.v4.panels_desk import (ConfidencePanel, ContributingPanel, ContributionPanel, CoveragePanel,
                               HeadlineDetailPanel, RecentSentimentPanel, ScannerPanel, SignalBigPanel)
from ui.v4.panels_lab import (CalibrationPanel, DatasetPanel, InsightsPanel, LeaderboardPanel, LegacyPanel,
                              MetricPanel, SourcePanel)
from ui.v4.panels_market import (BarHeadlinesPanel, Bus, ChartPanel, NewsFeedPanel, SignalPanel, StatsPanel,
                                 StudiesPanel, VerdictsPanel, WatchlistPanel)
from ui.v4.widgets import Canvas
from ui.v4.workflows import Workflows

log = get_logger(__name__)

WORKSPACES = [("Monitor", "monitor"), ("Charts", "charts"), ("Model Lab", "lab"), ("News Desk", "news"),
              ("Scanner", "scanner"), ("Signal", "signal"), ("Playground", "playground")]

# workspace -> columns [(width px, 0 = flexible), [(dock key, height px, 0 = flexible)]]
LAYOUTS = {
    "Monitor": [(340, [("watchlist", 0)]), (0, [("chart", 0), ("verdicts", 250)]),
                (380, [("news", 0), ("signal_mini", 250)])],
    "Charts": [(340, [("watchlist", 0)]), (0, [("chart", 0)]),
               (300, [("studies", 290), ("stats", 214), ("bar_news", 0)])],
    "Model Lab": [(520, [("leaderboard", 390), ("dataset", 0)]), (0, [("metrics", 390), ("by_source", 0)]),
                  (380, [("calibration", 390), ("insights", 0)])],
    "News Desk": [(480, [("news", 0)]), (0, [("headline_detail", 0), ("recent_sentiment", 230)]),
                  (340, [("coverage", 0)])],
    "Scanner": [(0, [("scanner", 0)])],
    "Signal": [(520, [("signal_gauge", 0)]), (0, [("contribution", 370), ("confidence", 0)]),
               (380, [("contributing", 0)])],
    "Playground": [(0, [("playground", 0)])],
}
TABBED = {"Model Lab": [("insights", ["comparison", "training"])]}


class Logo(Canvas):
    def __init__(self):
        super().__init__()
        self.setFixedSize(20, 18)

    def paint(self, p, r):
        p.setPen(Qt.NoPen)
        for i, (m, h) in enumerate((("Naive Bayes", 8), ("BERT", 13), ("FinBERT", 18))):
            p.setBrush(QColor(theme.model_color(m)))
            p.drawRoundedRect(QRectF(1 + i * 6.5, 18 - h, 5, h), 1.5, 1.5)


class Pill(Canvas):
    def __init__(self, text="", tone="pos"):
        super().__init__()
        self.text, self.tone = text, tone
        self.setFixedHeight(22)
        self.set(text, tone)

    def set(self, text, tone):
        self.text, self.tone = text, tone
        w = QFontMetricsF(theme.ui_font(11, True)).horizontalAdvance(text) + 32
        self.setFixedWidth(int(w))
        self.update()

    def paint(self, p, r):
        p.setPen(QPen(theme.qc("hair"), 1))
        p.setBrush(theme.qc("raised"))
        p.drawRoundedRect(r.adjusted(.5, .5, -.5, -.5), 11, 11)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.qc(self.tone))
        p.drawEllipse(QPointF(12, r.center().y()), 3.5, 3.5)
        draw.text(p, QRectF(22, 0, r.width() - 26, r.height()), self.text, theme.ui_font(11, True), theme.qc("text_muted"))


class Tape(Canvas):
    def __init__(self, hub, on_pick):
        super().__init__()
        self.hub, self.on_pick = hub, on_pick
        self.setObjectName("tape")
        self.setFixedHeight(28)
        self.setCursor(Qt.PointingHandCursor)
        hub.snapshots_changed.connect(self.update)
        hub.watchlists_changed.connect(self.update)

    def _syms(self):
        return self.hub.symbols()[:7]

    def paint(self, p, r):
        p.fillRect(r, theme.qc("panel"))
        p.setPen(QPen(theme.qc("hair"), 1))
        p.drawLine(r.topLeft(), r.topRight())
        p.drawLine(r.bottomLeft(), r.bottomRight())
        syms = self._syms()
        if not syms:
            return
        w = r.width() / len(syms)
        for i, s in enumerate(syms):
            snap = self.hub.snapshot(s)
            x = i * w
            cy = r.center().y()
            draw.text(p, QRectF(x + 14, 0, 60, r.height()), s, theme.ui_font(12, True), theme.qc("text"))
            if snap and snap.last is not None:
                draw.text(p, QRectF(x + 62, 0, 70, r.height()), draw.fmt_price(snap.last), theme.mono_font(11.5),
                          theme.qc("text_muted"))
                c = snap.chg_pct
                if c is not None:
                    lab = "positive" if c > 0 else "negative" if c < 0 else "neutral"
                    draw.text(p, QRectF(x + 126, 0, 80, r.height()), f"{theme.GLYPH[lab]} {abs(c):.2f}%",
                              theme.mono_font(11.5), QColor(theme.sentiment_color(lab)))
                if snap.n:
                    draw.glyph(p, x + w - 22, cy, snap.consensus, 8)
            else:
                draw.text(p, QRectF(x + 62, 0, 80, r.height()), "-", theme.mono_font(11.5), theme.qc("text_faint"))
            if i:
                p.setPen(QPen(theme.qc("hair"), 1))
                p.drawLine(QPointF(x, 6), QPointF(x, r.height() - 6))

    def mousePressEvent(self, e):
        syms = self._syms()
        if syms:
            self.on_pick(syms[min(int(e.position().x() // (self.width() / len(syms))), len(syms) - 1)])


class ModuleTab(QToolButton):
    def __init__(self, name, icon_name):
        super().__init__()
        self.name, self.icon_name = name, icon_name
        self.setText(name)
        self.setCheckable(True)
        self.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(44)
        self.restyle()

    def restyle(self):
        on = self.isChecked()
        col = theme.c("accent") if on else theme.c("text_muted")
        self.setIcon(icons.icon(self.icon_name, color=col, active=col))
        bg = theme.c("accent_soft") if on else "transparent"
        self.setStyleSheet(
            f"QToolButton {{ color: {col}; background: {bg}; border: none; border-radius: 0;"
            f" border-bottom: 2px solid {theme.c('accent') if on else 'transparent'}; padding: 0 10px; font-weight: 600; }}"
            f"QToolButton:hover {{ color: {theme.c('text') if not on else col}; }}"
            f"QToolButton:focus {{ border: 1px solid {theme.c('accent')}; }}")


class WorkstationWindow(Workflows, QMainWindow):
    def __init__(self):
        QMainWindow.__init__(self)
        self.setWindowTitle(f"{config.APP_NAME} - Workstation")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)
        self.settings = QSettings(config.APP_NAME, config.APP_NAME)
        theme.set_theme(self.settings.value("theme", "dark"))
        theme.set_reduce_motion(str(self.settings.value("reduce_motion", "false")).lower() == "true")

        from pathlib import Path
        sp = self.settings.value("dataset_path", "")
        self.dataset_path = Path(sp) if sp and Path(sp).exists() else config.DATASET_PATH
        self.registry = ModelRegistry()
        self.current_dataset_df = self.current_dataset_report = self.current_splits = None
        self.latest_evaluation_results = self.latest_best_model_info = None
        self._last_statuses = {}
        self._active_workers = []
        self._training_worker = None
        self._pipeline_active = False
        self.workspace = None

        self.hub = Hub(self.settings, self.registry)
        self.hub.bus = Bus()
        self.hub.status.connect(lambda m: self.statusBar().showMessage(m, 6000))
        self.hub.error.connect(self._hub_error)
        self.hub.busy_changed.connect(self._busy)
        for sig in (self.hub.live_ready, self.hub.market_ready, self.hub.quote_updated):
            sig.connect(self._stamp)

        # v3 views reused as panels
        self.training_view = TrainingView()
        self.comparison_view = ModelComparisonView()
        self.playground_view = PlaygroundView()
        self._wire_training_tab()
        self.playground_view.analyze_requested.connect(self._playground_analyze)
        self.playground_view.explain_requested.connect(self._playground_explain)
        self.training_view.show_device(self.registry.bert.device_name)

        self._build_docks()
        self._build_chrome()
        self._build_status()
        self._install_shortcuts()
        self.setCentralWidget(self._central())
        self.setDockNestingEnabled(True)
        self.setCorner(Qt.TopLeftCorner, Qt.LeftDockWidgetArea)

        geo = self.settings.value("geometry")
        if geo:
            self.restoreGeometry(geo)
        self.switch_workspace(self.settings.value("workspace", "Monitor"), first=True)
        QTimer.singleShot(50, self._startup)

    # ------------------------------------------------------------------ construction
    def _central(self):
        w = QWidget()
        w.setMaximumSize(0, 0)
        w.hide()
        return w

    def _build_docks(self):
        h = self.hub
        panels = [WatchlistPanel(h), ChartPanel(h), NewsFeedPanel(h), VerdictsPanel(h), SignalPanel(h), StudiesPanel(h),
                  StatsPanel(h), BarHeadlinesPanel(h), LeaderboardPanel(h), MetricPanel(h), DatasetPanel(h),
                  CalibrationPanel(h), SourcePanel(h), InsightsPanel(h), HeadlineDetailPanel(h),
                  RecentSentimentPanel(h), CoveragePanel(h), SignalBigPanel(h), ContributionPanel(h),
                  ConfidencePanel(h), ContributingPanel(h), ScannerPanel(h),
                  LegacyPanel(h, "comparison", "Evaluation detail", self.comparison_view),
                  LegacyPanel(h, "training", "Dataset & training", self.training_view),
                  LegacyPanel(h, "playground", "Playground", self.playground_view, True)]
        self.docks = {}
        for p in panels:
            d = PanelDock(p)
            self.docks[p.key] = d
            self.addDockWidget(Qt.LeftDockWidgetArea, d)
            d.hide()

    def _build_chrome(self):
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        # --- menu bar row
        top = QFrame()
        top.setObjectName("moduleRow")
        top.setFixedHeight(34)
        tl = QHBoxLayout(top)
        tl.setContentsMargins(12, 0, 8, 0)
        tl.setSpacing(8)
        tl.addWidget(Logo())
        name = QLabel("SentimentBench")
        name.setFont(theme.ui_font(13, True))
        tl.addWidget(name)
        self.menubar = QMenuBar()
        self.menubar.setNativeMenuBar(False)
        self._menus()
        tl.addWidget(self.menubar)
        tl.addStretch(1)
        self.ws_btn = QToolButton()
        self.ws_btn.setPopupMode(QToolButton.InstantPopup)
        self.ws_btn.setMenu(self.ws_menu)
        self.ws_btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.ws_btn.setCursor(Qt.PointingHandCursor)
        tl.addWidget(self.ws_btn)
        self.theme_btn = tool_button("sun", "Toggle dark / light (Ctrl+D)")
        self.theme_btn.clicked.connect(self.toggle_theme)
        help_btn = tool_button("help", "About SentimentBench")
        help_btn.clicked.connect(self.about)
        tl.addWidget(self.theme_btn)
        tl.addWidget(help_btn)
        v.addWidget(top)
        # --- module row
        mod = QFrame()
        mod.setObjectName("moduleRow")
        mod.setFixedHeight(44)
        ml = QHBoxLayout(mod)
        ml.setContentsMargins(8, 0, 12, 0)
        ml.setSpacing(0)
        self.tabs = {}
        for n, ic in WORKSPACES:
            t = ModuleTab(n, ic)
            t.clicked.connect(lambda _=False, n=n: self.switch_workspace(n))
            ml.addWidget(t)
            self.tabs[n] = t
        ml.addStretch(1)
        self.pills = {k: Pill() for k in ("models", "alpaca", "news", "dev")}
        for p in self.pills.values():
            ml.addWidget(p)
            ml.addSpacing(2)
        self.cmd = QLineEdit()
        self.cmd.setFixedWidth(280)
        self.cmd.setPlaceholderText("Ticker or command · try :workspace charts · Ctrl+K")
        self.cmd.setClearButtonEnabled(True)
        self.cmd.setToolTip("Type a ticker to analyse it, or a command: :workspace <name>, :theme dark|light, "
                            ":refresh, :scan, :about")
        self._cmd_model = QStringListModel(self._recents() + [":workspace " + n.lower() for n, _ in WORKSPACES]
                                           + [":theme dark", ":theme light", ":refresh", ":scan", ":about"])
        comp = QCompleter(self._cmd_model, self.cmd)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        self.cmd.setCompleter(comp)
        self.cmd.returnPressed.connect(self._run_command)
        ml.addWidget(self.cmd)
        v.addWidget(mod)
        self.tape = Tape(self.hub, self.hub.search)
        v.addWidget(self.tape)
        self.setMenuWidget(box)
        self._sync_pills()
        self._sync_theme_icon()

    def _menus(self):
        mb = self.menubar
        f = mb.addMenu("File")
        f.addAction("Export panel as CSV...", self._export_active)
        f.addSeparator()
        f.addAction("Exit", self.close)
        v = mb.addMenu("View")
        self.panels_menu = v.addMenu("Panels")
        self.panels_menu.aboutToShow.connect(self._fill_panels_menu)
        v.addAction("Panel picker\tCtrl+Shift+P", self.show_picker)
        v.addAction("Toggle dark / light\tCtrl+D", self.toggle_theme)
        rm = v.addAction("Reduce motion")
        rm.setCheckable(True)
        rm.setChecked(theme.reduce_motion)
        rm.toggled.connect(self._reduce_motion)
        w = mb.addMenu("Workspace")
        grp = QActionGroup(self)
        for i, (n, _) in enumerate(WORKSPACES, 1):
            a = w.addAction(f"{n}\tCtrl+{i}", lambda n=n: self.switch_workspace(n))
            a.setCheckable(True)
            grp.addAction(a)
        w.addSeparator()
        w.addAction("Reset layout", self.reset_workspace)
        self.ws_menu = QMenu(self)
        for n, _ in WORKSPACES:
            self.ws_menu.addAction(n, lambda n=n: self.switch_workspace(n))
        t = mb.addMenu("Tools")
        t.addAction("Dataset && training panel", lambda: self._show_dock("training"))
        t.addAction("Evaluation detail panel", lambda: self._show_dock("comparison"))
        t.addSeparator()
        t.addAction("Load dataset", self._load_dataset)
        t.addAction("Load saved models", self._load_saved_models)
        t.addAction("Evaluate models", self._evaluate_models)
        t.addAction("Run full pipeline", self._run_pipeline)
        t.addSeparator()
        t.addAction("Rescan watchlist", lambda: self.hub.scan(force=True))
        h = mb.addMenu("Help")
        h.addAction("About SentimentBench", self.about)

    def _build_status(self):
        sb = QStatusBar()
        sb.setFixedHeight(26)
        sb.setSizeGripEnabled(False)
        self.setStatusBar(sb)
        self.mkt_dot = Pill("Market data", "warn")
        sb.addWidget(self.mkt_dot)
        self.task = QLabel("Idle")
        sb.addWidget(self.task, 1)
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setFixedWidth(140)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.hide()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setProperty("variant", "secondary")
        self.cancel_btn.setFixedHeight(20)
        self.cancel_btn.hide()
        self.cancel_btn.clicked.connect(self._cancel_all)
        self.stamp = QLabel("Updated -")
        self.dev = QLabel(self.registry.bert.device_name)
        for w in (self.busy_bar, self.cancel_btn, self.stamp, self.dev):
            sb.addPermanentWidget(w)

    def _install_shortcuts(self):
        for i, (n, _) in enumerate(WORKSPACES, 1):
            QShortcut(QKeySequence(f"Ctrl+{i}"), self, activated=lambda n=n: self.switch_workspace(n))
        QShortcut(QKeySequence("Ctrl+K"), self, activated=self.focus_command)
        QShortcut(QKeySequence("F5"), self, activated=self._refresh_all)
        QShortcut(QKeySequence("Ctrl+Shift+P"), self, activated=self.show_picker)
        QShortcut(QKeySequence("Ctrl+D"), self, activated=self.toggle_theme)

    # ------------------------------------------------------------------ workspaces
    def _arrange(self, name):
        for d in self.docks.values():
            d.setFloating(False)
            self.removeDockWidget(d)
        cols = LAYOUTS[name]
        W = max(self.width() - 20, 800)
        Hh = max(self.height() - 180, 400)
        prev = None
        firsts, widths = [], []
        for width, rows in cols:                       # pass 1: columns left to right
            first = self.docks[rows[0][0]]
            if prev is None:
                self.addDockWidget(Qt.TopDockWidgetArea, first)
            else:
                self.splitDockWidget(prev, first, Qt.Horizontal)
            first.show()
            prev = first
            firsts.append(first)
            widths.append(width)
        for (_, rows), first in zip(cols, firsts):     # pass 2: rows inside each column
            above = first
            for key, _h in rows[1:]:
                self.splitDockWidget(above, self.docks[key], Qt.Vertical)
                self.docks[key].show()
                above = self.docks[key]
        fixed = sum(w for w in widths)
        widths = [w or max(W - fixed, 300) for w in widths]
        if len(firsts) > 1:
            self.resizeDocks(firsts, widths, Qt.Horizontal)
        for (_, rows), first in zip(cols, firsts):
            if len(rows) > 1:
                hs = [h for _, h in rows]
                hs = [h or max(Hh - sum(hs), 150) for h in hs]
                self.resizeDocks([self.docks[k] for k, _ in rows], hs, Qt.Vertical)
        for base, extras in TABBED.get(name, []):
            for k in extras:
                self.tabifyDockWidget(self.docks[base], self.docks[k])
                self.docks[k].hide()
            self.docks[base].raise_()

    def switch_workspace(self, name, first=False):
        names = [n for n, _ in WORKSPACES]
        name = next((n for n in names if n.lower() == str(name).lower()), "Monitor")
        if self.workspace and not first:
            self._save_ws()
        self.workspace = name
        state = self.settings.value(f"ws/{name}")
        vis = None
        try:
            vis = json.loads(self.settings.value(f"wsvis/{name}", "") or "null")
        except (ValueError, TypeError):
            pass
        if state and vis and self.restoreState(state):
            for k, d in self.docks.items():
                if k not in vis:
                    d.hide()
                elif not d.isVisible():
                    d.show()
            if not any(d.isVisible() for d in self.docks.values()):
                self._arrange(name)
        else:
            self._arrange(name)
        for n, t in self.tabs.items():
            t.setChecked(n == name)
            t.restyle()
        self.ws_btn.setText(f"Workspace · {name} ▾")
        self.settings.setValue("workspace", name)

    def _save_ws(self):
        self.settings.setValue(f"ws/{self.workspace}", self.saveState())
        self.settings.setValue(f"wsvis/{self.workspace}", json.dumps([k for k, d in self.docks.items() if d.isVisible()]))

    def reset_workspace(self):
        self.settings.remove(f"ws/{self.workspace}")
        self.settings.remove(f"wsvis/{self.workspace}")
        self._arrange(self.workspace)

    def _show_dock(self, key):
        d = self.docks[key]
        d.show()
        d.raise_()
        if not d.isFloating() and key in ("training", "comparison") and not any(
                key in ex for _, ex in TABBED.get(self.workspace, [])):
            d.setFloating(True)
            d.resize(900, 640)

    def _fill_panels_menu(self):
        self.panels_menu.clear()
        for d in self.docks.values():
            self.panels_menu.addAction(d.toggleViewAction())

    def show_picker(self):
        m = QMenu(self)
        for d in self.docks.values():
            m.addAction(d.toggleViewAction())
        m.exec(self.mapToGlobal(self.rect().center()))

    def focus_command(self):
        self.cmd.setFocus()
        self.cmd.selectAll()

    # ------------------------------------------------------------------ command line
    def _recents(self):
        v = self.settings.value("recents", "[]")
        if isinstance(v, (list, tuple)):
            return [str(x) for x in v]
        try:
            r = json.loads(v or "[]")
            return [str(x) for x in r] if isinstance(r, list) else []
        except (ValueError, TypeError):
            return []

    def _run_command(self):
        text = self.cmd.text().strip()
        if not text:
            return
        if text.startswith(":"):
            parts = text[1:].split()
            c, arg = (parts[0].lower() if parts else ""), " ".join(parts[1:])
            if c.startswith("work"):
                self.switch_workspace(arg or "Monitor")
            elif c == "theme":
                self.set_theme({"dark": "dark", "light": "light"}.get(arg.lower(), "light" if theme.current() == "dark" else "dark"))
            elif c == "refresh":
                self._refresh_all()
            elif c == "scan":
                self.hub.scan(force=True)
            elif c == "about":
                self.about()
            else:
                self.statusBar().showMessage(f"Unknown command: {text}", 5000)
        else:
            sym = text.upper()
            rec = [sym] + [r for r in self._recents() if r != sym]
            self.settings.setValue("recents", json.dumps(rec[:12]))
            self._cmd_model.setStringList(rec + [s for s in self._cmd_model.stringList() if s not in rec])
            self.hub.search(text)
        self.cmd.clear()

    # ------------------------------------------------------------------ state, pills, status
    def _refresh_all(self):
        self.hub.refresh()
        self.hub.scan(force=True)

    def _sync_pills(self):
        r = self.registry
        n = sum(1 for m in (r.naive_bayes, r.bert, r.finbert) if m.is_loaded)
        stale = any(getattr(s, "stale", False) for s in self._last_statuses.values())
        self.pills["models"].set(f"Models {n}/3 {'stale' if stale else 'fresh' if n == 3 else 'loaded'}",
                                 "warn" if (stale or n < 3) else "pos")
        k = keys_ok()
        self.pills["alpaca"].set("Alpaca", "pos" if k["alpaca"] else "warn")
        self.pills["news"].set("NewsAPI", "pos" if k["news"] else "warn")
        self.pills["dev"].set(r.bert.device_name.upper()[:12], "pos")
        if hasattr(self, "mkt_dot"):
            self.mkt_dot.set("Market data connected" if k["alpaca"] else "Market data: no key", "pos" if k["alpaca"] else "warn")

    def _refresh_state(self):
        models_ok = self.registry.all_loaded
        heavy = (DatasetLoadWorker, TrainingWorker, EvaluationWorker)
        busy = self._pipeline_active or any(isinstance(w, heavy) and w.isRunning() for w in self._active_workers)
        self.training_view.set_state(dataset_loaded=self.current_dataset_df is not None, models_ready=models_ok, busy=busy)
        self._sync_pills()
        self.hub.state_changed.emit()

    def _busy(self, busy, msg=""):
        self.task.setText(msg if busy else "Idle")
        self.busy_bar.setVisible(busy)
        self.cancel_btn.setVisible(busy)

    def _cancel_all(self):
        if self._training_worker is not None and self._training_worker.isRunning():
            self._cancel_training()
        if self.hub._scan_worker is not None:
            self.hub._scan_worker.stop()
        self.cancel_btn.setEnabled(False)
        QTimer.singleShot(1500, lambda: self.cancel_btn.setEnabled(True))

    def _stamp(self):
        from datetime import datetime
        self.stamp.setText("Updated " + datetime.now().strftime("%H:%M:%S"))

    def _hub_error(self, src, msg):
        self.statusBar().showMessage(f"{src}: {msg}", 9000)
        if src == "search":
            QMessageBox.warning(self, "Search failed", msg)

    def _startup(self):
        self._startup_check()
        self._refresh_state()
        if self.registry.all_loaded and keys_ok()["news"] and not self.settings.value("no_autoload"):
            last = self.settings.value("last_symbol", "")
            self.hub.scan()
            if last:
                self.hub.search(last)

    # ------------------------------------------------------------------ theme / misc
    def set_theme(self, name):
        theme.set_theme(name)
        icons.clear_cache()
        app = QApplication.instance()
        app.setPalette(theme.build_palette())
        app.setStyleSheet(theme.build_stylesheet())
        self.settings.setValue("theme", theme.current())
        self._sync_theme_icon()
        for t in self.tabs.values():
            t.restyle()
        for lb in self.findChildren(QLabel):
            if lb.property("ckey"):
                lb.setStyleSheet(f"color: {theme.c(lb.property('ckey'))};")
            elif lb.property("bgkey"):
                lb.setStyleSheet(f"background: {theme.c(lb.property('bgkey'))}; border-radius: 2px;")
        self.hub.theme_changed.emit()
        for d in self.docks.values():
            d.retheme()
        for w in self.findChildren(QWidget):
            w.update()

    def toggle_theme(self):
        self.set_theme("light" if theme.current() == "dark" else "dark")

    def _sync_theme_icon(self):
        self.theme_btn.setIcon(icons.icon("sun" if theme.current() == "dark" else "moon"))
        self.theme_btn.setProperty("icon_name", "sun" if theme.current() == "dark" else "moon")

    def _reduce_motion(self, v):
        theme.set_reduce_motion(v)
        self.settings.setValue("reduce_motion", "true" if v else "false")

    def _export_active(self):
        from PySide6.QtWidgets import QFileDialog
        w = QApplication.focusWidget()
        while w is not None and not hasattr(w, "export_csv"):
            w = w.parentWidget()
        if w is None or w.csv_rows() is None:
            self.statusBar().showMessage("Focus a panel that supports CSV export (watchlist, news feed) first.", 5000)
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", f"{w.key}.csv", "CSV (*.csv)")
        if path:
            w.export_csv(path)

    def about(self):
        d = QDialog(self)
        d.setWindowTitle("About SentimentBench")
        lay = QVBoxLayout(d)
        lay.setContentsMargins(24, 20, 24, 20)
        t = QLabel(f"<h2>SentimentBench</h2><p>Version {config.APP_VERSION} · workstation interface</p>"
                   "<p>Financial-news sentiment: Naive Bayes, BERT, FinBERT and an Ensemble, compared side by side.<br>"
                   "The Buy / Sell / Hold rating is a sentiment signal, not investment advice.</p>"
                   "<p><b>Siddharth Singh Raghuvanshi</b> · 23AD1021<br>Ramrao Adik Institute of Technology</p>")
        t.setWordWrap(True)
        lay.addWidget(t)
        ok = QPushButton("Close")
        ok.clicked.connect(d.accept)
        lay.addWidget(ok, 0, Qt.AlignRight)
        d.exec()

    def closeEvent(self, event):
        busy = [w for w in self._active_workers if w.isRunning()]
        if self._training_worker is not None and self._training_worker.isRunning():
            if QMessageBox.question(self, "Training in progress", "Training is still running. Stop it and quit?\n"
                                    "Models already saved to disk are kept.") != QMessageBox.Yes:
                event.ignore()
                return
            self._training_worker.cancel()
        for w in busy:
            w.wait(8000)
        self.settings.setValue("geometry", self.saveGeometry())
        self._save_ws()
        self.hub.shutdown()
        event.accept()
