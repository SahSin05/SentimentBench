"""ui/v4/panels_market.py - Watchlist, Chart, News Feed, Model Verdicts, Signal (mini), Studies, Statistics, Bar headlines."""

import html

import pandas as pd
from PySide6.QtCore import (QAbstractListModel, QAbstractTableModel, QModelIndex, QObject, QRectF, QSize,
                            QSortFilterProxyModel, Qt, Signal)
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFrame, QHBoxLayout, QHeaderView, QInputDialog,
                               QLabel, QLineEdit, QListView, QMenu, QPushButton, QSizePolicy, QStyle, QStyledItemDelegate,
                               QTableView, QVBoxLayout, QWidget)

import config
from ui import icons, theme
from ui.v4 import draw
from ui.v4.chart import ChartWidget
from ui.v4.hub import CORE, keys_ok, time_ago
from ui.v4.panel import clear_layout, Panel, Segmented, flat_label, tool_button
from ui.v4.widgets import Canvas, Gauge, SignedBars

KEYS_BANNER = {"alpaca": "Alpaca keys are missing - prices and charts are unavailable. Add them to .env and restart.",
               "news": "NEWS_API_KEY is missing - live headlines and sentiment are unavailable. Add it to .env and restart."}


class Bus(QObject):
    """Chart option / selection bus shared by Chart, Studies, Statistics and Headlines panels."""
    option = Signal(str, object)
    bar_news = Signal(list, str)


class LivePanel(Panel):
    """Panel bound to the active symbol: skeleton while searching, empty / error / content states."""
    needs = "news"

    def __init__(self, hub):
        super().__init__(hub)
        self.link(hub.live_ready, self._live)
        self.link(hub.symbol_changed, lambda *_: None)
        hub.busy_changed.connect(self._busy)
        hub.state_changed.connect(self._keys)
        hub.theme_changed.connect(self._live)
        self._keys()
        self._live()

    def _keys(self):
        ok = keys_ok()
        self.set_banner("" if ok.get(self.needs, True) else KEYS_BANNER[self.needs], "warn")

    def _busy(self, busy, msg=""):
        if busy and self.linked and not self.hub.ticker:
            self.show_loading(msg or "Loading...")
        elif busy and self.linked and self.hub._search_worker is not None:
            self.show_loading(msg or "Loading...")

    def _live(self, *_):
        h = self.hub
        if not h.ticker or h.live is None:
            if h.news_error:
                self.show_error("Headlines unavailable", h.news_error)
            else:
                self.show_empty("No symbol loaded", "Pick a symbol in the watchlist or press Ctrl+K and type a ticker.")
            return
        if not h.news_rows:
            self.show_empty("No headlines found", h.news_error or "NewsAPI returned nothing for this company.")
            return
        self.show_content()
        self.on_live()

    def on_live(self):
        pass

    def on_relink(self):
        self._live()

    def refresh(self):
        self.hub.refresh()


# ============================================================= snapshot table (Watchlist / Scanner)
WATCH_COLS = [("symbol", "Symbol"), ("last", "Last"), ("chg", "Chg"), ("spark", "5D"), ("models", "N  B  F"),
              ("cons", "Consensus")]
SCAN_COLS = [("symbol", "Symbol"), ("last", "Last"), ("chg", "Chg"), ("models", "N  B  F"), ("cons", "Consensus"),
             ("score", "Score"), ("agree", "Agreement"), ("n", "Headlines"), ("rating", "Signal")]


class SnapModel(QAbstractTableModel):
    def __init__(self, hub, cols):
        super().__init__()
        self.hub, self.cols = hub, cols
        self.syms = hub.symbols()
        hub.snapshots_changed.connect(self.reload)
        hub.watchlists_changed.connect(self.reload)

    def reload(self):
        self.beginResetModel()
        self.syms = self.hub.symbols()
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.syms)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.cols)

    def headerData(self, s, o, role=Qt.DisplayRole):
        if o == Qt.Horizontal and role == Qt.DisplayRole:
            return self.cols[s][1]
        if o == Qt.Horizontal and role == Qt.TextAlignmentRole:
            return int(Qt.AlignLeft | Qt.AlignVCenter) if s == 0 else int(Qt.AlignRight | Qt.AlignVCenter) \
                if self.cols[s][0] in ("last", "chg", "score", "agree", "n") else int(Qt.AlignLeft | Qt.AlignVCenter)
        return None

    def sort_value(self, sym, snap, key):
        if key == "symbol":
            return sym
        if snap is None:
            return float("-inf")
        return {"last": snap.last, "chg": snap.chg_pct, "score": snap.score, "agree": snap.agree, "n": snap.n,
                "cons": (snap.mix.get("positive", 0) - snap.mix.get("negative", 0)) / max(snap.n, 1),
                "rating": snap.score, "models": snap.score, "spark": snap.chg_pct}.get(key) or float("-inf")

    def data(self, idx, role=Qt.DisplayRole):
        if not idx.isValid():
            return None
        sym = self.syms[idx.row()]
        snap = self.hub.snapshot(sym)
        if role == Qt.UserRole:
            return (sym, snap)
        if role == Qt.UserRole + 1:
            return self.sort_value(sym, snap, self.cols[idx.column()][0])
        if role == Qt.DisplayRole:
            return sym if idx.column() == 0 else ""
        return None


class SnapDelegate(QStyledItemDelegate):
    def __init__(self, cols, parent=None):
        super().__init__(parent)
        self.cols = cols

    def sizeHint(self, opt, idx):
        return QSize(40, 36)

    def paint(self, p, opt, idx):
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(opt.rect)
        sym, s = idx.data(Qt.UserRole)
        key = self.cols[idx.column()][0]
        if opt.state & QStyle.State_Selected:
            p.fillRect(r, theme.tint(theme.c("accent"), 0.12))
            if idx.column() == 0:
                p.fillRect(QRectF(r.left(), r.top(), 2, r.height()), theme.qc("accent"))
        elif opt.state & QStyle.State_MouseOver:
            p.fillRect(r, theme.tint(theme.c("track"), 0.6))
        p.setPen(QPen(theme.qc("hair"), 1))
        p.drawLine(r.bottomLeft(), r.bottomRight())
        pad = r.adjusted(8, 0, -8, 0)
        mono = theme.mono_font(12)
        faint = theme.qc("text_faint")
        if key == "symbol":
            draw.text(p, pad, sym, theme.ui_font(12.5, True), theme.qc("text"))
        elif s is None or (s.error and s.last is None and key != "symbol"):
            draw.text(p, pad, "-", mono, faint, draw.RIGHT_VC if key in ("last", "chg", "score", "agree", "n") else draw.LEFT_VC)
        elif key == "last":
            draw.text(p, pad, draw.fmt_price(s.last), mono, theme.qc("text"), draw.RIGHT_VC)
        elif key == "chg":
            c = s.chg_pct
            if c is None:
                draw.text(p, pad, "-", mono, faint, draw.RIGHT_VC)
            else:
                lab = "positive" if c > 0 else "negative" if c < 0 else "neutral"
                draw.text(p, pad, f"{theme.GLYPH[lab]} {abs(c):.2f}%", mono, QColor(theme.sentiment_color(lab)), draw.RIGHT_VC)
        elif key == "spark":
            draw.sparkline(p, QRectF(r.center().x() - 21, r.center().y() - 7, 42, 14), s.spark)
        elif key == "models":
            for i, m in enumerate(CORE):
                lab = s.models.get(m)
                if lab:
                    draw.glyph(p, r.left() + 14 + i * 16, r.center().y(), lab, 9)
                else:
                    p.setPen(QPen(faint, 1.2))
                    p.drawLine(r.left() + 10 + i * 16, r.center().y(), r.left() + 18 + i * 16, r.center().y())
        elif key == "cons":
            bar = QRectF(pad.left(), r.center().y() - 4, max(pad.width() - 34, 30), 8)
            draw.count_bar(p, bar, s.mix, 4)
            if s.n:
                draw.glyph(p, bar.right() + 14, r.center().y(), s.consensus, 9)
        elif key == "score":
            if s.score is None:
                draw.text(p, pad, "-", mono, faint, draw.RIGHT_VC)
            else:
                lab = "positive" if s.score > 0 else "negative" if s.score < 0 else "neutral"
                draw.text(p, pad, f"{s.score:+.1f}", mono, QColor(theme.sentiment_color(lab)), draw.RIGHT_VC)
        elif key == "agree":
            draw.text(p, pad, f"{s.agree:.0f}%" if s.n else "-", mono, theme.qc("text"), draw.RIGHT_VC)
        elif key == "n":
            draw.text(p, pad, str(s.n), mono, theme.qc("text"), draw.RIGHT_VC)
        elif key == "rating":
            lab = {"BUY": "positive", "SELL": "negative"}.get(s.rating, "neutral")
            col = QColor(theme.sentiment_color(lab))
            draw.chip(p, QRectF(pad.left(), r.center().y() - 9, 52, 18), f"{theme.GLYPH[lab]} {s.rating}", col,
                      theme.tint(col.name(), 0.16))
        p.restore()


class SnapProxy(QSortFilterProxyModel):
    def __init__(self):
        super().__init__()
        self.setSortRole(Qt.UserRole + 1)
        self.text = ""

    def set_text(self, t):
        self.text = t.strip().upper()
        self.invalidateFilter()

    def filterAcceptsRow(self, row, parent):
        sym = self.sourceModel().syms[row]
        return not self.text or self.text in sym


def make_table(model, cols, hub, proxy):
    t = QTableView()
    t.setModel(proxy)
    t.setItemDelegate(SnapDelegate(cols, t))
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setShowGrid(False)
    t.setMouseTracking(True)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(36)
    t.setSortingEnabled(True)
    t.sortByColumn(-1, Qt.AscendingOrder)
    t.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    t.setContextMenuPolicy(Qt.CustomContextMenu)
    t.setFrameShape(QFrame.NoFrame)
    return t


class WatchlistPanel(Panel):
    key, title = "watchlist", "Watchlist"

    def __init__(self, hub):
        super().__init__(hub)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(0)
        top = QWidget()
        tl = QHBoxLayout(top)
        tl.setContentsMargins(10, 8, 10, 8)
        tl.setSpacing(6)
        self.combo = QComboBox()
        self.combo.setToolTip("Named watchlists")
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter")
        self.filter.setClearButtonEnabled(True)
        add = tool_button("plus", "New list")
        add.clicked.connect(self._new_list)
        tl.addWidget(self.combo, 1)
        tl.addWidget(self.filter, 1)
        tl.addWidget(add)
        self.body.addWidget(top)
        self.model = SnapModel(hub, WATCH_COLS)
        self.proxy = SnapProxy()
        self.proxy.setSourceModel(self.model)
        self.table = make_table(self.model, WATCH_COLS, hub, self.proxy)
        hh = self.table.horizontalHeader()
        hh.setStretchLastSection(True)
        for i, w in enumerate((74, 70, 84, 58, 62)):
            self.table.setColumnWidth(i, w)
        self.body.addWidget(self.table, 1)
        foot = QPushButton("Add symbol            Ctrl K")
        foot.setProperty("variant", "ghost")
        foot.setCursor(Qt.PointingHandCursor)
        foot.clicked.connect(lambda: self.window().focus_command() if hasattr(self.window(), "focus_command") else None)
        self.body.addWidget(foot)
        self.filter.textChanged.connect(self.proxy.set_text)
        self.combo.activated.connect(lambda i: hub.set_active_list(self.combo.itemText(i)))
        self.table.clicked.connect(self._clicked)
        self.table.customContextMenuRequested.connect(self._menu)
        hub.watchlists_changed.connect(self._sync_lists)
        hub.symbol_changed.connect(self._select)
        self._sync_lists()
        self.show_content()

    def _sync_lists(self):
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems(list(self.hub.lists))
        self.combo.setCurrentText(self.hub.active_list)
        self.combo.blockSignals(False)

    def _sym_at(self, proxy_idx):
        return self.model.syms[self.proxy.mapToSource(proxy_idx).row()]

    def _clicked(self, idx):
        self.hub.search(self._sym_at(idx))

    def _select(self, sym):
        if sym in self.model.syms:
            src = self.model.index(self.model.syms.index(sym), 0)
            self.table.selectRow(self.proxy.mapFromSource(src).row())

    def _new_list(self):
        name, ok = QInputDialog.getText(self, "New watchlist", "List name")
        if ok and name.strip():
            self.hub.new_list(name)

    def _menu(self, pos):
        idx = self.table.indexAt(pos)
        m = QMenu(self)
        if idx.isValid():
            sym = self._sym_at(idx)
            m.addAction(f"Open {sym}", lambda: self.hub.search(sym))
            m.addAction("Move up", lambda: self._move(sym, -1))
            m.addAction("Move down", lambda: self._move(sym, 1))
            m.addAction("Remove", lambda: self.hub.remove_symbol(sym))
            m.addSeparator()
        m.addAction("Rescan list (inference only)", lambda: self.hub.scan(force=True))
        m.addAction("Rename list...", self._rename)
        m.addAction("Delete list", self.hub.delete_list)
        m.exec(self.table.viewport().mapToGlobal(pos))

    def _rename(self):
        name, ok = QInputDialog.getText(self, "Rename watchlist", "New name", text=self.hub.active_list)
        if ok:
            self.hub.rename_list(name)

    def _move(self, sym, d):
        s = self.hub.symbols()
        i = s.index(sym)
        j = max(0, min(len(s) - 1, i + d))
        s.insert(j, s.pop(i))
        self.hub.set_order(s)

    def refresh(self):
        self.hub.scan(force=True)

    def csv_rows(self):
        rows = []
        for sym in self.hub.symbols():
            s = self.hub.snapshot(sym)
            rows.append([sym, s and s.last, s and s.chg_pct, s and s.score, s and s.rating])
        return ["symbol", "last", "chg_pct", "score", "rating"], rows


# ============================================================================= Chart
class ChartPanel(Panel):
    key, title, header_height = "chart", "Chart", 46

    def __init__(self, hub):
        super().__init__(hub)
        self.body.setContentsMargins(6, 6, 6, 4)
        self.chart = ChartWidget()
        self.body.addWidget(self.chart, 1)
        hub.symbol_changed.connect(lambda *_: self._header())
        hub.market_ready.connect(self._market)
        hub.live_ready.connect(self._news)
        hub.quote_updated.connect(self._quote)
        hub.busy_changed.connect(lambda b, m="": b and not hub.market and self.show_loading(m or "Loading chart..."))
        hub.theme_changed.connect(lambda: (self.chart._dirty(), self._header()))
        hub.state_changed.connect(self._keys)
        hub.bus.option.connect(self._option)
        self.chart.bar_selected.connect(self._bar)
        self._keys()
        self._market()

    def header_widget(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.h_sym = flat_label("", "text", 16, bold=True)
        self.h_co = flat_label("", "text_faint", 11.5)
        self.h_co.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.h_co.setMinimumWidth(0)
        self.h_px = flat_label("", "text", 19, mono=True, bold=True)
        self.h_chg = flat_label("", "text_muted", 12, mono=True)
        lay.addWidget(self.h_sym)
        lay.addWidget(self.h_co)
        lay.addWidget(self.h_px)
        lay.addWidget(self.h_chg)
        lay.addStretch(1)
        self.ranges = Segmented([(k, k) for k in ("1D", "1W", "1M", "3M", "1Y")], self.hub.period if self.hub.period in
                                ("1D", "1W", "1M", "3M", "1Y") else "1M")
        self.ranges.changed.connect(self.hub.set_period)
        lay.addWidget(self.ranges)
        self.mode_btns = {}
        for name, tip in (("candles", "Candles"), ("line", "Line"), ("area", "Area")):
            b = tool_button(name, tip, True)
            b.setChecked(name == "candles")
            b.clicked.connect(lambda _=False, n=name: self.hub.bus.option.emit("mode", {"candles": "candle"}.get(n, n)))
            self.mode_btns[name] = b
            lay.addWidget(b)
        meas = tool_button("measure", "Measure: Shift + drag on the chart")
        meas.setEnabled(False)
        png = tool_button("camera", "Save PNG")
        png.clicked.connect(self._png)
        rs = tool_button("reset", "Reset zoom (double-click)")
        rs.clicked.connect(lambda: self.chart.reset_view())
        for b in (meas, png, rs):
            lay.addWidget(b)
        self._header()
        return w

    def _png(self):
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(self, "Save chart", f"{self.hub.ticker or 'chart'}.png", "PNG (*.png)")
        if path:
            self.chart.export_png(path)

    def _keys(self):
        self.set_banner("" if keys_ok()["alpaca"] else KEYS_BANNER["alpaca"], "warn")

    def _header(self, *_):
        h = self.hub
        self.h_sym.setText(h.ticker or "-")
        self.h_co.setText(h.company)
        self._quote()
        for lab in (self.h_sym, self.h_co, self.h_px):
            pass
        self.h_sym.setStyleSheet(f"color: {theme.c('text')};")
        self.h_co.setStyleSheet(f"color: {theme.c('text_faint')};")
        self.h_px.setStyleSheet(f"color: {theme.c('text')};")

    def _quote(self):
        m = self.hub.market
        if m is None or m.latest_price is None:
            self.h_px.setText("-")
            self.h_chg.setText("")
            return
        self.h_px.setText(f"{m.latest_price:,.2f}")
        if m.previous_close:
            d = m.latest_price - m.previous_close
            pc = d / m.previous_close * 100
            lab = "positive" if d > 0 else "negative" if d < 0 else "neutral"
            self.h_chg.setText(f"{theme.GLYPH[lab]} {abs(d):.2f} ({pc:+.2f}%)")
            self.h_chg.setStyleSheet(f"color: {theme.sentiment_color(lab)};")

    def _market(self):
        h = self.hub
        m = h.market
        if not h.ticker:
            self.show_empty("No symbol loaded", "Pick a symbol in the watchlist or press Ctrl+K and type a ticker.")
            return
        if m is None or m.bars is None or m.bars.empty:
            self.show_error("Market data unavailable", h.market_error or (m.error if m else "") or "No price bars returned.")
            return
        self.show_content()
        self.chart.set_data(m.bars, h.ticker)
        self._news()
        self._header()

    def _news(self):
        h = self.hub
        if h.live is None:
            return
        items = [{"time": r.time, "net": r.net, "label": r.label, "headline": r.headline, "idx": r.idx}
                 for r in h.news_rows]
        self.chart.set_news(items)
        try:
            self.chart.set_sentiment(h.live.timeline())
        except Exception:  # noqa: BLE001
            pass

    def _option(self, key, val):
        self.chart.set_option(key, val)
        if key == "mode":
            for n, b in self.mode_btns.items():
                b.setChecked({"candles": "candle"}.get(n, n) == val)

    def _bar(self, i):
        items = self.chart.news_for_bar(i)
        self.hub.bus.bar_news.emit(items, self.chart.bar_label(i))
        if items and "idx" in items[0]:
            self.hub.select_headline(items[0]["idx"])

    def refresh(self):
        self.hub.refresh()

    def apply_theme(self):
        super().apply_theme()
        self.chart._dirty()


# ============================================================================ News feed
class NewsModel(QAbstractListModel):
    def __init__(self):
        super().__init__()
        self.all, self.rows, self.flt, self.sortk = [], [], "all", "time"

    def set_rows(self, rows):
        self.all = rows
        self.rebuild()

    def rebuild(self):
        self.beginResetModel()
        rows = [r for r in self.all if (self.flt == "all" or (self.flt == "positive" and r.label == "positive")
                                         or (self.flt == "negative" and r.label == "negative")
                                         or (self.flt == "disagree" and not r.full))]
        if self.sortk == "strength":
            rows = sorted(rows, key=lambda r: -abs(r.net))
        elif self.sortk == "disagree":
            rows = sorted(rows, key=lambda r: (r.full, -abs(r.net)))
        else:
            rows = sorted(rows, key=lambda r: (pd.Timestamp.min.tz_localize("UTC") if pd.isna(r.time) else r.time),
                          reverse=True)
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def data(self, idx, role=Qt.DisplayRole):
        if idx.isValid() and role == Qt.UserRole:
            return self.rows[idx.row()]
        return None


class NewsDelegate(QStyledItemDelegate):
    H = 66

    def sizeHint(self, opt, idx):
        return QSize(100, self.H)

    def paint(self, p, opt, idx):
        row = idx.data(Qt.UserRole)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(opt.rect)
        if opt.state & QStyle.State_Selected:
            p.fillRect(r, theme.tint(theme.c("accent"), 0.12))
            p.fillRect(QRectF(r.left(), r.top(), 2, r.height()), theme.qc("accent"))
        elif opt.state & QStyle.State_MouseOver:
            p.fillRect(r, theme.tint(theme.c("track"), 0.6))
        p.setPen(QPen(theme.qc("hair"), 1))
        p.drawLine(r.bottomLeft(), r.bottomRight())
        x, w = r.left() + 12, r.width() - 24
        draw.text(p, QRectF(x, r.top() + 6, w, 14), f"{time_ago(row.time)} · {row.source}", theme.ui_font(10.5),
                  theme.qc("text_faint"))
        p.setFont(theme.ui_font(12))
        p.setPen(theme.qc("text"))
        p.drawText(QRectF(x, r.top() + 21, w, 30), Qt.TextWordWrap | Qt.AlignLeft | Qt.AlignTop,
                   draw.elide(p, row.headline, w * 1.9))
        y = r.bottom() - 12
        cx = x
        for m in CORE:
            pr = row.preds.get(m)
            lab = pr["label"] if pr else "neutral"
            draw.model_square(p, cx, y, m, 7)
            draw.glyph(p, cx + 16, y, lab, 8)
            cx += 30
        full = row.full
        col = QColor(theme.c("pos" if full else "warn"))
        txt = f"{'✓' if full else '!'} {row.agree}/{row.total} agree"
        bw = 82
        draw.chip(p, QRectF(r.right() - bw - 12, y - 8, bw, 16), txt, col, theme.tint(col.name(), 0.16),
                  theme.ui_font(10, True))
        p.restore()


class NewsFeedPanel(LivePanel):
    key, title = "news", "News feed"

    def __init__(self, hub):
        super().__init__(hub)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(0)
        bar = QWidget()
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(10, 8, 10, 8)
        bl.setSpacing(4)
        self.pills = Segmented([("all", "All"), ("positive", "Positive"), ("negative", "Negative"),
                                ("disagree", "Disagree")], "all")
        self.pills.changed.connect(self._filter)
        bl.addWidget(self.pills)
        bl.addStretch(1)
        self.sort_btn = QPushButton("Sort: Newest")
        self.sort_btn.setProperty("variant", "secondary")
        sm = QMenu(self)
        for k, t in (("time", "Newest"), ("strength", "Strongest sentiment"), ("disagree", "Disagreement first")):
            sm.addAction(t, lambda k=k, t=t: self._sort(k, t))
        self.sort_btn.setMenu(sm)
        bl.addWidget(self.sort_btn)
        self.body.addWidget(bar)
        self.model = NewsModel()
        self.view = QListView()
        self.view.setModel(self.model)
        self.view.setItemDelegate(NewsDelegate(self.view))
        self.view.setMouseTracking(True)
        self.view.setFrameShape(QFrame.NoFrame)
        self.view.setUniformItemSizes(True)
        self.view.clicked.connect(lambda i: hub.select_headline(i.data(Qt.UserRole).idx))
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body.addWidget(self.view, 1)
        hub.headline_selected.connect(self._sel)
        self._live()

    def _filter(self, k):
        self.model.flt = k
        self.model.rebuild()

    def _sort(self, k, t):
        self.model.sortk = k
        self.sort_btn.setText(f"Sort: {t.split(' ')[0]}")
        self.model.rebuild()

    def on_live(self):
        self.model.set_rows(list(self.hub.news_rows))
        self._sel(self.hub.selected)

    def _sel(self, idx):
        for i, r in enumerate(self.model.rows):
            if r.idx == idx:
                self.view.setCurrentIndex(self.model.index(i))
                self.view.scrollTo(self.model.index(i))
                return

    def csv_rows(self):
        return (["time", "source", "headline", "consensus", "agree", "NB", "BERT", "FinBERT"],
                [[r.time, r.source, r.headline, r.label, f"{r.agree}/{r.total}"] +
                 [(r.preds.get(m) or {}).get("label", "") for m in CORE] for r in self.model.rows])


# ============================================================================ Verdicts
class VerdictCanvas(Canvas):
    def __init__(self, hub):
        super().__init__()
        self.hub = hub
        self.setMinimumHeight(150)

    def paint(self, p, r):
        h = self.hub
        row = next((x for x in h.news_rows if x.idx == h.selected), None)
        if row is None:
            return
        draw.text(p, QRectF(0, 0, 60, 18), "Selected", theme.ui_font(11, True), theme.qc("text_faint"))
        p.setFont(theme.ui_font(12))
        p.setPen(theme.qc("text"))
        p.drawText(QRectF(62, 0, r.width() - 62, 18), Qt.AlignLeft | Qt.AlignVCenter,
                   draw.elide(p, row.headline, r.width() - 70))
        cols = [(0, 110, "MODEL"), (110, 100, "VERDICT"), (210, r.width() - 210 - 190, "PROBABILITY"),
                (r.width() - 190, 90, "CONFIDENCE"), (r.width() - 100, 100, "TEST F1")]
        for x, w, t in cols:
            draw.text(p, QRectF(x, 26, w, 14), t, theme.title_font(10), theme.qc("text_faint"),
                      draw.RIGHT_VC if t in ("CONFIDENCE", "TEST F1") else draw.LEFT_VC)
        y = 46
        for m in ("Naive Bayes", "BERT", "FinBERT", "Ensemble"):
            pr = row.preds.get(m) or row.ensemble if m == "Ensemble" else row.preds.get(m)
            if m == "Ensemble":
                pr = row.ensemble
            cy = y + 14
            draw.model_square(p, 0, cy, m, 9)
            draw.text(p, QRectF(16, cy - 9, 96, 18), m, theme.ui_font(12, True), theme.qc("text"))
            if pr:
                lab = pr["label"]
                draw.text(p, QRectF(110, cy - 9, 100, 18), theme.sentiment_text(lab), theme.ui_font(12, True),
                          QColor(theme.sentiment_color(lab)))
                draw.prob_bar(p, QRectF(210, cy - 4, cols[2][1] - 14, 8), pr.get("distribution") or {}, 4)
                draw.text(p, QRectF(r.width() - 190, cy - 9, 90, 18), f"{pr.get('confidence', 0):.0%}",
                          theme.mono_font(12), theme.qc("text"), draw.RIGHT_VC)
            f1 = h.test_f1(m)
            draw.text(p, QRectF(r.width() - 100, cy - 9, 100, 18), "-" if f1 is None else f"{f1:.3f}",
                      theme.mono_font(12), theme.qc("text_muted"), draw.RIGHT_VC)
            y += 30


class VerdictsPanel(LivePanel):
    key, title = "verdicts", "Model verdicts"

    def __init__(self, hub):
        super().__init__(hub)
        self.canvas = VerdictCanvas(hub)
        self.body.addWidget(self.canvas, 1)
        hub.headline_selected.connect(lambda *_: self.canvas.update())
        hub.report_ready.connect(self.canvas.update)
        self._live()

    def on_live(self):
        self.canvas.update()


# ============================================================================== Signal
def verdict_text(rating, conf):
    lab = {"BUY": "positive", "SELL": "negative"}.get(rating, "neutral")
    return lab, f"{theme.GLYPH[lab]} {rating} signal · {conf.lower()} confidence"


class SignalPanel(LivePanel):
    key, title = "signal_mini", "Signal"

    def __init__(self, hub):
        super().__init__(hub)
        self.gauge = Gauge()
        self.verdict = flat_label("", "text", 13, bold=True, align=Qt.AlignHCenter)
        self.bars = SignedBars()
        self.note = flat_label("Sentiment-derived signal. Not investment advice.", "text_faint", 11,
                               align=Qt.AlignHCenter)
        self.note.setWordWrap(True)
        for w in (self.gauge, self.verdict, self.bars, self.note):
            self.body.addWidget(w)
        self._live()

    def on_live(self):
        r = self.hub.rating
        if r is None or not r.is_valid:
            self.show_empty("Signal unavailable", getattr(r, "rationale", "") or "No rating could be computed.")
            return
        self.gauge.set_score(r.composite_score)
        lab, txt = verdict_text(r.rating, r.confidence)
        self.verdict.setText(txt)
        self.verdict.setStyleSheet(f"color: {theme.sentiment_color(lab)};")
        self.bars.set_items([(m.model_name, m.net_score, None) for m in r.per_model])


# ============================================================================== Studies etc
class StudiesPanel(Panel):
    key, title = "studies", "Studies"

    def __init__(self, hub):
        super().__init__(hub)
        self.seg = Segmented([("candle", "Candles"), ("line", "Line"), ("area", "Area")], "candle", variant="seg")
        self.seg.changed.connect(lambda k: hub.bus.option.emit("mode", k))
        self.body.addWidget(self.seg)
        self.body.addSpacing(4)
        rows = [("sma20", "SMA 20", "20", "warn"), ("sma50", "SMA 50", "50", "bert"),
                ("bb", "Bollinger bands", "20, 2.0", "accent"), ("volume", "Volume", "", "text_faint"),
                ("sent", "Sentiment pane", "5-day rolling", "pos"), ("news", "News markers", "", "neg")]
        self.checks = {}
        for key, name, param, col in rows:
            row = QWidget()
            hl = QHBoxLayout(row)
            hl.setContentsMargins(0, 2, 0, 2)
            cb = QCheckBox(name)
            cb.setChecked(True)
            cb.toggled.connect(lambda v, k=key: hub.bus.option.emit(k, v))
            key_lbl = QLabel()
            key_lbl.setFixedSize(14, 4)
            key_lbl.setProperty("bgkey", col)
            key_lbl.setStyleSheet(f"background: {theme.c(col)}; border-radius: 2px;")
            hl.addWidget(key_lbl)
            hl.addWidget(cb, 1)
            hl.addWidget(flat_label(param, "text_faint", 11, mono=True))
            self.body.addWidget(row)
            self.checks[key] = cb
        self.body.addStretch(1)
        self.show_content()


class StatsPanel(Panel):
    key, title = "stats", "Period statistics"

    def __init__(self, hub):
        super().__init__(hub)
        self.vals = {}
        for k, name in (("high", "High"), ("low", "Low"), ("ret", "Return"), ("vol", "Volatility (ann.)"),
                        ("avg_vol", "Avg volume")):
            row = QHBoxLayout()
            row.addWidget(flat_label(name, "text_muted", 12))
            row.addStretch(1)
            v = flat_label("-", "text", 12.5, mono=True, bold=True)
            row.addWidget(v)
            self.body.addLayout(row)
            self.vals[k] = v
        self.body.addStretch(1)
        hub.market_ready.connect(self._upd)
        self._upd()
        self.show_content()

    def _upd(self):
        m = self.hub.market
        if m is None or m.bars is None or m.bars.empty:
            for v in self.vals.values():
                v.setText("-")
            return
        b = m.bars
        c = b["Close"].astype(float)
        ret = (c.iloc[-1] / float(b["Open"].iloc[0]) - 1) * 100
        step = pd.Series(b.index).diff().median()
        per_year = 252 * 6.5 * 3600 / max(step.total_seconds(), 1) if step < pd.Timedelta(days=1) else 252
        vol = c.pct_change().std() * (per_year ** 0.5) * 100
        self.vals["high"].setText(f"{b['High'].max():,.2f}")
        self.vals["low"].setText(f"{b['Low'].min():,.2f}")
        self.vals["ret"].setText(f"{ret:+.2f}%")
        self.vals["ret"].setStyleSheet(f"color: {theme.c('pos' if ret >= 0 else 'neg')};")
        self.vals["vol"].setText(f"{vol:.1f}%")
        v = b["Volume"].mean()
        self.vals["avg_vol"].setText(f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1e3:.1f}K")


class BarHeadlinesPanel(Panel):
    key, title = "bar_news", "Headlines on selected bar"

    def __init__(self, hub):
        super().__init__(hub)
        self.lab = flat_label("Click a bar on the chart", "text_faint", 11.5)
        self.body.addWidget(self.lab)
        self.box = QVBoxLayout()
        self.box.setSpacing(6)
        self.body.addLayout(self.box)
        self.body.addStretch(1)
        hub.bus.bar_news.connect(self._set)
        self.show_content()

    def _set(self, items, label):
        clear_layout(self.box)
        self.lab.setText(label or "Click a bar on the chart")
        if not items:
            self.box.addWidget(flat_label("No headlines on this bar.", "text_faint", 12))
        for it in items[:2]:
            f = QFrame()
            f.setObjectName("card")
            fl = QVBoxLayout(f)
            fl.setContentsMargins(8, 6, 8, 6)
            col = theme.sentiment_color(it.get("label", "neutral"))
            t = QLabel(f"<span style='color:{col}'>{theme.GLYPH.get(it.get('label'), '●')}</span> "
                       f"{html.escape(it.get('headline', ''))}")
            t.setWordWrap(True)
            fl.addWidget(t)
            self.box.addWidget(f)
