"""ui/v4/panels_desk.py - News Desk, Signal workspace and Scanner panels."""

import html

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

import config
from core.workers import ExplainWorker
from ui import theme
from ui.v4 import draw
from ui.v4.hub import CORE, time_ago
from ui.v4.panel import clear_layout, flat_label
from ui.v4.panels_market import (LivePanel, SCAN_COLS, SnapModel, SnapProxy, make_table, verdict_text)
from ui.v4.panel import Panel
from ui.v4.widgets import AgreeSquares, Canvas, Gauge, HeadlineBars, Meter3, SignedBars, StackBar, card


def _row(hub):
    return next((r for r in hub.news_rows if r.idx == hub.selected), None)


# ============================================================================ Headline detail
class ModelCard(Canvas):
    def __init__(self, model):
        super().__init__()
        self.model, self.pred = model, None
        self.setMinimumHeight(92)

    def set_pred(self, pred):
        self.pred = pred
        self.update()

    def paint(self, p, r):
        p.setPen(theme.qc("hair"))
        p.setBrush(theme.qc("raised"))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
        draw.model_square(p, 12, 20, self.model, 9)
        draw.text(p, QRectF(28, 10, r.width() - 40, 20), self.model, theme.ui_font(12, True), theme.qc("text"))
        if not self.pred:
            draw.text(p, QRectF(12, 36, r.width() - 24, 20), "not available", theme.ui_font(11), theme.qc("text_faint"))
            return
        lab = self.pred["label"]
        col = QColor(theme.sentiment_color(lab))
        draw.text(p, QRectF(12, 34, r.width() - 24, 20), theme.sentiment_text(lab), theme.ui_font(13, True), col)
        d = self.pred.get("distribution") or {}
        draw.prob_bar(p, QRectF(12, 60, r.width() - 24, 8), d, 4)
        draw.text(p, QRectF(12, 72, r.width() - 24, 16),
                  f"pos {d.get('positive', 0):.0%}   neu {d.get('neutral', 0):.0%}   neg {d.get('negative', 0):.0%}",
                  theme.mono_font(10.5), theme.qc("text_muted"))


class HeadlineDetailPanel(LivePanel):
    key, title = "headline_detail", "Headline detail"

    def __init__(self, hub):
        super().__init__(hub)
        head = QHBoxLayout()
        self.chip = QLabel()
        self.chip.setProperty("role", "chip")
        self.chip.setProperty("tone", "info")
        self.meta = flat_label("", "text_faint", 11.5)
        head.addWidget(self.chip)
        head.addWidget(self.meta)
        head.addStretch(1)
        self.body.addLayout(head)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.RichText)
        self.body.addWidget(self.text)
        grid = QGridLayout()
        grid.setSpacing(8)
        self.cards = {}
        for i, m in enumerate(("Naive Bayes", "BERT", "FinBERT", "Ensemble")):
            c = ModelCard(m)
            self.cards[m] = c
            grid.addWidget(c, i // 2, i % 2)
        self.body.addLayout(grid)
        self.agree = QLabel()
        self.agree.setWordWrap(True)
        self.body.addWidget(self.agree)
        self.body.addStretch(1)
        self._token = 0
        hub.headline_selected.connect(lambda *_: self._live())
        self._live()

    def on_live(self):
        row = _row(self.hub)
        if row is None:
            return
        self.chip.setText(self.hub.ticker)
        self.meta.setText(f"{row.source} · {time_ago(row.time)}")
        self._render(row, {})
        for m in CORE:
            self.cards[m].set_pred(row.preds.get(m))
        self.cards["Ensemble"].set_pred(row.ensemble or None)
        if row.full:
            lab = (row.ensemble or next(iter(row.preds.values()))).get("label", "neutral")
            top = max(row.preds.items(), key=lambda kv: kv[1].get("confidence", 0))
            conf = (row.ensemble or {}).get("confidence")
            msg = (f"<span style='color:{theme.c('pos')}'>✓ All three models agree</span>"
                   + (f" · Ensemble {conf:.0%} {lab}" if conf else "") + f" · highest confidence {top[0]} {top[1]['confidence']:.0%}")
        else:
            dis = [m for m, v in row.preds.items() if v["label"] != max(set(x["label"] for x in row.preds.values()),
                                                                          key=[x["label"] for x in row.preds.values()].count)]
            msg = (f"<span style='color:{theme.c('warn')}'>! {row.agree}/{row.total} agree</span>"
                   f" · models disagree: {', '.join(dis) or 'split vote'}")
        self.agree.setText(msg)
        if self.hub.registry.all_loaded:
            self._token += 1
            w = ExplainWorker(self.hub.registry, row.headline)
            tok = self._token
            w.finished_ok.connect(lambda t, ex, tk=tok, r=row: tk == self._token and self._render(r, ex))
            w.failed.connect(lambda e: None)
            self.hub._run(w)

    def _render(self, row, ex):
        toks = (ex.get("FinBERT") or ex.get("BERT") or {}).get("tokens") if ex else None
        lab = (ex.get("FinBERT") or {}).get("label", row.label) if ex else row.label
        col = theme.sentiment_color(lab)
        if not toks:
            body = html.escape(row.headline)
        else:
            q = QColor(col)
            parts = []
            for w, d in toks:
                if d > 0.04:
                    parts.append(f"<span style='background-color: rgba({q.red()},{q.green()},{q.blue()},0.18);"
                                 f" text-decoration: underline;'>{html.escape(w)}</span>")
                else:
                    parts.append(html.escape(w))
            body = " ".join(parts)
        self.text.setText(f"<div style='font-size:19px; line-height:140%; color:{theme.c('text')}'>{body}</div>")


class RecentSentimentPanel(LivePanel):
    key, title = "recent_sentiment", "Sentiment of recent headlines"

    def __init__(self, hub):
        super().__init__(hub)
        self.bars = HeadlineBars()
        self.bars.picked.connect(hub.select_headline)
        self.body.addWidget(self.bars, 1)
        hub.headline_selected.connect(lambda *_: self._live())
        self._live()

    def on_live(self):
        import pandas as pd
        rows = sorted(self.hub.news_rows, key=lambda r: pd.Timestamp.min.tz_localize("UTC") if pd.isna(r.time) else r.time)
        self.bars.set_rows(rows, self.hub.selected)


class CoveragePanel(LivePanel):
    key, title = "coverage", "Coverage summary"

    def __init__(self, hub):
        super().__init__(hub)
        self.body.addWidget(flat_label("CONSENSUS MIX", "text_faint", 10.5, bold=True))
        self.mix = StackBar(12)
        self.mix_txt = QLabel()
        self.agree = flat_label("", "text", 13, bold=True)
        self.rates = QVBoxLayout()
        self.src = QVBoxLayout()
        self.body.addWidget(self.mix)
        self.body.addWidget(self.mix_txt)
        self.body.addWidget(self.agree)
        self.body.addWidget(flat_label("POSITIVE RATE BY MODEL", "text_faint", 10.5, bold=True))
        self.body.addLayout(self.rates)
        self.body.addWidget(flat_label("HEADLINES PER SOURCE", "text_faint", 10.5, bold=True))
        self.body.addLayout(self.src)
        self.body.addStretch(1)
        self._live()

    @staticmethod
    def _clear(lay):
        clear_layout(lay)

    def _line(self, name, val, color=None):
        w = QWidget()
        hl = QHBoxLayout(w)
        hl.setContentsMargins(0, 0, 0, 0)
        n = QLabel(name)
        if color:
            n.setStyleSheet(f"color: {color};")
        hl.addWidget(n)
        hl.addStretch(1)
        hl.addWidget(flat_label(val, "text", 12, mono=True))
        return w

    def on_live(self):
        rows = self.hub.news_rows
        n = len(rows)
        mix = {k: sum(1 for r in rows if r.label == k) for k in ("positive", "neutral", "negative")}
        self.mix.set_mix(mix)
        self.mix_txt.setText(" &nbsp; ".join(f"<span style='color:{theme.sentiment_color(k)}'>{theme.GLYPH[k]} {v}</span>"
                                             for k, v in mix.items()))
        full = sum(1 for r in rows if r.full)
        self.agree.setText(f"{full}/{n} headlines where all three models agree")
        self._clear(self.rates)
        for m in CORE:
            pos = sum(1 for r in rows if (r.preds.get(m) or {}).get("label") == "positive")
            self.rates.addWidget(self._line(m, f"{pos / n:.0%}" if n else "-", theme.model_color(m)))
        self._clear(self.src)
        by = {}
        for r in rows:
            by[r.source or "unknown"] = by.get(r.source or "unknown", 0) + 1
        for s, c in sorted(by.items(), key=lambda kv: -kv[1])[:8]:
            self.src.addWidget(self._line(s, str(c)))


# ============================================================================ Signal workspace
class SignalBigPanel(LivePanel):
    key, title = "signal_gauge", "Sentiment signal"

    def __init__(self, hub):
        super().__init__(hub)
        self.gauge = Gauge(big=True)
        self.verdict = flat_label("", "text", 15, bold=True, align=Qt.AlignHCenter)
        self.meter = Meter3()
        self.bars = SignedBars()
        self.note = QLabel("<b>Not investment advice.</b> A sentiment-derived signal from news headlines only. "
                           "It is never combined with price data.")
        self.note.setWordWrap(True)
        self.note.setObjectName("card")
        self.note.setStyleSheet(f"padding: 10px; border: 1px solid {theme.c('border_strong')}; border-radius: 8px;")
        self.body.addWidget(self.gauge, 1)
        self.body.addWidget(self.verdict)
        self.body.addWidget(flat_label("CONFIDENCE", "text_faint", 10.5, bold=True))
        self.body.addWidget(self.meter)
        self.body.addWidget(flat_label("PER-MODEL NET SCORE", "text_faint", 10.5, bold=True))
        self.body.addWidget(self.bars)
        self.body.addWidget(self.note)
        self._live()

    def apply_theme(self):
        super().apply_theme()
        self.note.setStyleSheet(f"padding: 10px; border: 1px solid {theme.c('border_strong')}; border-radius: 8px;")

    def on_live(self):
        r = self.hub.rating
        if r is None or not r.is_valid:
            self.show_empty("Signal unavailable", getattr(r, "rationale", "") or "No rating could be computed.")
            return
        self.gauge.set_score(r.composite_score)
        lab, txt = verdict_text(r.rating, r.confidence)
        self.verdict.setText(txt)
        self.verdict.setStyleSheet(f"color: {theme.sentiment_color(lab)};")
        self.meter.set_level({"High": 3, "Moderate": 2, "Medium": 2}.get(r.confidence, 1))
        self.bars.set_items([(m.model_name, m.net_score, None) for m in r.per_model])


class ContributionPanel(LivePanel):
    key, title = "contribution", "Model contribution"

    def __init__(self, hub):
        super().__init__(hub)
        self.table = QTableWidget(3, 5)
        self.table.setHorizontalHeaderLabels(["Model", "Pos", "Neu", "Neg", "Net"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setMaximumHeight(3 * 34 + 30)
        self.formula = QLabel()
        self.formula.setObjectName("card")
        self.formula.setAlignment(Qt.AlignCenter)
        self.formula.setFont(theme.mono_font(13, True))
        self.body.addWidget(self.table)
        self.body.addWidget(self.formula)
        self.body.addStretch(1)
        self._live()

    def on_live(self):
        r = self.hub.rating
        if r is None or not r.is_valid:
            return
        for i, m in enumerate(r.per_model):
            vals = [m.model_name, f"{m.positive:.0f}%", f"{m.neutral:.0f}%", f"{m.negative:.0f}%", f"{m.net_score:+.1f}"]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment((Qt.AlignLeft if c == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                if c == 0:
                    from ui.v4.panels_lab import square_icon
                    it.setIcon(square_icon(theme.model_color(m.model_name)))
                else:
                    it.setFont(theme.mono_font(12))
                if c == 4:
                    it.setForeground(QColor(theme.c("pos" if m.net_score > 0 else "neg")))
                self.table.setItem(i, c, it)
        nets = " + ".join(f"{m.net_score:+.1f}" for m in r.per_model)
        self.formula.setText(f"(NB + BERT + FinBERT) / 3\n({nets}) / {len(r.per_model)} = {r.composite_score:+.1f}")


class ConfidencePanel(LivePanel):
    key, title = "confidence", "Confidence"

    def __init__(self, hub):
        super().__init__(hub)
        self.sq = AgreeSquares()
        self.sentence = QLabel()
        self.sentence.setWordWrap(True)
        self.meter = Meter3()
        self.body.addWidget(self.sq)
        self.body.addWidget(self.sentence)
        rule = flat_label("Confidence is downgraded whenever the models disagree headline by headline.", "text_faint", 11.5)
        rule.setWordWrap(True)
        self.body.addWidget(rule)
        self.body.addWidget(self.meter)
        self.body.addStretch(1)
        self._live()

    def on_live(self):
        rows = self.hub.news_rows
        flags = [r.full for r in rows]
        self.sq.set_flags(flags)
        k = sum(flags)
        self.sentence.setText(f"<b>{k} of {len(rows)}</b> analysed headlines have all three models in agreement "
                              f"({k / max(len(rows), 1):.0%}).")
        r = self.hub.rating
        if r is not None and r.is_valid:
            self.meter.set_level({"High": 3, "Moderate": 2, "Medium": 2}.get(r.confidence, 1))


class ContributingPanel(LivePanel):
    key, title = "contributing", "Contributing headlines"

    def __init__(self, hub):
        super().__init__(hub)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Headline", "Source", "Score"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setShowGrid(False)
        self.table.setWordWrap(True)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        h.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        h.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.cellClicked.connect(lambda r, c: hub.select_headline(self.table.item(r, 0).data(Qt.UserRole)))
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.addWidget(self.table)
        self._live()

    def on_live(self):
        rows = sorted(self.hub.news_rows, key=lambda r: -abs(r.net))
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            a = QTableWidgetItem(r.headline)
            a.setData(Qt.UserRole, r.idx)
            b = QTableWidgetItem(f"{r.source}\n{time_ago(r.time)}")
            c = QTableWidgetItem(f"{theme.GLYPH[r.label]} {100 * r.net:+.0f}")
            c.setFont(theme.mono_font(12, True))
            c.setForeground(QColor(theme.sentiment_color(r.label)))
            c.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            for col, it in enumerate((a, b, c)):
                self.table.setItem(i, col, it)
        self.table.resizeRowsToContents()


# ============================================================================ Scanner
class ScannerPanel(Panel):
    key, title = "scanner", "Scanner"

    def __init__(self, hub):
        super().__init__(hub)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(0)
        bar = QWidget()
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(10, 8, 10, 8)
        self.info = flat_label("Ranks the active watchlist by consensus score, agreement and headline count. "
                               "Inference only - no training.", "text_faint", 11.5)
        self.btn = QPushButton("Scan now")
        self.btn.setProperty("variant", "secondary")
        self.btn.clicked.connect(lambda: hub.scan(force=True))
        bl.addWidget(self.info, 1)
        bl.addWidget(self.btn)
        self.body.addWidget(bar)
        self.model = SnapModel(hub, SCAN_COLS)
        self.proxy = SnapProxy()
        self.proxy.setSourceModel(self.model)
        self.table = make_table(self.model, SCAN_COLS, hub, self.proxy)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.sortByColumn(5, Qt.DescendingOrder)
        self.table.clicked.connect(self._pick)
        self.body.addWidget(self.table, 1)
        self.strip = QLabel("Select a symbol to see its strongest headlines.")
        self.strip.setObjectName("card")
        self.strip.setWordWrap(True)
        self.strip.setMinimumHeight(86)
        self.strip.setMargin(10)
        self.strip.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.body.addWidget(self.strip)
        hub.snapshots_changed.connect(lambda: self._pick(self.table.currentIndex()))
        hub.busy_changed.connect(lambda b, m="": self.btn.setEnabled(not b) or self.btn.setToolTip(
            "A scan or search is already running." if b else ""))
        self.show_content()

    def _pick(self, idx):
        if not idx.isValid():
            return
        sym = self.model.syms[self.proxy.mapToSource(idx).row()]
        s = self.hub.snapshot(sym)
        if s is None or not s.headlines:
            self.strip.setText(f"<b>{sym}</b> - no scanned headlines yet. Click <i>Scan now</i> "
                               f"(requires loaded models and a NewsAPI key).")
            return
        lines = "".join(f"<div style='margin-top:4px'><span style='color:{theme.sentiment_color('positive' if h['score'] > 0 else 'negative')}'>"
                        f"{h['score']:+.0f}</span> &nbsp;{html.escape(h['text'])}</div>" for h in s.headlines)
        self.strip.setText(f"<b>{sym}</b> {html.escape(s.company)} · {s.rating} · score "
                           f"{'-' if s.score is None else f'{s.score:+.1f}'}{lines}")

    def refresh(self):
        self.hub.scan(force=True)
