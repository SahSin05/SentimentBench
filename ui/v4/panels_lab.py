"""ui/v4/panels_lab.py - Model Lab panels. Every figure comes from training_report.json (hub.report)."""

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout, QHeaderView, QLabel, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ui import icons, theme
from ui.v4 import draw
from ui.v4.panel import clear_layout, Panel, flat_label
from ui.v4.widgets import Canvas, Dumbbell, DotPlot, PairedBars

MODELS = ("Naive Bayes", "BERT", "FinBERT", "Ensemble")
SRC = {"financial_phrasebank": "Financial PhraseBank", "twitter_financial_news": "Twitter finance news"}


class ReportPanel(Panel):
    def __init__(self, hub):
        super().__init__(hub)
        hub.report_ready.connect(self._report)
        hub.theme_changed.connect(self._report)
        hub.eval_ready.connect(self._report)

    def _report(self):
        rep = self.hub.report
        if not rep.get("models"):
            self.show_empty("No evaluation report", "training_report.json was not found or is empty. Open "
                            "Dataset & Training and run an evaluation.")
            return
        self.show_content()
        self.fill(rep)

    def fill(self, rep):
        pass

    def refresh(self):
        self.hub.load_report()


def square_icon(color, s=10):
    pm = QPixmap(s + 2, s + 2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    p.drawRoundedRect(QRectF(1, 1, s, s), 2, 2)
    p.end()
    return QIcon(pm)


COLS = [("acc", "Acc.", False), ("f1", "F1", False), ("auc", "AUC", False), ("mcc", "MCC", False),
        ("f1_clean", "F1 clean", False), ("ece", "ECE ↓", True)]


class LeaderboardPanel(ReportPanel):
    key, title = "leaderboard", "Leaderboard"

    def __init__(self, hub):
        super().__init__(hub)
        self.table = QTableWidget(4, len(COLS) + 1)
        self.table.setHorizontalHeaderLabels(["Model"] + [c[1] for c in COLS])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setShowGrid(False)
        self.table.setFrameShape(QFrame.NoFrame)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.setMaximumHeight(4 * 38 + 34)
        self.body.addWidget(self.table)
        self.badge = QLabel()
        self.badge.setProperty("role", "chip")
        self.legend = flat_label("Accent fill = best in column. ECE: lower is better.", "text_faint", 11)
        self.foot = flat_label("", "text_faint", 11)
        self.foot.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.legend, 1)
        row.addWidget(self.badge)
        self.body.addLayout(row)
        self.body.addWidget(self.foot)
        self.body.addStretch(1)
        self._report()

    def fill(self, rep):
        ms = rep["models"]
        best = {}
        for k, _, low in COLS:
            vals = {m: ms[m][k] for m in MODELS if m in ms and ms[m].get(k) is not None}
            if vals:
                best[k] = (min if low else max)(vals, key=vals.get)
        for r, m in enumerate(MODELS):
            it = QTableWidgetItem(m)
            it.setIcon(square_icon(theme.model_color(m)))
            f = it.font()
            f.setBold(True)
            it.setFont(f)
            self.table.setItem(r, 0, it)
            for c, (k, _, low) in enumerate(COLS, 1):
                v = (ms.get(m) or {}).get(k)
                cell = QTableWidgetItem("-" if v is None else f"{v:.3f}")
                cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                cell.setFont(theme.mono_font(12.5, best.get(k) == m))
                if best.get(k) == m:
                    cell.setBackground(theme.tint(theme.c("accent"), 0.18))
                self.table.setItem(r, c, cell)
        n = (rep.get("dataset", {}).get("splits") or [0, 0, 0])[-1]
        ok, txt = self.hub.models_match_report()
        self.badge.setText(("✓ " if ok else "! ") + txt)
        self.badge.setProperty("tone", "pos" if ok else "warn")
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)
        self.foot.setText(f"Held-out test n = {n:,}. \"F1 clean\" excludes near-duplicate test rows. ECE is measured "
                          f"after temperature scaling; the Ensemble is not scaled.")


class MetricPanel(ReportPanel):
    key, title = "metrics", "Metric comparison"

    def __init__(self, hub):
        super().__init__(hub)
        self.plot = DotPlot()
        self.body.addWidget(self.plot, 1)
        row = QHBoxLayout()
        for m in MODELS:
            row.addWidget(flat_label(f"■ {m}", None, 11))
            row.itemAt(row.count() - 1).widget().setStyleSheet(f"color: {theme.model_color(m)};")
        row.addStretch(1)
        self.leg_row = row
        self.body.addLayout(row)
        self._report()

    def fill(self, rep):
        ms = rep["models"]
        self.plot.set_rows([(name, {m: (ms.get(m) or {}).get(k) for m in MODELS})
                            for name, k in (("Accuracy", "acc"), ("Macro-F1", "f1"), ("MCC", "mcc"), ("AUC", "auc"))])
        for i, m in enumerate(MODELS):
            self.leg_row.itemAt(i).widget().setStyleSheet(f"color: {theme.model_color(m)};")


class SplitBar(Canvas):
    def __init__(self):
        super().__init__()
        self.vals = [0, 0, 0]
        self.setFixedHeight(46)

    def paint(self, p, r):
        tot = sum(self.vals) or 1
        names = ("Train", "Validation", "Test")
        cols = ("accent", "warn", "pos")
        x = 0.0
        for v, n, c in zip(self.vals, names, cols):
            w = r.width() * v / tot
            p.setPen(Qt.NoPen)
            p.setBrush(theme.tint(theme.c(c), 0.85))
            p.drawRoundedRect(QRectF(x + 1, 0, max(w - 2, 2), 12), 3, 3)
            draw.text(p, QRectF(x, 18, max(w, 70), 14), f"{n}  {v:,}", theme.mono_font(10.5), theme.qc("text_muted"))
            x += w


class DatasetPanel(ReportPanel):
    key, title = "dataset", "Dataset & splits"

    def __init__(self, hub):
        super().__init__(hub)
        self.big = flat_label("-", "text", 34, mono=True, bold=True)
        self.big_sub = flat_label("labelled headlines after cleaning", "text_faint", 11.5)
        self.split = SplitBar()
        self.src = QVBoxLayout()
        self.dup = flat_label("", "text_muted", 12)
        for w in (self.big, self.big_sub, self.split):
            self.body.addWidget(w)
        self.body.addWidget(flat_label("TEST SPLIT BY SOURCE", "text_faint", 10.5, bold=True))
        self.body.addLayout(self.src)
        self.body.addWidget(self.dup)
        self.body.addStretch(1)
        self._report()

    def fill(self, rep):
        ds = rep.get("dataset", {})
        self.big.setText(f"{ds.get('rows', 0):,}")
        self.split.vals = list(ds.get("splits") or [0, 0, 0])
        self.split.update()
        clear_layout(self.src)
        bs = next(iter((rep.get("by_source") or {}).values()), {})
        tot = sum(v.get("n", 0) for v in bs.values()) or 1
        for k, v in bs.items():
            row = QHBoxLayout()
            row.addWidget(flat_label(SRC.get(k, k), "text", 12))
            row.addStretch(1)
            row.addWidget(flat_label(f"{v.get('n', 0):,}  ({v.get('n', 0) / tot:.0%})", "text_muted", 12, mono=True))
            w = QWidget()
            w.setLayout(row)
            self.src.addWidget(w)
        self.dup.setText(f"Near-duplicates: {rep.get('near_dup_pct', 0):.1f}% of rows")


class CalibrationPanel(ReportPanel):
    key, title = "calibration", "Calibration"

    def __init__(self, hub):
        super().__init__(hub)
        self.plot = PairedBars()
        self.body.addWidget(self.plot, 1)
        self._report()

    def fill(self, rep):
        ms = rep["models"]
        rows = []
        for m in MODELS:
            d = ms.get(m) or {}
            if d.get("ece") is None:
                continue
            rows.append((m, d.get("ece_raw", d["ece"]), None if m == "Ensemble" else d["ece"], d.get("T")))
        self.plot.set_rows(rows)


class SourcePanel(ReportPanel):
    key, title = "by_source", "Accuracy by data source"

    def __init__(self, hub):
        super().__init__(hub)
        self.plot = Dumbbell()
        self.body.addWidget(self.plot, 1)
        self._report()

    def fill(self, rep):
        bs = rep.get("by_source") or {}
        self.plot.set_rows([(m, (bs.get(m, {}).get("financial_phrasebank") or {}).get("acc"),
                             (bs.get(m, {}).get("twitter_financial_news") or {}).get("acc")) for m in MODELS])


def make_insights(rep) -> list:
    ms, pw = rep.get("models", {}), rep.get("pairwise", {})
    out = []
    best = rep.get("best") or max(ms, key=lambda m: ms[m].get("f1", 0))
    out.append(("check", f"{best} leads the board",
                f"Macro-F1 {ms[best]['f1']:.3f}, accuracy {ms[best]['acc']:.3f}, MCC {ms[best]['mcc']:.3f} on the held-out test set."))

    def p(a, b):
        return (pw.get(f"{a}|{b}") or {}).get("p")
    p1, p2 = p("BERT", "FinBERT"), p("FinBERT", "Ensemble")
    if p1 is not None:
        out.append(("scale", "FinBERT vs BERT is significant" if p1 < 0.05 else "FinBERT vs BERT is not significant",
                    f"McNemar p = {p1:.1e}."))
    if p2 is not None:
        out.append(("scale", "FinBERT vs Ensemble: no clear gap" if p2 >= 0.05 else "FinBERT vs Ensemble differ",
                    f"McNemar p = {p2:.3f}" + (" - the soft-vote Ensemble is statistically on par." if p2 >= 0.05 else ".")))
    e = ms.get("Ensemble")
    if e and e.get("ece") is not None:
        out.append(("warn", "Ensemble calibration caveat",
                    f"Ensemble ECE {e['ece']:.3f} is not temperature-scaled; the single models reach "
                    f"{min(ms[m]['ece'] for m in ('BERT', 'FinBERT') if m in ms):.3f} or better."))
    weak = min(ms, key=lambda m: ms[m].get("f1", 1))
    out.append(("info", f"{weak} is the weakest model", f"Macro-F1 {ms[weak]['f1']:.3f} - a bag-of-words baseline."))
    return out


class InsightsPanel(ReportPanel):
    key, title = "insights", "Insights"

    def __init__(self, hub):
        super().__init__(hub)
        self.box = QVBoxLayout()
        self.box.setSpacing(10)
        self.body.addLayout(self.box)
        self.body.addStretch(1)
        self._report()

    def fill(self, rep):
        clear_layout(self.box)
        for ic, head, text in make_insights(rep):
            row = QWidget()
            hl = QHBoxLayout(row)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(10)
            i = QLabel()
            col = theme.c("warn" if ic == "warn" else "pos" if ic == "check" else "accent")
            i.setPixmap(icons.pixmap(ic, col, 16))
            i.setAlignment(Qt.AlignTop)
            t = QLabel(f"<b>{head}</b><br><span style='color:{theme.c('text_muted')}'>{text}</span>")
            t.setWordWrap(True)
            hl.addWidget(i)
            hl.addWidget(t, 1)
            self.box.addWidget(row)


class LegacyPanel(Panel):
    """Hosts an existing v3 view (training dashboard, confusion matrices, playground) as a dockable panel."""

    def __init__(self, hub, key, title, widget, default_open=False):
        self.key, self.title, self.default_open = key, title, default_open
        super().__init__(hub)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.inner = widget
        self.body.addWidget(widget, 1)
        self.show_content()
