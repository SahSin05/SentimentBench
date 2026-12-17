"""ui/playground_view.py - Playground tab.

Type or paste any headline(s) - one per line - and see every model's
calibrated probabilities side by side (plus the soft-vote Ensemble and the
VADER reference). Select a row to see WHY: word-level occlusion
attributions for each model. Results export to CSV.
"""

import csv
import html

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPlainTextEdit, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QGroupBox, QComboBox, QFileDialog, QMessageBox,
    QGridLayout, QTextBrowser, QScrollArea, QSplitter
)

import config
from ui import theme
from ui.widgets import label, chip, button, tone, SentimentBar, Card

MODELS = ("Naive Bayes", "BERT", "FinBERT", "Ensemble")
EXAMPLES = [
    "Microsoft beats earnings expectations as cloud revenue surges 25%",
    "Regulators open antitrust probe into the company, shares slump in early trading",
    "The company will hold its annual general meeting on 14 May",
    "Operating profit fell to EUR 7.2 mn from EUR 9.1 mn, but guidance was raised",
    "Not bad at all: profit warning avoided as sales stabilise",
]


class PlaygroundView(QWidget):
    analyze_requested = Signal(list)   # list[str]
    explain_requested = Signal(str)

    def __init__(self):
        super().__init__()
        self._rows = []
        self._explanations = {}
        root = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(label("Try any headline", "h2"))
        top.addStretch()
        for i, ex in enumerate(EXAMPLES[:3]):
            b = button(f"Example {i + 1}", "secondary", ex)
            b.clicked.connect(lambda _=False, t=ex: self._append_example(t))
            top.addWidget(b)
        root.addLayout(top)

        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("Type or paste headlines here - one per line.  Ctrl+Enter to analyse.")
        self.input.setFixedHeight(96)
        root.addWidget(self.input)

        actions = QHBoxLayout()
        self.analyze_btn = button("Analyse", None, "Score every line with all models (Ctrl+Enter)")
        self.analyze_btn.clicked.connect(self._on_analyze)
        self.load_btn = button("Load file…", "secondary", "Load a .txt (one headline per line) or .csv (first column)")
        self.load_btn.clicked.connect(self._load_file)
        self.export_btn = button("Export CSV", "secondary")
        self.export_btn.clicked.connect(self._export)
        self.export_btn.setEnabled(False)
        self.status = label("", "faint")
        for w in (self.analyze_btn, self.load_btn, self.export_btn):
            actions.addWidget(w)
        actions.addWidget(self.status, 1)
        root.addLayout(actions)

        splitter = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Headline", "Naive Bayes", "BERT", "FinBERT", "Ensemble", "VADER", "Agree"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, 7):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_select)
        splitter.addWidget(self.table)

        detail_wrap = QWidget()
        dv = QVBoxLayout(detail_wrap)
        dv.setContentsMargins(0, 6, 0, 0)
        box = QGroupBox("Why? Per-model probabilities and word contributions")
        bv = QVBoxLayout(box)
        self.detail_hint = label("Select a row above to see the breakdown.", "empty")
        bv.addWidget(self.detail_hint)
        self.detail_grid_holder = QWidget()
        self.detail_grid = QGridLayout(self.detail_grid_holder)
        self.detail_grid.setHorizontalSpacing(12)
        self.bars = {}
        for r, name in enumerate(MODELS):
            n = label(name)
            n.setStyleSheet(f"font-weight: 700; border-left: 4px solid {theme.MODEL_COLORS[name]}; padding-left: 8px;")
            n.setFixedWidth(120)
            bar = SentimentBar()
            lab = label("", "mono")
            lab.setFixedWidth(150)
            self.detail_grid.addWidget(n, r, 0)
            self.detail_grid.addWidget(bar, r, 1)
            self.detail_grid.addWidget(lab, r, 2)
            self.bars[name] = (bar, lab)
        self.detail_grid_holder.hide()
        bv.addWidget(self.detail_grid_holder)

        arow = QHBoxLayout()
        arow.addWidget(label("Word contributions for:", "muted"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(MODELS)
        self.model_combo.setCurrentText("FinBERT")
        self.model_combo.currentTextChanged.connect(self._render_attribution)
        arow.addWidget(self.model_combo)
        arow.addWidget(label("green = pushes toward the model's prediction, red = pushes against", "faint"))
        arow.addStretch()
        bv.addLayout(arow)
        self.attr_view = QTextBrowser()
        self.attr_view.setMaximumHeight(120)
        self.attr_view.setOpenLinks(False)
        bv.addWidget(self.attr_view)
        dv.addWidget(box)
        splitter.addWidget(detail_wrap)
        splitter.setSizes([260, 300])
        root.addWidget(splitter, 1)

    # ---------------------------------------------------------------
    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and e.modifiers() & Qt.ControlModifier:
            self._on_analyze()
        else:
            super().keyPressEvent(e)

    def _append_example(self, text):
        cur = self.input.toPlainText().rstrip()
        self.input.setPlainText((cur + "\n" if cur else "") + text)

    def _lines(self):
        return [t.strip() for t in self.input.toPlainText().splitlines() if t.strip()][:500]

    def _on_analyze(self):
        lines = self._lines()
        if not lines:
            self.status.setText("Enter at least one headline.")
            return
        self.set_busy(True, f"Scoring {len(lines)} headline(s)…")
        self.analyze_requested.emit(lines)

    def set_busy(self, busy: bool, msg: str = ""):
        self.analyze_btn.setEnabled(not busy)
        self.status.setText(msg)

    def _load_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load headlines", "", "Text / CSV (*.txt *.csv)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                if path.lower().endswith(".csv"):
                    lines = [r[0] for r in csv.reader(f) if r and r[0].strip()]
                else:
                    lines = [ln.strip() for ln in f if ln.strip()]
        except OSError as exc:
            QMessageBox.warning(self, "Could not read file", str(exc))
            return
        self.input.setPlainText("\n".join(lines[:500]))
        self.status.setText(f"Loaded {min(len(lines), 500)} line(s)" + (" (capped at 500)" if len(lines) > 500 else ""))

    # ---------------------------------------------------------------
    def show_results(self, rows: list):
        self._rows = rows
        self._explanations = {}
        self.table.setRowCount(0)
        for r in rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            self.table.setItem(i, 0, QTableWidgetItem(r["text"]))
            for c, name in enumerate(("Naive Bayes", "BERT", "FinBERT"), start=1):
                self.table.setItem(i, c, self._pred_item(r["models"].get(name)))
            self.table.setItem(i, 4, self._pred_item(r["extras"].get("Ensemble")))
            self.table.setItem(i, 5, self._pred_item(r["extras"].get("VADER Baseline"), vader=True))
            ag = QTableWidgetItem(r["agreement"])
            ag.setTextAlignment(Qt.AlignCenter)
            ag.setForeground(self._qcolor("pos" if r["full"] else "warn"))
            self.table.setItem(i, 6, ag)
        self.export_btn.setEnabled(bool(rows))
        self.set_busy(False, f"{len(rows)} headline(s) analysed.")
        if rows:
            self.table.selectRow(0)

    def _qcolor(self, key):
        from PySide6.QtGui import QColor
        return QColor(theme.c(key))

    def _pred_item(self, pred, vader=False):
        if not pred:
            it = QTableWidgetItem("—")
            it.setTextAlignment(Qt.AlignCenter)
            return it
        conf = f" {pred['confidence']:.2f}" if not vader else ""
        it = QTableWidgetItem(f"{pred['label'].upper()}{conf}")
        it.setTextAlignment(Qt.AlignCenter)
        it.setForeground(self._qcolor({"positive": "pos", "negative": "neg"}.get(pred["label"], "text_muted")))
        return it

    def _on_select(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or not self._rows:
            return
        r = self._rows[rows[0].row()]
        self.detail_hint.hide()
        self.detail_grid_holder.show()
        for name in MODELS:
            pred = r["models"].get(name) or r["extras"].get(name)
            bar, lab = self.bars[name]
            if not pred:
                bar.set_values(0, 0, 0)
                lab.setText("")
                continue
            d = pred["distribution"]
            bar.set_values(d.get("positive", 0) * 100, d.get("neutral", 0) * 100, d.get("negative", 0) * 100)
            lab.setText(f"{pred['label'].upper()} {pred['confidence']:.0%}")
        self.attr_view.setHtml("<i>Computing word contributions…</i>")
        self.explain_requested.emit(r["text"])

    def show_explanations(self, text: str, explanations: dict):
        cur = self.table.selectionModel().selectedRows()
        if not cur or self._rows[cur[0].row()]["text"] != text:
            return  # user already moved on
        self._explanations = explanations
        self._render_attribution()

    def _render_attribution(self, *_):
        ex = self._explanations.get(self.model_combo.currentText())
        if not ex:
            return
        toks = ex["tokens"]
        scale = max((abs(d) for _, d in toks), default=0) or 1.0
        pos = tuple(int(theme.c("pos")[i:i + 2], 16) for i in (1, 3, 5))
        neg = tuple(int(theme.c("neg")[i:i + 2], 16) for i in (1, 3, 5))
        parts = []
        for w, d in toks:
            a = min(abs(d) / scale, 1.0) * 0.75
            rgb = pos if d >= 0 else neg
            parts.append(f'<span style="background-color: rgba({rgb[0]},{rgb[1]},{rgb[2]},{a:.2f});'
                         f' padding:2px 3px;" title="{d:+.3f}">{html.escape(w)}</span>')
        head = (f"<p style='margin:0 0 6px 0'><b>{ex['label'].upper()}</b> at {ex['confidence']:.0%} "
                f"— strongest words: ")
        top = sorted(toks, key=lambda t: -abs(t[1]))[:3]
        head += ", ".join(f"<b>{html.escape(w)}</b> ({d:+.2f})" for w, d in top if abs(d) > 0.005) or "none stand out"
        self.attr_view.setHtml(head + "</p><p style='line-height:170%; font-size:14px'>" + " ".join(parts) + "</p>")

    def _export(self):
        if not self._rows:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export analysis", "playground.csv", "CSV files (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                head = ["headline"]
                for m in MODELS:
                    head += [f"{m} label", f"{m} confidence", f"{m} P(neg)", f"{m} P(neu)", f"{m} P(pos)"]
                head += ["VADER label", "core agreement"]
                w.writerow(head)
                for r in self._rows:
                    row = [r["text"]]
                    for m in MODELS:
                        p = r["models"].get(m) or r["extras"].get(m)
                        if p:
                            d = p["distribution"]
                            row += [p["label"], f"{p['confidence']:.4f}", f"{d.get('negative', 0):.4f}",
                                    f"{d.get('neutral', 0):.4f}", f"{d.get('positive', 0):.4f}"]
                        else:
                            row += [""] * 5
                    v = r["extras"].get("VADER Baseline")
                    row += [v["label"] if v else "", r["agreement"]]
                    w.writerow(row)
        except OSError as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
