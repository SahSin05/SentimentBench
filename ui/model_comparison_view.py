"""ui/model_comparison_view.py - PRIMARY RESEARCH TAB (v3 redesign).

A findings-first report: verdict banner, plain-English key findings, one
scorecard per model, then the evidence (metric bars, per-class heat-grid,
confusion matrices, calibration, significance matrix, error analysis) and
finally the full numeric tables, collapsed. Everything shown comes from
measured EvaluationResult objects; the sentences come from core.findings
and only restate those numbers.
"""

import csv

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QMessageBox, QPushButton, QScrollArea, QSizePolicy, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget
)

from core.findings import build_findings, headline_sentence
from ui import theme
from ui.comparison_widgets import (
    ClassHeat, ConfusionGrid, MetricBars, Reliability, ScoreCard, SigMatrix, VerdictBanner
)
from ui.widgets import Card, button, chip, label, tone

MODEL_ORDER = ["Naive Bayes", "BERT", "FinBERT", "Ensemble"]


def _fmt(v, d=3):
    return "—" if v is None else f"{v:.{d}f}"


class Section(QWidget):
    """Title + one-line explanation + a card holding the content."""

    def __init__(self, title: str, subtitle: str = "", right: QWidget = None):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(1)
        col.addWidget(label(title, "h2"))
        if subtitle:
            col.addWidget(label(subtitle, "faint", wrap=True))
        head.addLayout(col, 1)
        if right is not None:
            head.addWidget(right, 0, Qt.AlignBottom)
        lay.addLayout(head)
        self.card = Card()
        self.body = QVBoxLayout(self.card)
        self.body.setContentsMargins(18, 14, 18, 14)
        self.body.setSpacing(8)
        lay.addWidget(self.card)

    def add(self, w):
        self.body.addWidget(w)
        return w


class FindingCard(QFrame):
    TONES = {"pos": "pos", "warn": "warn", "neg": "neg", "info": "accent"}

    def __init__(self, tone_name: str, title: str, text: str):
        super().__init__()
        col = theme.c(self.TONES.get(tone_name, "accent"))
        self.setObjectName("finding")
        self.setStyleSheet(
            f"QFrame#finding {{ background: {theme.c('surface')}; border: 1px solid {theme.c('border')};"
            f" border-left: 5px solid {col}; border-radius: 10px; }}"
            f"QFrame#finding QLabel {{ background: transparent; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(4)
        t = label(title)
        t.setStyleSheet(f"font-size: 13.5px; font-weight: 800; color: {theme.c('text')}; background: transparent;")
        t.setWordWrap(True)
        b = label(text, None, None, True)
        b.setStyleSheet(f"font-size: 12px; color: {theme.c('text_muted')}; background: transparent;")
        lay.addWidget(t)
        lay.addWidget(b)
        lay.addStretch()


class Collapsible(QWidget):
    def __init__(self, title: str):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.btn = QPushButton(f"▸  {title}")
        self.btn.setCheckable(True)
        self.btn.setProperty("variant", "secondary")
        self.btn.setCursor(Qt.PointingHandCursor)
        self.btn.setStyleSheet("text-align: left; padding: 10px 16px; font-weight: 700;")
        self.title = title
        self.btn.toggled.connect(self._toggle)
        lay.addWidget(self.btn)
        self.content = QWidget()
        self.content_lay = QVBoxLayout(self.content)
        self.content_lay.setContentsMargins(0, 8, 0, 0)
        self.content_lay.setSpacing(14)
        self.content.hide()
        lay.addWidget(self.content)

    def _toggle(self, on):
        self.btn.setText(f"{'▾' if on else '▸'}  {self.title}")
        self.content.setVisible(on)


class ModelComparisonView(QWidget):
    def __init__(self):
        super().__init__()
        self._valid = None
        self._best = None
        self._extras = {}
        self._errors = {}
        self._registry = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        inner = QWidget()
        root = QVBoxLayout(inner)
        root.setSpacing(20)
        scroll.setWidget(inner)
        outer.addWidget(scroll)

        # ---------------- header ----------------
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(1)
        col.addWidget(label("Model comparison", "h1"))
        self.status_label = label("Use the Dataset & Training tab to train and evaluate models.", "muted")
        col.addWidget(self.status_label)
        head.addLayout(col, 1)
        self.export_btn = button("Export CSV", "secondary", "Save the metric and per-class tables")
        self.export_btn.clicked.connect(self._export_csv)
        self.export_btn.setEnabled(False)
        head.addWidget(self.export_btn, 0, Qt.AlignTop)
        root.addLayout(head)

        self.error_banner = label("", "banner", wrap=True)
        self.error_banner.hide()
        root.addWidget(self.error_banner)

        # ---------------- verdict + findings ----------------
        self.banner = VerdictBanner()
        root.addWidget(self.banner)

        self.findings_section = Section(
            "Key findings", "Written from the measured numbers below — each sentence restates something you can verify.")
        self.findings_grid = QGridLayout()
        self.findings_grid.setSpacing(12)
        self.findings_section.body.addLayout(self.findings_grid)
        self.findings_section.card.setStyleSheet("QFrame#card { background: transparent; border: none; }")
        self.findings_section.body.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.findings_section)

        # ---------------- scorecards ----------------
        sc = Section("The contenders", "One card per model, ranked by macro-F1 (the fair headline number when "
                                       "classes are unequal).")
        sc.card.setStyleSheet("QFrame#card { background: transparent; border: none; }")
        sc.body.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.cards = []
        for _ in MODEL_ORDER:
            c = ScoreCard()
            c.hide()
            self.cards.append(c)
            row.addWidget(c, 1)
        sc.body.addLayout(row)
        root.addWidget(sc)

        # ---------------- evidence ----------------
        s = Section("How they compare", "Four headline metrics side by side. The y-axis starts above zero so "
                                        "small gaps are visible — the starting value is printed on the chart.")
        self.metric_bars = s.add(MetricBars())
        root.addWidget(s)

        seg = QHBoxLayout()
        seg.setSpacing(6)
        self.seg_btns = []
        for text, key in ClassHeat.METRICS:
            b = button(text, "secondary")
            b.setCheckable(True)
            b.setChecked(key == "f1-score")
            b.clicked.connect(lambda _=False, k=key: self._set_class_metric(k))
            seg.addWidget(b)
            self.seg_btns.append((key, b))
        seg_w = QWidget()
        seg_w.setLayout(seg)
        s = Section("Per-class performance", "Which sentiment is each model best and worst at? Greener is better.", seg_w)
        self.class_heat = s.add(ClassHeat())
        root.addWidget(s)

        s = Section("Where each model goes wrong", "Confusion matrices, normalised by true class: the % in each row "
                                                   "shows where that class's headlines ended up.")
        self.conf_grid = s.add(ConfusionGrid())
        root.addWidget(s)

        s = Section("Can you trust the confidence?", "A well-calibrated model that says “90%” is right about 90% of "
                                                     "the time. Lines closer to the dashed diagonal are more honest.")
        self.reliability = s.add(Reliability())
        root.addWidget(s)

        s = Section("Are the differences real?", "Exact McNemar test on the same test headlines. Green/red = a "
                                                 "significant winner (p < 0.05); amber = the gap could be chance.")
        self.sig = s.add(SigMatrix())
        self.audit_lbl = label("", "muted", wrap=True)
        s.add(self.audit_lbl)
        root.addWidget(s)

        self.err_combo = QComboBox()
        self.err_combo.currentTextChanged.connect(self._fill_errors)
        s = Section("Most confident mistakes", "Where each model was most sure and still wrong — usually ambiguous "
                                               "or mislabelled examples.", self.err_combo)
        self.err_table = self._table(["Headline", "True", "Predicted", "Confidence"], 330, 420)
        self.err_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3):
            self.err_table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.err_table.setWordWrap(True)
        s.add(self.err_table)
        root.addWidget(s)

        # ---------------- full tables ----------------
        self.details = Collapsible("Full numeric tables and training details")
        self.table = self._table(["Model", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)",
                                  "F1 (weighted)", "Precision (weighted)", "Recall (weighted)"], 168, 176)
        self.quality_table = self._table(["Model", "ROC-AUC", "Log-loss", "Brier", "ECE raw", "ECE calibrated",
                                          "MCC", "Cohen κ", "F1 clean subset", "Temperature T"], 168, 176)
        self.class_table = self._table(["Model", "Class", "Precision", "Recall", "F1"], 392, 400)
        self.training_info_layout = QVBoxLayout()
        for title, w in (("Performance", self.table), ("Probability quality", self.quality_table),
                         ("Per-class", self.class_table)):
            self.details.content_lay.addWidget(label(title, "h2"))
            self.details.content_lay.addWidget(w)
        self.details.content_lay.addWidget(label("Training details", "h2"))
        self.details.content_lay.addLayout(self.training_info_layout)
        root.addWidget(self.details)
        root.addStretch()

    # ---------------------------------------------------------------
    def _table(self, headers, min_h, max_h):
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.verticalHeader().setVisible(False)
        t.setAlternatingRowColors(True)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.NoSelection)
        t.setMinimumHeight(min_h)
        t.setMaximumHeight(max_h)
        t.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        return t

    def _set_class_metric(self, key):
        for k, b in self.seg_btns:
            b.setChecked(k == key)
        self.class_heat.set_metric(key)

    # ---------------------------------------------------------------
    def display_results(self, results: dict, best_model_info: dict, registry=None, errors: dict = None,
                        extras: dict = None):
        self._extras = extras or {}
        self._errors = errors or {}
        if self._errors:
            lines = "\n".join(f"• {name}: {msg}" for name, msg in self._errors.items())
            self.error_banner.setText(
                f"⚠ {len(self._errors)} model(s) failed to evaluate and are excluded below "
                f"(they did NOT lose, they crashed - see log for full traceback):\n{lines}")
            self.error_banner.show()
        else:
            self.error_banner.hide()

        valid = {k: v for k, v in results.items() if v is not None}
        if not valid:
            self.status_label.setText("Evaluation failed for all models. Check logs.")
            return
        valid = {n: valid[n] for n in MODEL_ORDER if n in valid}
        self._valid, self._best, self._registry = valid, best_model_info, registry
        self.export_btn.setEnabled(True)
        n_test = next(iter(valid.values())).n_test_samples
        self.status_label.setText(
            f"{len(valid)} models evaluated on the same {n_test:,} held-out test headlines.")

        self._fill_banner(valid)
        self._fill_findings(valid)
        self._fill_cards(valid)
        self.metric_bars.set_data(valid)
        self.class_heat.set_data(valid)
        self.conf_grid.set_data(valid)
        self.reliability.set_data(valid)
        self.sig.set_data(valid)
        self.sig.set_pairs(self._extras.get("pairwise"))
        self._fill_audit()
        self._fill_error_models()
        self._fill_metric_table(valid)
        self._fill_quality(valid)
        self._fill_class_table(valid)
        if registry is not None:
            self._fill_training_info(registry)

    # ---------------------------------------------------------------
    def _winner(self, valid):
        if self._best and self._best.get("best") in valid:
            return self._best["best"]
        singles = [n for n in valid if n != "Ensemble"] or list(valid)
        return max(singles, key=lambda n: valid[n].f1_macro)

    def _fill_banner(self, valid):
        win = self._winner(valid)
        r = valid[win]
        badge, sentence = headline_sentence(valid, self._extras)
        stats = [("Accuracy", f"{r.accuracy:.3f}")]
        if r.roc_auc is not None:
            stats.append(("ROC-AUC", f"{r.roc_auc:.3f}"))
        if r.mcc is not None:
            stats.append(("MCC", f"{r.mcc:.3f}"))
        self.banner.set_data(win, badge, sentence, r.f1_macro, stats,
                             f"best single model  ·  {r.n_test_samples:,} test headlines")

    def _fill_findings(self, valid):
        while self.findings_grid.count():
            w = self.findings_grid.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        for i, f in enumerate(build_findings(valid, self._extras)[:8]):
            self.findings_grid.addWidget(FindingCard(f["tone"], f["title"], f["text"]), i // 2, i % 2)
        self.findings_grid.setColumnStretch(0, 1)
        self.findings_grid.setColumnStretch(1, 1)

    def _fill_cards(self, valid):
        ranked = sorted(valid, key=lambda n: -valid[n].f1_macro)
        win = self._winner(valid)
        for c in self.cards:
            c.hide()
        for card, name in zip(self.cards, [n for n in MODEL_ORDER if n in valid]):
            card.set_data(name, valid[name], name == win, ranked.index(name) + 1)
            card.show()

    def _fill_audit(self):
        au = self._extras.get("audit")
        txt = ""
        if au:
            txt = (f"Leakage audit: {au['near_duplicates']} of {au['n_test']} test headlines ({au['pct']:.1f}%) "
                   f"have a near-duplicate (TF-IDF cosine ≥ {au['threshold']}) in the training split; the "
                   "“F1 clean subset” column in the detailed tables scores the rest.")
        cal = self._extras.get("calibration")
        if cal:
            parts = [f"{n}: T={v['temperature']:.2f}" for n, v in cal.items() if not v.get("skipped")]
            if parts:
                txt += "  Calibrated just now — " + ", ".join(parts) + "."
        self.audit_lbl.setText(txt)
        self.audit_lbl.setVisible(bool(txt))

    # ---------------------------------------------------------------
    def _item(self, text, bold=False, center=True, color=None):
        it = QTableWidgetItem(text)
        it.setTextAlignment(Qt.AlignCenter if center else (Qt.AlignLeft | Qt.AlignVCenter))
        if bold:
            f = QFont(it.font())
            f.setBold(True)
            it.setFont(f)
        if color:
            it.setForeground(QColor(color))
        return it

    def _fill_metric_table(self, valid):
        self.table.setRowCount(0)
        cols = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted",
                "precision_weighted", "recall_weighted")
        best = {c: max(getattr(r, c) for r in valid.values()) for c in cols}
        for name, r in valid.items():
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, self._item(name, True, False, theme.MODEL_COLORS.get(name)))
            for j, c in enumerate(cols, start=1):
                v = getattr(r, c)
                is_best = abs(v - best[c]) < 1e-12
                self.table.setItem(row, j, self._item(f"{v:.4f}", is_best, True, theme.c("pos") if is_best else None))

    def _fill_quality(self, valid):
        self.quality_table.setRowCount(0)
        for name, r in valid.items():
            row = self.quality_table.rowCount()
            self.quality_table.insertRow(row)
            vals = [name, _fmt(r.roc_auc, 4), _fmt(r.log_loss, 4), _fmt(r.brier, 4),
                    _fmt(r.ece_raw if name != "Ensemble" else None, 4), _fmt(r.ece, 4), _fmt(r.mcc, 4),
                    _fmt(r.kappa, 4), _fmt(r.f1_macro_clean, 4), _fmt(r.temperature, 2)]
            for j, t in enumerate(vals):
                self.quality_table.setItem(row, j, self._item(t, j == 0, j > 0, theme.MODEL_COLORS.get(name) if j == 0 else None))

    def _fill_class_table(self, valid):
        self.class_table.setRowCount(0)
        for name, r in valid.items():
            for cls in r.labels:
                rep = r.classification_report.get(cls, {})
                row = self.class_table.rowCount()
                self.class_table.insertRow(row)
                vals = [name, cls, f"{rep.get('precision', 0):.4f}", f"{rep.get('recall', 0):.4f}",
                        f"{rep.get('f1-score', 0):.4f}"]
                for j, t in enumerate(vals):
                    color = theme.MODEL_COLORS.get(name) if j == 0 else (theme.sentiment_color(cls) if j == 1 else None)
                    self.class_table.setItem(row, j, self._item(t, j <= 1, j > 1, color))

    def _fill_training_info(self, registry):
        while self.training_info_layout.count():
            w = self.training_info_layout.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        for model, obj in (("Naive Bayes", registry.naive_bayes), ("BERT", registry.bert), ("FinBERT", registry.finbert)):
            meta = obj.metadata or {}
            fine = meta.get("fine_tuned", False)
            row = QHBoxLayout()
            nl = label(model)
            nl.setStyleSheet(f"font-weight: 700; border-left: 4px solid {theme.MODEL_COLORS.get(model, '#888')}; padding-left: 8px;")
            nl.setFixedWidth(120)
            row.addWidget(nl)
            row.addWidget(chip("Fine-tuned" if fine else "Pretrained (not fine-tuned)", "pos" if fine else "warn"))
            bits = [f"device: {meta.get('device', 'N/A')}", str(meta.get("training_timestamp") or meta.get("loaded_timestamp", "N/A"))]
            if meta.get("best_epoch"):
                bits.append(f"best epoch {meta['best_epoch']}/{meta.get('epochs_run', meta.get('epochs', '?'))}")
            if meta.get("val_macro_f1") is not None:
                bits.append(f"val F1 {float(meta['val_macro_f1']):.3f}")
            if meta.get("ngram_range"):
                bits.append(f"n-grams {tuple(meta['ngram_range'])}, α={meta.get('alpha')}")
            if meta.get("mixed_precision"):
                bits.append("fp16")
            if meta.get("temperature") not in (None, 1.0):
                bits.append(f"T={float(meta['temperature']):.2f}")
            row.addWidget(label("  ·  ".join(bits), "faint"))
            row.addStretch()
            holder = QWidget()
            holder.setLayout(row)
            self.training_info_layout.addWidget(holder)

    # ---------------------------------------------------------------
    def _fill_error_models(self):
        errs = self._extras.get("top_errors") or {}
        cur = self.err_combo.currentText()
        self.err_combo.blockSignals(True)
        self.err_combo.clear()
        self.err_combo.addItems([n for n in MODEL_ORDER if n in errs])
        if cur in errs:
            self.err_combo.setCurrentText(cur)
        elif self._valid:
            win = self._winner(self._valid)
            if win in errs:
                self.err_combo.setCurrentText(win)
        self.err_combo.blockSignals(False)
        self._fill_errors(self.err_combo.currentText())

    def _fill_errors(self, name: str):
        rows = (self._extras.get("top_errors") or {}).get(name, [])
        self.err_table.setRowCount(0)
        for e in rows:
            r = self.err_table.rowCount()
            self.err_table.insertRow(r)
            self.err_table.setItem(r, 0, self._item(e["text"], False, False))
            self.err_table.setItem(r, 1, self._item(e["true"].upper(), True, True, theme.sentiment_color(e["true"])))
            self.err_table.setItem(r, 2, self._item(e["pred"].upper(), True, True, theme.sentiment_color(e["pred"])))
            self.err_table.setItem(r, 3, self._item(f"{e['confidence']:.0%}", True, True))
        self.err_table.resizeRowsToContents()

    # ---------------------------------------------------------------
    def apply_theme(self):
        """Painted charts read the theme at paint time; rebuild the styled finding cards."""
        if self._valid:
            self._fill_findings(self._valid)
            self._fill_metric_table(self._valid)
            self._fill_quality(self._valid)
            self._fill_class_table(self._valid)
            self._fill_errors(self.err_combo.currentText())
        for w in (self.banner, self.metric_bars, self.class_heat, self.conf_grid, self.reliability, self.sig):
            w.update()
        for c in self.cards:
            c.update()

    def _export_csv(self):
        if not self._valid:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export evaluation", "model_comparison.csv", "CSV files (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["model", "accuracy", "precision_macro", "recall_macro", "f1_macro",
                            "f1_weighted", "precision_weighted", "recall_weighted", "roc_auc", "ece", "n_test_samples"])
                for name, r in self._valid.items():
                    w.writerow([name] + [f"{v:.6f}" for v in (
                        r.accuracy, r.precision_macro, r.recall_macro, r.f1_macro,
                        r.f1_weighted, r.precision_weighted, r.recall_weighted)] +
                        [("" if r.roc_auc is None else f"{r.roc_auc:.6f}"),
                         ("" if r.ece is None else f"{r.ece:.6f}"), r.n_test_samples])
                w.writerow([])
                w.writerow(["model", "class", "precision", "recall", "f1"])
                for name, r in self._valid.items():
                    for cls in r.labels:
                        rep_ = r.classification_report.get(cls, {})
                        w.writerow([name, cls, f"{rep_.get('precision', 0):.6f}",
                                    f"{rep_.get('recall', 0):.6f}", f"{rep_.get('f1-score', 0):.6f}"])
        except OSError as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
