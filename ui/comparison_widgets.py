"""ui/comparison_widgets.py - painted charts and cards for Model Comparison.

QPainter rather than matplotlib: crisper text, theme-aware at paint time,
animated, and no canvas redraw cost. All data comes from EvaluationResult
objects (real measurements)."""

import math

import numpy as np
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import (
    QColor, QPainter, QPen, QFont, QLinearGradient, QRadialGradient, QPainterPath
)
from PySide6.QtWidgets import QWidget, QSizePolicy

from ui import theme
from ui.overview_widgets import _Animated, _a, _ease

ORDER = ("Naive Bayes", "BERT", "FinBERT", "Ensemble")


def mcol(name: str) -> QColor:
    return QColor(theme.MODEL_COLORS.get(name, "#4f8cff"))


def _font(w, size, bold=False, spacing=None):
    f = QFont(w.font())
    f.setPointSizeF(size)
    f.setBold(bold)
    if spacing:
        f.setLetterSpacing(QFont.AbsoluteSpacing, spacing)
    return f


def _heat(v: float, lo=0.5, hi=1.0) -> QColor:
    """red → amber → green."""
    t = max(0.0, min(1.0, (v - lo) / max(hi - lo, 1e-9)))
    return QColor.fromHsvF(0.36 * t, 0.62, 0.86)


class _Chart(_Animated):
    def __init__(self, min_h=260):
        super().__init__()
        self.setMinimumHeight(min_h)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.prog = 0.0
        self.valid = {}

    def set_data(self, valid: dict):
        self.valid = {n: valid[n] for n in ORDER if n in valid}
        self.prog = 0.0
        self.update()

    def advance(self):
        if self.prog < 1.0:
            self.prog = min(1.0, self.prog + 0.05)

    @property
    def e(self):
        return 1 - (1 - self.prog) ** 3

    def legend(self, p, x, y, names):
        p.setFont(_font(self, 8.5, True))
        for n in names:
            p.setPen(Qt.NoPen)
            p.setBrush(mcol(n))
            p.drawRoundedRect(QRectF(x, y + 3, 10, 10), 3, 3)
            p.setPen(QColor(theme.c("text_muted")))
            w = p.fontMetrics().horizontalAdvance(n)
            p.drawText(QRectF(x + 15, y, w + 4, 16), Qt.AlignVCenter | Qt.AlignLeft, n)
            x += w + 34
        return x


# ------------------------------------------------------------------
class MetricBars(_Chart):
    METRICS = (("Accuracy", "accuracy"), ("Precision", "precision_macro"),
               ("Recall", "recall_macro"), ("F1 (macro)", "f1_macro"))

    def __init__(self):
        super().__init__(300)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if not self.valid:
            p.end()
            return
        names = list(self.valid)
        vals = [getattr(self.valid[n], k) for n in names for _, k in self.METRICS]
        lo_v, hi_v = min(vals), max(vals)
        floor = max(0.0, math.floor((lo_v - 0.04) * 20) / 20)
        ceil = min(1.0, math.ceil((hi_v + 0.01) * 20) / 20)
        ceil = max(ceil, floor + 0.1)
        L, R, T, B = 44, 12, 38, 28
        plot = QRectF(L, T, w - L - R, h - T - B)
        self.legend(p, L, 4, names)

        def Y(v):
            return plot.bottom() - plot.height() * (v - floor) / (ceil - floor)
        p.setFont(_font(self, 8))
        for k in range(5):
            v = floor + (ceil - floor) * k / 4
            y = Y(v)
            p.setPen(QPen(QColor(theme.c("border")), 1, Qt.DotLine if k else Qt.SolidLine))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(QRectF(0, y - 8, L - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.2f}")
        gw = plot.width() / len(self.METRICS)
        n = len(names)
        bw = min(46.0, gw * 0.8 / n)
        for gi, (title, key) in enumerate(self.METRICS):
            gx = plot.left() + gi * gw
            total = n * bw + (n - 1) * 5
            x0 = gx + (gw - total) / 2
            for mi, name in enumerate(names):
                v = getattr(self.valid[name], key)
                e = max(0.0, min(1.0, self.e * 1.25 - mi * 0.08 - gi * 0.03))
                top = plot.bottom() - (plot.bottom() - Y(v)) * e
                x = x0 + mi * (bw + 5)
                col = mcol(name)
                g = QLinearGradient(0, top, 0, plot.bottom())
                g.setColorAt(0, col)
                g.setColorAt(1, _a(col, 110))
                p.setPen(Qt.NoPen)
                p.setBrush(g)
                p.drawRoundedRect(QRectF(x, top, bw, plot.bottom() - top + 4), 5, 5)
                if e > 0.85 and bw >= 24:
                    p.setFont(_font(self, 8, True))
                    p.setPen(QColor(theme.c("text")))
                    p.drawText(QRectF(x - 8, top - 17, bw + 16, 15), Qt.AlignCenter, f"{v:.3f}")
            p.setFont(_font(self, 9, True))
            p.setPen(QColor(theme.c("text_muted")))
            p.drawText(QRectF(gx, plot.bottom() + 6, gw, 18), Qt.AlignCenter, title)
        p.setFont(_font(self, 7.5))
        p.setPen(QColor(theme.c("text_faint")))
        p.drawText(QRectF(w - 220, 4, 214, 16), Qt.AlignRight | Qt.AlignVCenter, f"axis starts at {floor:.2f}")
        p.end()


class ClassHeat(_Chart):
    """models × classes heat-grid for precision / recall / F1."""
    METRICS = (("F1", "f1-score"), ("Precision", "precision"), ("Recall", "recall"))

    def __init__(self):
        super().__init__(230)
        self.metric_key = "f1-score"

    def set_metric(self, key):
        self.metric_key = key
        self.prog = 0.0

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if not self.valid:
            p.end()
            return
        names = list(self.valid)
        labels = list(next(iter(self.valid.values())).labels)
        cols = labels + ["macro avg"]
        lw = 120
        top = 30
        cw = (w - lw - 6) / len(cols)
        rh = min(54.0, (h - top - 6) / len(names))
        p.setFont(_font(self, 8.5, True, 1.0))
        p.setPen(QColor(theme.c("text_faint")))
        for j, c in enumerate(cols):
            p.drawText(QRectF(lw + j * cw, 4, cw, 22), Qt.AlignCenter, c.upper())
        allv = []
        for n in names:
            rep = self.valid[n].classification_report
            for c in cols:
                allv.append(rep.get(c, {}).get(self.metric_key, 0.0))
        lo = max(0.0, min(allv) - 0.08)
        for i, n in enumerate(names):
            y = top + i * rh
            p.setPen(Qt.NoPen)
            p.setBrush(mcol(n))
            p.drawRoundedRect(QRectF(0, y + 8, 4, rh - 16), 2, 2)
            p.setFont(_font(self, 10, True))
            p.setPen(QColor(theme.c("text")))
            p.drawText(QRectF(12, y, lw - 14, rh), Qt.AlignVCenter | Qt.AlignLeft, n)
            rep = self.valid[n].classification_report
            for j, c in enumerate(cols):
                v = rep.get(c, {}).get(self.metric_key, 0.0)
                rect = QRectF(lw + j * cw + 3, y + 3, cw - 6, rh - 6)
                col = _heat(v, lo, 1.0)
                a = 70 + 150 * min(1.0, self.e * 1.3)
                p.setPen(Qt.NoPen)
                p.setBrush(_a(col, a * 0.55))
                p.drawRoundedRect(rect, 9, 9)
                fill = QRectF(rect.left(), rect.bottom() - 4, rect.width() * min(1, max(0, v)) * self.e, 4)
                p.setBrush(_a(col, 230))
                p.drawRoundedRect(fill, 2, 2)
                p.setFont(_font(self, 11, c == "macro avg"))
                p.setPen(QColor(theme.c("text")))
                p.drawText(rect.adjusted(0, -2, 0, -2), Qt.AlignCenter, f"{v * self.e:.3f}")
        p.end()


class ConfusionGrid(_Chart):
    """Small multiples of row-normalised confusion matrices."""

    def __init__(self):
        super().__init__(300)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if not self.valid:
            p.end()
            return
        names = list(self.valid)
        k = len(names)
        gap = 14
        pw = (w - gap * (k - 1)) / k
        for i, n in enumerate(names):
            r = self.valid[n]
            cm = np.asarray(r.confusion, dtype=float)
            nc = cm.shape[0]
            x0 = i * (pw + gap)
            p.setPen(Qt.NoPen)
            p.setBrush(mcol(n))
            p.drawRoundedRect(QRectF(x0, 2, 4, 20), 2, 2)
            p.setFont(_font(self, 10.5, True))
            p.setPen(QColor(theme.c("text")))
            p.drawText(QRectF(x0 + 10, 0, pw - 10, 24), Qt.AlignVCenter | Qt.AlignLeft, n)
            p.setFont(_font(self, 8.5))
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(QRectF(x0, 0, pw, 24), Qt.AlignVCenter | Qt.AlignRight, f"acc {r.accuracy:.3f}")
            lab_w, top = 38, 52
            side = min(pw - lab_w - 4, h - top - 24)
            cs = side / nc
            ox = x0 + lab_w + max(0, (pw - lab_w - side) / 2)
            p.setFont(_font(self, 7.5, True))
            p.setPen(QColor(theme.c("text_faint")))
            for j in range(nc):
                p.drawText(QRectF(ox + j * cs, 30, cs, 16), Qt.AlignCenter, r.labels[j][:3].upper())
                p.drawText(QRectF(ox - lab_w, top + j * cs, lab_w - 4, cs), Qt.AlignRight | Qt.AlignVCenter,
                           r.labels[j][:3].upper())
            for a in range(nc):
                tot = max(cm[a].sum(), 1)
                for b in range(nc):
                    frac = cm[a, b] / tot
                    base = QColor(theme.c("pos")) if a == b else QColor(theme.c("neg"))
                    rect = QRectF(ox + b * cs + 2, top + a * cs + 2, cs - 4, cs - 4)
                    strength = frac * self.e if a == b else min(1.0, frac * 4) * self.e
                    p.setPen(Qt.NoPen)
                    p.setBrush(_a(base, 28 + 200 * strength))
                    p.drawRoundedRect(rect, 8, 8)
                    p.setPen(QColor("white") if strength > 0.55 else QColor(theme.c("text")))
                    p.setFont(_font(self, 11.5, True))
                    p.drawText(QRectF(rect.left(), rect.top() + rect.height() * 0.18, rect.width(), rect.height() * 0.4),
                               Qt.AlignCenter, f"{frac * 100:.0f}%")
                    p.setFont(_font(self, 7.5))
                    p.drawText(QRectF(rect.left(), rect.top() + rect.height() * 0.55, rect.width(), rect.height() * 0.3),
                               Qt.AlignCenter, f"{int(cm[a, b])}")
            p.setFont(_font(self, 7.5))
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(QRectF(ox - lab_w, top + side + 4, side + lab_w, 14), Qt.AlignCenter,
                       "rows = true class · columns = predicted")
        p.end()


class Reliability(_Chart):
    """Left: reliability diagram. Right: ECE raw vs calibrated."""

    def __init__(self):
        super().__init__(310)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if not self.valid:
            p.end()
            return
        names = list(self.valid)
        half = w * 0.52
        L, T, B = 46, 38, 34
        plot = QRectF(L, T, half - L - 12, h - T - B)
        self.legend(p, L, 4, names)

        def X(v):
            return plot.left() + plot.width() * (v - 0.3) / 0.7

        def Y(v):
            return plot.bottom() - plot.height() * v
        p.setFont(_font(self, 8))
        for k in range(6):
            v = k / 5
            y = Y(v)
            p.setPen(QPen(QColor(theme.c("border")), 1, Qt.DotLine))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(QRectF(0, y - 8, L - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.1f}")
        for v in (0.3, 0.5, 0.7, 0.9, 1.0):
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(QRectF(X(v) - 20, plot.bottom() + 4, 40, 14), Qt.AlignCenter, f"{v:.1f}")
        p.drawText(QRectF(plot.left(), plot.bottom() + 17, plot.width(), 14), Qt.AlignCenter, "stated confidence →")
        p.setPen(QPen(QColor(theme.c("text_faint")), 1.2, Qt.DashLine))
        p.drawLine(QPointF(X(0.3), Y(0.3)), QPointF(X(1.0), Y(1.0)))
        for n in names:
            col = mcol(n)
            for curve, dotted in ((self.valid[n].reliability_raw, True), (self.valid[n].reliability, False)):
                if dotted and n == "Ensemble":
                    continue
                pts = [QPointF(X(max(0.3, c[0])), Y(c[1])) for c in (curve or []) if c[0] >= 0.3]
                k = max(2, int(len(pts) * self.e))
                if len(pts) < 2:
                    continue
                path = QPainterPath(pts[0])
                for q in pts[1:k]:
                    path.lineTo(q)
                pen = QPen(_a(col, 110 if dotted else 255), 1.4 if dotted else 2.4, Qt.DotLine if dotted else Qt.SolidLine,
                           Qt.RoundCap, Qt.RoundJoin)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
                if not dotted:
                    p.setBrush(col)
                    p.setPen(Qt.NoPen)
                    for q in pts[:k]:
                        p.drawEllipse(q, 3, 3)
        p.setFont(_font(self, 8))
        p.setPen(QColor(theme.c("text_faint")))
        p.save()
        p.translate(12, plot.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-60, -8, 120, 16), Qt.AlignCenter, "actual accuracy")
        p.restore()
        # ---- ECE bars ----
        bx0 = half + 20
        bw_total = w - bx0 - 6
        p.setFont(_font(self, 9.5, True))
        p.setPen(QColor(theme.c("text")))
        p.drawText(QRectF(bx0, 2, bw_total, 18), Qt.AlignLeft | Qt.AlignVCenter, "Calibration error (lower is better)")
        raw = [self.valid[n].ece_raw if n != "Ensemble" else None for n in names]
        cal = [self.valid[n].ece for n in names]
        mx = max([v for v in raw + cal if v is not None] or [0.1]) * 1.15
        plotb = QRectF(bx0, 38, bw_total, h - 38 - B)
        gw = plotb.width() / len(names)
        for i, n in enumerate(names):
            gx = plotb.left() + i * gw
            bw = min(30.0, gw * 0.3)
            for j, (v, col, tag) in enumerate(((raw[i], QColor(theme.c("neu")), "raw"),
                                               (cal[i], mcol(n), "cal"))):
                if v is None:
                    continue
                hh = plotb.height() * (v / mx) * self.e
                x = gx + gw / 2 - bw - 2 + j * (bw + 4)
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawRoundedRect(QRectF(x, plotb.bottom() - hh, bw, hh + 3), 4, 4)
                if self.e > 0.9:
                    p.setFont(_font(self, 7.5, True))
                    p.setPen(QColor(theme.c("text")))
                    p.drawText(QRectF(x - 10, plotb.bottom() - hh - 15, bw + 20, 14), Qt.AlignCenter, f"{v:.3f}")
            p.setFont(_font(self, 8.5, True))
            p.setPen(QColor(theme.c("text_muted")))
            p.drawText(QRectF(gx, plotb.bottom() + 6, gw, 16), Qt.AlignCenter, n)
        p.setFont(_font(self, 7.5))
        p.setPen(QColor(theme.c("text_faint")))
        p.drawText(QRectF(bx0, h - 14, bw_total, 14), Qt.AlignRight, "grey = raw softmax · colour = after temperature scaling")
        p.end()


class SigMatrix(_Chart):
    """Who beats whom? One cell per model pair (exact McNemar test)."""

    def __init__(self):
        super().__init__(260)
        self.pairwise = {}

    def set_pairs(self, pairwise: dict):
        self.pairwise = pairwise or {}
        self.prog = 0.0

    def _stat(self, a, b):
        if (a, b) in self.pairwise:
            d = self.pairwise[(a, b)]
            return d["a_only"], d["b_only"], d["p"]
        if (b, a) in self.pairwise:
            d = self.pairwise[(b, a)]
            return d["b_only"], d["a_only"], d["p"]
        return None

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        names = list(self.valid)
        if not names or not self.pairwise:
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(self.rect(), Qt.AlignCenter, "Run the evaluation to see significance tests")
            p.end()
            return
        n = len(names)
        hdr = 34
        lw = 110
        cw = (w - lw) / n
        rh = (h - hdr) / n
        for j, name in enumerate(names):
            p.setFont(_font(self, 9, True))
            p.setPen(mcol(name))
            p.drawText(QRectF(lw + j * cw, 4, cw, hdr - 8), Qt.AlignCenter, name)
        for i, a in enumerate(names):
            y = hdr + i * rh
            p.setFont(_font(self, 9.5, True))
            p.setPen(mcol(a))
            p.drawText(QRectF(0, y, lw - 8, rh), Qt.AlignRight | Qt.AlignVCenter, a)
            for j, b in enumerate(names):
                rect = QRectF(lw + j * cw + 3, y + 3, cw - 6, rh - 6)
                if i == j:
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(theme.c("surface_alt")))
                    p.drawRoundedRect(rect, 10, 10)
                    continue
                st = self._stat(a, b)
                if st is None:
                    continue
                a_only, b_only, pv = st      # a_only: a right & b wrong
                diff = a_only - b_only
                sig = pv < 0.05
                if not sig:
                    col, txt, sub = QColor(theme.c("warn")), "≈ tie", f"p = {pv:.2f}"
                elif diff > 0:
                    col, txt, sub = QColor(theme.c("pos")), f"{a} wins", ("p < 0.001" if pv < 0.001 else f"p = {pv:.3f}")
                else:
                    col, txt, sub = QColor(theme.c("neg")), f"{b} wins", ("p < 0.001" if pv < 0.001 else f"p = {pv:.3f}")
                p.setPen(Qt.NoPen)
                p.setBrush(_a(col, 38 * self.e + 8))
                p.drawRoundedRect(rect, 10, 10)
                p.setPen(QPen(_a(col, 150 * self.e), 1.2))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(rect, 10, 10)
                p.setFont(_font(self, 9.5, True))
                p.setPen(col)
                p.drawText(QRectF(rect.left(), rect.top() + 4, rect.width(), rect.height() * 0.5),
                           Qt.AlignHCenter | Qt.AlignVCenter, txt)
                p.setFont(_font(self, 7.5))
                p.setPen(QColor(theme.c("text_muted")))
                p.drawText(QRectF(rect.left(), rect.top() + rect.height() * 0.5, rect.width(), rect.height() * 0.45),
                           Qt.AlignHCenter | Qt.AlignVCenter, f"{sub}  ·  {a_only} vs {b_only} unique wins")
        p.end()


# ------------------------------------------------------------------
class ScoreCard(_Animated):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(168)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.name, self.r, self.best, self.rank = "", None, False, 0
        self._v = 0.0

    def set_data(self, name, r, best, rank):
        self.name, self.r, self.best, self.rank = name, r, best, rank
        self._v = 0.0

    def advance(self):
        if self.r is not None:
            self._v = _ease(self._v, self.r.f1_macro, 0.1)

    def paintEvent(self, _):
        if self.r is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        col = mcol(self.name)
        rect = QRectF(0.5, 0.5, w - 1, h - 1)
        p.setPen(QPen(_a(col, 190) if self.best else QColor(theme.c("border")), 1.6 if self.best else 1))
        p.setBrush(QColor(theme.c("surface")))
        p.drawRoundedRect(rect, 14, 14)
        if self.best:
            rg = QRadialGradient(QPointF(w - 20, 10), w * 0.8)
            rg.setColorAt(0, _a(col, 55))
            rg.setColorAt(1, _a(col, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(rg)
            p.drawRoundedRect(rect, 14, 14)
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawRoundedRect(QRectF(16, 16, 5, 22), 2.5, 2.5)
        p.setFont(_font(self, 11.5, True))
        p.setPen(QColor(theme.c("text")))
        p.drawText(QRectF(28, 12, w - 150, 30), Qt.AlignVCenter | Qt.AlignLeft, self.name)
        p.setFont(_font(self, 9, True))
        p.setPen(QColor("#f5a524") if self.best else QColor(theme.c("text_faint")))
        p.drawText(QRectF(w - 130, 12, 116, 30), Qt.AlignVCenter | Qt.AlignRight,
                   "★ BEST SINGLE" if self.best else f"#{self.rank}")
        p.setFont(_font(self, 28, True))
        p.setPen(col if self.best else QColor(theme.c("text")))
        p.drawText(QRectF(16, 40, w - 32, 46), Qt.AlignVCenter | Qt.AlignLeft, f"{self._v:.3f}")
        p.setFont(_font(self, 7.5, True, 1.2))
        p.setPen(QColor(theme.c("text_faint")))
        p.drawText(QRectF(18, 84, w - 32, 14), Qt.AlignLeft, "MACRO-F1")
        rows = [("Accuracy", self.r.accuracy, f"{self.r.accuracy:.3f}", False)]
        if self.r.roc_auc is not None:
            rows.append(("ROC-AUC", self.r.roc_auc, f"{self.r.roc_auc:.3f}", False))
        if self.r.ece is not None:
            rows.append(("Calib. error", min(1.0, self.r.ece * 5), f"{self.r.ece:.3f}", True))
        y = 106
        for t, frac, txt, inverse in rows:
            p.setFont(_font(self, 8))
            p.setPen(QColor(theme.c("text_muted")))
            p.drawText(QRectF(18, y, 70, 14), Qt.AlignVCenter | Qt.AlignLeft, t)
            track = QRectF(90, y + 4, w - 90 - 62, 6)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.c("surface_alt")))
            p.drawRoundedRect(track, 3, 3)
            good = (1 - frac) if inverse else frac
            p.setBrush(_a(_heat(good, 0.3, 1.0), 230))
            p.drawRoundedRect(QRectF(track.left(), track.top(), track.width() * frac, 6), 3, 3)
            p.setFont(_font(self, 8, True))
            p.setPen(QColor(theme.c("text")))
            p.drawText(QRectF(w - 58, y, 44, 14), Qt.AlignVCenter | Qt.AlignRight, txt)
            y += 19
        p.end()


class VerdictBanner(_Animated):
    """Dark hero for the page: winner, key numbers, one-sentence verdict."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(190)
        self.name, self.badge, self.sentence = "—", "NO RESULTS", "Evaluate the models to see a verdict."
        self.stats = []   # [(caption, value_text)]
        self.sub = ""
        self._f1 = 0.0
        self._target = None

    def set_data(self, name, badge, sentence, f1, stats, sub=""):
        self.name, self.badge, self.sentence, self.stats, self.sub = name, badge, sentence, stats, sub
        self._target = f1
        self._f1 = 0.0

    def advance(self):
        if self._target is not None:
            self._f1 = _ease(self._f1, self._target, 0.08)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h), 18, 18)
        p.setClipPath(clip)
        g = QLinearGradient(0, 0, w, h)
        g.setColorAt(0, QColor("#0a1026"))
        g.setColorAt(1, QColor("#1b2563"))
        p.fillRect(self.rect(), g)
        col = mcol(self.name) if self.name in ORDER else QColor("#5b8cff")
        t = self._t
        for i in range(3):
            cx = w * (0.25 + 0.5 * (0.5 + 0.5 * math.sin(t * 0.4 + i * 2.2)))
            cy = h * (0.5 + 0.35 * math.cos(t * 0.3 + i * 1.9))
            rg = QRadialGradient(QPointF(cx, cy), w * 0.3)
            rg.setColorAt(0, _a(col if i == 0 else "#6d5bff", 80))
            rg.setColorAt(1, _a(col, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(rg)
            p.drawEllipse(QPointF(cx, cy), w * 0.3, w * 0.3)
        # badge
        p.setFont(_font(self, 8.5, True, 2.0))
        bw = p.fontMetrics().horizontalAdvance(self.badge) + 26
        pill = QRectF(30, 24, bw, 24)
        p.setPen(QPen(_a(col, 200), 1.2))
        p.setBrush(_a(col, 50))
        p.drawRoundedRect(pill, 12, 12)
        p.setPen(QColor("white"))
        p.drawText(pill, Qt.AlignCenter, self.badge)
        p.setFont(_font(self, 30, True))
        p.setPen(QColor("white"))
        p.drawText(QRectF(28, 54, w * 0.5, 50), Qt.AlignVCenter | Qt.AlignLeft, self.name)
        p.setFont(_font(self, 11))
        p.setPen(_a("#dbe5ff", 230))
        p.drawText(QRectF(30, 108, w * 0.52, 44), Qt.AlignTop | Qt.AlignLeft | Qt.TextWordWrap, self.sentence)
        if self.sub:
            p.setFont(_font(self, 8.5))
            p.setPen(_a("#9db8ff", 220))
            p.drawText(QRectF(30, h - 34, w * 0.55, 18), Qt.AlignVCenter | Qt.AlignLeft, self.sub)
        # right: big F1 + stats
        x = w - 30
        p.setFont(_font(self, 44, True))
        p.setPen(col.lighter(125))
        p.drawText(QRectF(w * 0.55, 20, x - w * 0.55, 66), Qt.AlignVCenter | Qt.AlignRight, f"{self._f1:.3f}")
        p.setFont(_font(self, 8, True, 1.6))
        p.setPen(_a("#9db8ff", 235))
        p.drawText(QRectF(w * 0.55, 84, x - w * 0.55, 16), Qt.AlignRight, "MACRO-F1  ·  HELD-OUT TEST SET")
        n = max(len(self.stats), 1)
        sw = min(112.0, (x - w * 0.5) / n)
        for i, (cap, val) in enumerate(reversed(self.stats)):
            sx = x - (i + 1) * sw
            p.setPen(QPen(_a("#9db8ff", 55), 1))
            p.drawLine(QPointF(sx, 118), QPointF(sx, 160))
            p.setFont(_font(self, 15, True))
            p.setPen(QColor("white"))
            p.drawText(QRectF(sx + 10, 114, sw - 10, 26), Qt.AlignVCenter | Qt.AlignLeft, val)
            p.setFont(_font(self, 7, True, 1.2))
            p.setPen(_a("#9db8ff", 235))
            p.drawText(QRectF(sx + 10, 140, sw - 10, 14), Qt.AlignLeft, cap.upper())
        p.end()
