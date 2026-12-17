"""ui/overview_widgets.py - animated building blocks for the Overview tab.

All painting is QPainter; colours that belong to the app theme are read at
paint time so a light/dark switch only needs a repaint. Animation timers
only run while the widget is visible.
"""

import math
import random

from PySide6.QtCore import Qt, QTimer, QPointF, QRectF, Signal
from PySide6.QtGui import (
    QColor, QPainter, QPen, QBrush, QFont, QLinearGradient, QPainterPath, QRadialGradient
)
from PySide6.QtWidgets import QWidget, QSizePolicy, QFrame

import config
from ui import theme


def _a(c, alpha):
    d = QColor(c)
    d.setAlpha(max(0, min(255, int(alpha))))
    return d


def _ease(cur, target, k=0.12):
    return cur + (target - cur) * k


class _Animated(QWidget):
    """Base: a 30 fps timer that only runs while visible."""

    def __init__(self, fps=30):
        super().__init__()
        self._t = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(int(1000 / fps))
        self._timer.timeout.connect(self._step)

    def _step(self):
        self._t += 0.033
        self.advance()
        self.update()

    def advance(self):
        pass

    def showEvent(self, e):
        super().showEvent(e)
        self._timer.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self._timer.stop()


def fmt_count(v: float, kind: str) -> str:
    if kind == "int":
        return f"{int(round(v)):,}"
    if kind == "f3":
        return f"{v:.3f}"
    if kind == "pct":
        return f"{v:.0f}%"
    return str(v)


# ------------------------------------------------------------------
class HeroBanner(_Animated):
    """Drifting aurora + interactive constellation + count-up headline stats."""
    search_hint_clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setFixedHeight(230)
        self.setMouseTracking(True)
        self._mouse = None
        rnd = random.Random(11)
        self.pts = [[rnd.random(), rnd.random(), rnd.uniform(-1, 1) * 0.0006, rnd.uniform(-1, 1) * 0.0006,
                     rnd.uniform(1.2, 2.6)] for _ in range(70)]
        # stats: key -> [target, current, kind, caption]
        self.stats = {
            "rows": [None, 0.0, "int", "TRAINING HEADLINES"],
            "models": [4, 0.0, "int", "MODELS COMPARED"],
            "f1": [None, 0.0, "f3", "BEST MACRO-F1"],
        }
        self.device = ""

    def set_stats(self, rows=None, f1=None, models=4, device=""):
        self.stats["rows"][0] = rows
        self.stats["f1"][0] = f1
        self.stats["models"][0] = models
        self.device = device

    def advance(self):
        for p in self.pts:
            p[0] += p[2]
            p[1] += p[3]
            if p[0] < -0.05 or p[0] > 1.05:
                p[2] *= -1
            if p[1] < -0.05 or p[1] > 1.05:
                p[3] *= -1
        for s in self.stats.values():
            if s[0] is not None:
                s[1] = _ease(s[1], s[0], 0.06)

    def mouseMoveEvent(self, e):
        self._mouse = e.position()

    def leaveEvent(self, e):
        self._mouse = None

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h), 18, 18)
        p.setClipPath(clip)
        t = self._t
        g = QLinearGradient(0, 0, w, h)
        g.setColorAt(0, QColor("#0a1026"))
        g.setColorAt(0.55, QColor("#16225a"))
        g.setColorAt(1, QColor("#2a1a63"))
        p.fillRect(self.rect(), g)
        # aurora blobs
        for i, col in enumerate(("#3b82f6", "#8b5cf6", "#06b6d4", "#10b981")):
            cx = w * (0.5 + 0.42 * math.sin(t * 0.35 + i * 1.7))
            cy = h * (0.5 + 0.38 * math.cos(t * 0.27 + i * 2.1))
            r = max(w, h) * 0.38
            rg = QRadialGradient(QPointF(cx, cy), r)
            rg.setColorAt(0, _a(col, 85))
            rg.setColorAt(1, _a(col, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(rg)
            p.drawEllipse(QPointF(cx, cy), r, r)
        # constellation
        pos = [QPointF(x * w, y * h) for x, y, *_ in self.pts]
        if self._mouse is not None:
            pos.append(QPointF(self._mouse))
        link = 120.0
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                d = math.hypot(pos[i].x() - pos[j].x(), pos[i].y() - pos[j].y())
                if d < link:
                    a = (1 - d / link) * (110 if j == len(pos) - 1 and self._mouse is not None else 55)
                    p.setPen(QPen(_a("#9db8ff", a), 1))
                    p.drawLine(pos[i], pos[j])
        for (x, y, _vx, _vy, sz), q in zip(self.pts, pos):
            tw = 0.5 + 0.5 * math.sin(t * 2 + x * 9)
            p.setPen(Qt.NoPen)
            p.setBrush(_a("#ffffff", 90 + 120 * tw))
            p.drawEllipse(q, sz, sz)
        # text
        p.setPen(_a("#9db8ff", 255))
        f = QFont(self.font()); f.setPointSizeF(8.5); f.setBold(True); f.setLetterSpacing(QFont.AbsoluteSpacing, 2.4)
        p.setFont(f)
        p.drawText(QRectF(34, 26, 420, 16), Qt.AlignLeft, "FINANCIAL NLP · LIVE MARKET MOOD")
        f = QFont(self.font()); f.setPointSizeF(31); f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("white"))
        p.drawText(QRectF(32, 46, 520, 52), Qt.AlignLeft | Qt.AlignVCenter, "SentimentBench")
        # shimmer sweep across the title
        sx = ((t * 160) % (w + 400)) - 200
        sh = QLinearGradient(sx - 60, 0, sx + 60, 0)
        sh.setColorAt(0, _a("white", 0)); sh.setColorAt(0.5, _a("#9db8ff", 90)); sh.setColorAt(1, _a("white", 0))
        p.save()
        p.setClipRect(QRectF(32, 46, 300, 52))
        p.setPen(Qt.NoPen)
        p.setBrush(sh)
        p.drawRect(QRectF(sx - 60, 46, 120, 52))
        p.restore()
        f = QFont(self.font()); f.setPointSizeF(12.5)
        p.setFont(f)
        p.setPen(_a("#dbe5ff", 235))
        p.drawText(QRectF(34, 100, 560, 24), Qt.AlignLeft | Qt.AlignVCenter,
                   "Naive Bayes, BERT and FinBERT read the news. One consensus.")
        # hint pill
        pill = QRectF(34, h - 58, 300, 30)
        p.setPen(QPen(_a("#9db8ff", 120), 1))
        p.setBrush(_a("#ffffff", 22))
        p.drawRoundedRect(pill, 15, 15)
        f.setPointSizeF(10)
        p.setFont(f)
        p.setPen(_a("white", 230))
        p.drawText(pill, Qt.AlignCenter, "⌕  Press Ctrl+K and search any company")
        # stat blocks
        n = len(self.stats)
        bw = 150
        x0 = w - 34 - n * bw
        for i, (k, (tgt, cur, kind, cap)) in enumerate(self.stats.items()):
            x = x0 + i * bw
            p.setPen(QPen(_a("#9db8ff", 60), 1))
            if i:
                p.drawLine(QPointF(x - 8, 58), QPointF(x - 8, h - 58))
            f = QFont(self.font()); f.setPointSizeF(25); f.setBold(True)
            p.setFont(f)
            p.setPen(QColor("white") if tgt is not None else _a("white", 110))
            txt = fmt_count(cur, kind) if tgt is not None else "—"
            p.drawText(QRectF(x, 56, bw - 14, 44), Qt.AlignLeft | Qt.AlignVCenter, txt)
            f = QFont(self.font()); f.setPointSizeF(7.5); f.setBold(True); f.setLetterSpacing(QFont.AbsoluteSpacing, 1.2)
            p.setFont(f)
            p.setPen(_a("#9db8ff", 230))
            p.drawText(QRectF(x, 100, bw - 10, 16), Qt.AlignLeft, cap)
        if self.device:
            f = QFont(self.font()); f.setPointSizeF(8.5)
            p.setFont(f)
            p.setPen(_a("#7ee0b0", 255))
            p.drawText(QRectF(x0, h - 58, n * bw, 30), Qt.AlignRight | Qt.AlignVCenter, f"●  {self.device}")
        p.end()


# ------------------------------------------------------------------
class Leaderboard(_Animated):
    """Animated model race on macro-F1. Ranks slide, bars grow, numbers count up."""
    ORDER = ("Naive Bayes", "BERT", "FinBERT", "Ensemble")

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(250)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.data = {}      # name -> dict(f1, acc, auc)
        self.best = None
        self.cached = False
        self._y = {n: float(i) for i, n in enumerate(self.ORDER)}
        self._w = {n: 0.0 for n in self.ORDER}
        self._v = {n: 0.0 for n in self.ORDER}

    def set_data(self, data: dict, best: str = None, cached: bool = False):
        self.data = {k: v for k, v in data.items() if k in self.ORDER and v and v.get("f1") is not None}
        self.best = best
        self.cached = cached

    def advance(self):
        ranked = sorted(self.data, key=lambda n: -self.data[n]["f1"])
        for i, n in enumerate(ranked):
            self._y[n] = _ease(self._y[n], i, 0.14)
            lo = 0.4
            tgt = max(0.0, (self.data[n]["f1"] - lo) / (1.0 - lo))
            self._w[n] = _ease(self._w[n], tgt, 0.08)
            self._v[n] = _ease(self._v[n], self.data[n]["f1"], 0.08)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if not self.data:
            self._paint_empty(p, w, h)
            p.end()
            return
        rows = len(self.data)
        top = 8
        rh = min(72, (h - top - 28) / max(rows, 1))
        label_w = 112
        right = 150
        bar_x = label_w + 8
        bar_w = max(60, w - bar_x - right)
        ranked = sorted(self.data, key=lambda n: -self.data[n]["f1"])
        for n in ranked:
            d = self.data[n]
            y = top + self._y[n] * rh
            col = QColor(theme.MODEL_COLORS.get(n, "#4f8cff"))
            best = n == self.best
            p.setPen(QColor(theme.c("text")))
            f = QFont(self.font()); f.setPointSizeF(10.5); f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(0, y, label_w, rh - 8), Qt.AlignLeft | Qt.AlignVCenter, n)
            track = QRectF(bar_x, y + (rh - 8) / 2 - 11, bar_w, 22)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.c("surface_alt")))
            p.drawRoundedRect(track, 11, 11)
            fill = QRectF(track.left(), track.top(), max(22, track.width() * self._w[n]), track.height())
            gr = QLinearGradient(fill.left(), 0, fill.right(), 0)
            gr.setColorAt(0, _a(col, 140))
            gr.setColorAt(1, col)
            if best:
                rg = QRadialGradient(QPointF(fill.right(), fill.center().y()), 26)
                rg.setColorAt(0, _a(col, 140)); rg.setColorAt(1, _a(col, 0))
                p.setBrush(rg)
                p.drawEllipse(QPointF(fill.right(), fill.center().y()), 26, 26)
            p.setBrush(gr)
            p.drawRoundedRect(fill, 11, 11)
            f.setPointSizeF(10.5)
            p.setFont(f)
            p.setPen(QColor("white"))
            p.drawText(fill.adjusted(0, 0, -10, 0), Qt.AlignRight | Qt.AlignVCenter, f"{self._v[n]:.3f}")
            sub = f"acc {d['acc']:.3f}" + (f" · AUC {d['auc']:.3f}" if d.get("auc") else "")
            f.setPointSizeF(8); f.setBold(False)
            p.setFont(f)
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(QRectF(bar_x + bar_w + 10, y, right - 10, rh - 8), Qt.AlignLeft | Qt.AlignVCenter, sub)
            if best:
                f.setBold(True); f.setPointSizeF(8)
                p.setFont(f)
                p.setPen(QColor("#f5a524"))
                p.drawText(QRectF(0, y + rh - 20, label_w, 14), Qt.AlignLeft, "★ BEST")
        if self.cached:
            f = QFont(self.font()); f.setPointSizeF(8)
            p.setFont(f)
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(QRectF(0, h - 18, w, 16), Qt.AlignRight, "from your last evaluation · re-run to refresh")
        p.end()

    def _paint_empty(self, p, w, h):
        for i in range(4):
            y = 10 + i * 52
            track = QRectF(120, y + 8, w - 140, 22)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.c("surface_alt")))
            p.drawRoundedRect(track, 11, 11)
            sh = (self._t * 0.6 + i * 0.18) % 1.6 - 0.3
            g = QLinearGradient(track.left() + track.width() * sh, 0, track.left() + track.width() * (sh + 0.25), 0)
            g.setColorAt(0, _a(theme.c("accent"), 0)); g.setColorAt(0.5, _a(theme.c("accent"), 50)); g.setColorAt(1, _a(theme.c("accent"), 0))
            p.setBrush(g)
            p.drawRoundedRect(track, 11, 11)
        p.setPen(QColor(theme.c("text_muted")))
        f = QFont(self.font()); f.setPointSizeF(10.5)
        p.setFont(f)
        p.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, "Run an evaluation to reveal the model leaderboard")


# ------------------------------------------------------------------
class MoodGauge(_Animated):
    """Semi-circular consensus gauge, -100 (sell) .. +100 (buy)."""

    def __init__(self, sell=-15.0, buy=15.0):
        super().__init__()
        self.sell, self.buy = sell, buy
        self.setMinimumSize(230, 190)
        self.score = None
        self.rating = ""
        self.sub = ""
        self._needle = 0.0

    def set_value(self, score, rating="", sub=""):
        self.score, self.rating, self.sub = score, rating, sub

    def advance(self):
        tgt = 0.0 if self.score is None else max(-100, min(100, self.score))
        self._needle = _ease(self._needle, tgt, 0.07)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        side = min(w - 24, (h - 96) * 2)
        rect = QRectF((w - side) / 2, 10, side, side)
        p.setBrush(Qt.NoBrush)

        def ang(v):  # -100..100 -> 180..0 degrees
            return 180 - (v + 100) / 200 * 180
        for lo, hi, col in ((-100, self.sell, theme.c("neg")), (self.sell, self.buy, theme.c("neu")),
                            (self.buy, 100, theme.c("pos"))):
            a0, a1 = ang(hi), ang(lo)
            p.setPen(QPen(_a(col, 70 if self.score is None else 215), 13, Qt.SolidLine, Qt.FlatCap))
            p.drawArc(rect, int(a0 * 16), int((a1 - a0) * 16))
        cx, cy = rect.center().x(), rect.center().y()
        rad = side / 2 - 30
        a = math.radians(ang(self._needle))
        tip = QPointF(cx + rad * math.cos(a), cy - rad * math.sin(a))
        p.setPen(QPen(QColor(theme.c("text")), 3, Qt.SolidLine, Qt.RoundCap))
        if self.score is not None:
            p.drawLine(QPointF(cx, cy), tip)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.c("text")))
        p.drawEllipse(QPointF(cx, cy), 6, 6)
        f = QFont(self.font()); f.setPointSizeF(21); f.setBold(True)
        p.setFont(f)
        txt = "—" if self.score is None else f"{self._needle:+.0f}"
        p.setPen(QColor(theme.c("text")))
        p.drawText(QRectF(0, cy + 8, w, 34), Qt.AlignCenter, txt)
        f.setPointSizeF(9)
        f.setBold(True)
        p.setFont(f)
        colr = {"BUY": theme.c("pos"), "SELL": theme.c("neg")}.get(self.rating, theme.c("text_muted"))
        p.setPen(QColor(colr))
        p.drawText(QRectF(0, cy + 42, w, 18), Qt.AlignCenter, self.rating or "consensus net sentiment")
        if self.sub:
            f.setBold(False); f.setPointSizeF(8)
            p.setFont(f)
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(QRectF(0, cy + 60, w, 16), Qt.AlignCenter, self.sub)
        p.end()


class Sparkline(_Animated):
    """Animated price area chart (draws itself in)."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(110)
        self.vals = []
        self._prog = 0.0

    def set_values(self, vals):
        new = [float(v) for v in vals if v == v][-90:]
        if new != self.vals:
            self.vals = new
            self._prog = 0.0

    def advance(self):
        self._prog = min(1.0, self._prog + 0.03)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if len(self.vals) < 2:
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(self.rect(), Qt.AlignCenter, "price history appears here")
            p.end()
            return
        lo, hi = min(self.vals), max(self.vals)
        span = (hi - lo) or 1.0
        up = self.vals[-1] >= self.vals[0]
        col = QColor(theme.c("pos") if up else theme.c("neg"))
        n = len(self.vals)
        pts = [QPointF(8 + (w - 16) * i / (n - 1), h - 10 - (h - 22) * (v - lo) / span)
               for i, v in enumerate(self.vals)]
        shown = max(2, int(n * self._prog))
        path = QPainterPath(pts[0])
        for q in pts[1:shown]:
            path.lineTo(q)
        fill = QPainterPath(path)
        fill.lineTo(pts[shown - 1].x(), h)
        fill.lineTo(pts[0].x(), h)
        fill.closeSubpath()
        g = QLinearGradient(0, 0, 0, h)
        g.setColorAt(0, _a(col, 90))
        g.setColorAt(1, _a(col, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawPath(fill)
        p.setBrush(Qt.NoBrush)
        for wd, al in ((8, 28), (2.4, 255)):
            p.setPen(QPen(_a(col, al), wd, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path)
        head = pts[shown - 1]
        pulse = 4 + 2 * math.sin(self._t * 4)
        rg = QRadialGradient(head, pulse * 3)
        rg.setColorAt(0, _a(col, 170)); rg.setColorAt(1, _a(col, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(rg)
        p.drawEllipse(head, pulse * 3, pulse * 3)
        p.setBrush(QColor(theme.c("surface")))
        p.setPen(QPen(col, 2))
        p.drawEllipse(head, 3.5, 3.5)
        p.end()


class Donut(_Animated):
    """Consensus split across every model/headline vote."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(170, 170)
        self.counts = None
        self._sweep = 0.0

    def set_counts(self, pos, neu, neg):
        self.counts = (pos, neu, neg)
        self._sweep = 0.0

    def advance(self):
        self._sweep = min(1.0, self._sweep + 0.035)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        side = min(w, h) - 24
        rect = QRectF((w - side) / 2, (h - side) / 2, side, side)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(theme.c("surface_alt")), 16))
        p.drawArc(rect, 0, 360 * 16)
        total = sum(self.counts) if self.counts else 0
        if total:
            e = 1 - (1 - self._sweep) ** 3
            start = 90.0
            for val, col in zip(self.counts, (theme.c("pos"), theme.c("neu"), theme.c("neg"))):
                span = -360.0 * val / total * e
                p.setPen(QPen(QColor(col), 16, Qt.SolidLine, Qt.FlatCap))
                if val:
                    p.drawArc(rect, int(start * 16), int(span * 16))
                start += span
            pos_pct = 100 * self.counts[0] / total
            f = QFont(self.font()); f.setPointSizeF(19); f.setBold(True)
            p.setFont(f)
            p.setPen(QColor(theme.c("text")))
            p.drawText(rect.adjusted(0, -8, 0, -8), Qt.AlignCenter, f"{pos_pct * e:.0f}%")
            f.setPointSizeF(8); f.setBold(False)
            p.setFont(f)
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(rect.adjusted(0, 34, 0, 34), Qt.AlignCenter, "positive votes")
        else:
            p.setPen(QColor(theme.c("text_faint")))
            p.drawText(rect, Qt.AlignCenter, "no data")
        p.end()


class CountTile(QFrame):
    """Card with a count-up number (ints) and a caption."""

    def __init__(self, title: str):
        super().__init__()
        from PySide6.QtWidgets import QVBoxLayout
        from ui.widgets import label
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(2)
        self.t = label(title.upper(), "stat-title")
        self.v = label("--", "stat-value")
        self.s = label("", "faint")
        for x in (self.t, self.v, self.s):
            lay.addWidget(x)
        self._target = None
        self._cur = 0.0
        self._fmt = "{:.0f}"
        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._tick)

    def set_count(self, value, tone_name=None, sub="", suffix=""):
        from ui.widgets import tone
        self._target = float(value)
        self._cur = 0.0
        self._suffix = suffix
        tone(self.v, tone_name or "")
        self.s.setText(sub)
        self.s.setVisible(bool(sub))
        self._timer.start()

    def set_text(self, text, tone_name=None, sub=""):
        from ui.widgets import tone
        self._timer.stop()
        self.v.setText(text)
        tone(self.v, tone_name or "")
        self.s.setText(sub)
        self.s.setVisible(bool(sub))

    def _tick(self):
        self._cur = _ease(self._cur, self._target, 0.18)
        if abs(self._cur - self._target) < 0.5:
            self._cur = self._target
            self._timer.stop()
        self.v.setText(f"{self._cur:.0f}{getattr(self, '_suffix', '')}")
