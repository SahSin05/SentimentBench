"""ui/v4/widgets.py - small painted widgets (gauge, signed bars, dot plots...). All colours read from ui.theme."""

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QFrame, QSizePolicy, QWidget

import config
from ui import theme
from ui.v4 import draw


class Canvas(QWidget):
    """Antialiased paint surface; subclasses implement paint(p, rect)."""

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        self.paint(p, QRectF(self.rect()))

    def paint(self, p, r):
        pass


def card(name="card") -> QFrame:
    f = QFrame()
    f.setObjectName(name)
    return f


# ----------------------------------------------------------------------- gauge
class Gauge(Canvas):
    """Semicircle with SELL / HOLD / BUY zones, a needle and the score in mono at the centre."""

    def __init__(self, big=False):
        super().__init__()
        self.big = big
        self.score = None
        self.buy, self.sell = config.RATING_BUY_THRESHOLD, config.RATING_SELL_THRESHOLD
        self.setMinimumSize(260 if big else 170, 190 if big else 120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_score(self, score):
        self.score = score
        self.update()

    @staticmethod
    def _ang(score):
        return 180.0 - (max(-100.0, min(100.0, score)) + 100.0) / 200.0 * 180.0

    def paint(self, p, r):
        w, h = r.width(), r.height()
        thick = 16 if self.big else 10
        rad = max(40.0, min((w - 56) / 2, h - (64 if self.big else 44)))
        cx, cy = w / 2, 14 + rad + (8 if self.big else 0)
        arc = QRectF(cx - rad, cy - rad, rad * 2, rad * 2)
        for lo, hi, col in ((-100, self.sell, "neg"), (self.sell, self.buy, "neu"), (self.buy, 100, "pos")):
            a0, a1 = self._ang(hi), self._ang(lo)
            c = theme.qc(col, 0.9 if col != "neu" else 0.55)
            p.setPen(QPen(c, thick, Qt.SolidLine, Qt.FlatCap))
            p.drawArc(arc, int(a0 * 16), int((a1 - a0) * 16))
        # zone labels
        f = theme.ui_font(10.5 if self.big else 9.5, True)
        for txt, sc, col in (("SELL", -80, "neg"), ("HOLD", 0, "neu"), ("BUY", 80, "pos")):
            a = math.radians(self._ang(sc))
            rr = rad + thick / 2 + (11 if self.big else 9)
            draw.text(p, QRectF(cx + rr * math.cos(a) - 24, cy - rr * math.sin(a) - 8, 48, 16), txt, f,
                      theme.qc(col), draw.CENTER)
        if self.big:      # threshold ticks
            for sc, lab in ((self.sell, "sell threshold"), (self.buy, "buy threshold")):
                a = math.radians(self._ang(sc))
                p.setPen(QPen(theme.qc("text"), 1.4))
                p.drawLine(QPointF(cx + (rad - thick) * math.cos(a), cy - (rad - thick) * math.sin(a)),
                           QPointF(cx + (rad + thick) * math.cos(a), cy - (rad + thick) * math.sin(a)))
                tx = cx + (rad - thick - 8) * math.cos(a) * 0.82
                draw.text(p, QRectF(tx - 50, cy + 6, 100, 14), f"{lab} {sc:+.0f}", theme.ui_font(10),
                          theme.qc("text_faint"), draw.CENTER)
        if self.score is None:
            draw.text(p, QRectF(cx - 60, cy - rad * 0.45, 120, 30), "--", theme.mono_font(30 if self.big else 20, True),
                      theme.qc("text_faint"), draw.CENTER)
            return
        a = math.radians(self._ang(self.score))
        L = rad - thick - 4
        p.setPen(QPen(theme.qc("text"), 2.4, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(cx, cy), QPointF(cx + L * math.cos(a), cy - L * math.sin(a)))
        p.setPen(Qt.NoPen)
        p.setBrush(theme.qc("text"))
        p.drawEllipse(QPointF(cx, cy), 5, 5)
        col = "pos" if self.score >= self.buy else "neg" if self.score <= self.sell else "text"
        draw.text(p, QRectF(cx - 90, cy - rad * 0.62, 180, 44 if self.big else 30), f"{self.score:+.1f}",
                  theme.mono_font(40 if self.big else 24, True), theme.qc(col), draw.CENTER)


# ------------------------------------------------------------------ signed bars
class SignedBars(Canvas):
    """One row per item: label, bar centred on zero (-100..100), mono value."""

    def __init__(self, row_h=26):
        super().__init__()
        self.items = []         # [(name, net, color)]
        self.row_h = row_h
        self.setMinimumHeight(row_h * 3 + 4)

    def set_items(self, items):
        self.items = items
        self.setMinimumHeight(max(1, len(items)) * self.row_h + 4)
        self.update()

    def paint(self, p, r):
        lab_w, val_w = 74, 54
        x0, x1 = lab_w, r.width() - val_w
        mid = (x0 + x1) / 2
        for i, (name, net, col) in enumerate(self.items):
            cy = 2 + i * self.row_h + self.row_h / 2
            draw.model_square(p, 2, cy, name)
            draw.text(p, QRectF(14, cy - 9, lab_w - 14, 18), theme.MODEL_SHORT.get(name, name), theme.ui_font(11.5, True),
                      theme.qc("text_muted"))
            p.setPen(Qt.NoPen)
            p.setBrush(theme.qc("track"))
            p.drawRoundedRect(QRectF(x0, cy - 4, x1 - x0, 8), 4, 4)
            half = (x1 - x0) / 2
            wv = half * max(-1.0, min(1.0, net / 100.0))
            c = theme.qc("pos" if net > 0 else "neg")
            p.setBrush(c)
            p.drawRoundedRect(QRectF(min(mid, mid + wv), cy - 4, abs(wv) or 1, 8), 3, 3)
            p.setPen(QPen(theme.qc("text_faint"), 1))
            p.drawLine(QPointF(mid, cy - 8), QPointF(mid, cy + 8))
            draw.text(p, QRectF(x1 + 4, cy - 9, val_w - 4, 18), f"{net:+.1f}", theme.mono_font(12), theme.qc("text"),
                      draw.RIGHT_VC)


class StackBar(Canvas):
    def __init__(self, h=10):
        super().__init__()
        self.mix = {}
        self.setFixedHeight(h)

    def set_mix(self, mix):
        self.mix = mix
        self.update()

    def paint(self, p, r):
        draw.count_bar(p, QRectF(0, 0, r.width(), r.height()), self.mix, radius=r.height() / 2)


class Meter3(Canvas):
    """Low / Medium / High three-step meter."""

    def __init__(self):
        super().__init__()
        self.level = 0           # 0..3
        self.setFixedHeight(36)

    def set_level(self, lv):
        self.level = lv
        self.update()

    def paint(self, p, r):
        gap = 6
        w = (r.width() - 2 * gap) / 3
        names = ("Low", "Medium", "High")
        for i in range(3):
            x = i * (w + gap)
            on = i < self.level
            p.setPen(Qt.NoPen)
            p.setBrush(theme.qc("accent") if on else theme.qc("track"))
            p.drawRoundedRect(QRectF(x, 0, w, 8), 4, 4)
            draw.text(p, QRectF(x, 12, w, 16), names[i], theme.ui_font(11, on),
                      theme.qc("text" if on and i == self.level - 1 else "text_faint"), draw.CENTER)


class AgreeSquares(Canvas):
    """One square per analysed headline: check = all three agree, ! = not."""

    def __init__(self):
        super().__init__()
        self.flags = []
        self.setMinimumHeight(40)

    def set_flags(self, flags):
        self.flags = flags
        s = 24
        per = max(1, 480 // (s + 6))
        self.setMinimumHeight(((len(flags) - 1) // per + 1) * (s + 6) if flags else 40)
        self.update()

    def paint(self, p, r):
        s, g = 24.0, 6.0
        per = max(1, int((r.width() + g) // (s + g)))
        for i, ok in enumerate(self.flags):
            x, y = (i % per) * (s + g), (i // per) * (s + g)
            col = theme.c("pos" if ok else "warn")
            rect = QRectF(x, y, s, s)
            p.setPen(QPen(QColor(col), 1))
            p.setBrush(theme.tint(col, 0.16))
            p.drawRoundedRect(rect, 5, 5)
            draw.text(p, rect, "✓" if ok else "!", theme.ui_font(12, True), QColor(col), draw.CENTER)


class HeadlineBars(Canvas):
    """Signed consensus bars per headline, oldest -> newest; selected one outlined in accent."""
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.rows = []          # NewsRow, already ordered oldest..newest
        self.sel = -1
        self.setMinimumHeight(120)
        self.setCursor(Qt.PointingHandCursor)

    def set_rows(self, rows, sel):
        self.rows, self.sel = rows, sel
        self.update()

    def _geo(self, r):
        n = max(len(self.rows), 1)
        pw = r.width() - 16
        slot = pw / n
        return n, slot, 8, 6, r.height() - 28

    def paint(self, p, r):
        n, slot, x0, top, bot = self._geo(r)
        mid = (top + bot) / 2
        p.setPen(QPen(theme.qc("hair"), 1, Qt.DashLine))
        p.drawLine(QPointF(0, mid), QPointF(r.width(), mid))
        bw = min(slot * 0.62, 34)
        for i, row in enumerate(self.rows):
            cx = x0 + slot * (i + 0.5)
            hgt = (bot - top) / 2 * max(-1, min(1, row.net)) * 0.95
            col = QColor(theme.sentiment_color(row.label))
            rect = QRectF(cx - bw / 2, min(mid, mid - hgt), bw, abs(hgt) or 2)
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(rect, 3, 3)
            if row.idx == self.sel:
                p.setPen(QPen(theme.qc("accent"), 2))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(rect.adjusted(-3, -3, 3, 3), 4, 4)
            if n <= 14 or i % 2 == 0:
                from ui.v4.hub import time_ago
                draw.text(p, QRectF(cx - slot / 2, bot + 6, slot, 16), time_ago(row.time).replace(" ago", ""),
                          theme.ui_font(10), theme.qc("text_faint"), draw.CENTER)

    def mousePressEvent(self, e):
        n, slot, x0, *_ = self._geo(QRectF(self.rect()))
        i = int((e.position().x() - x0) // slot)
        if 0 <= i < len(self.rows):
            self.picked.emit(self.rows[i].idx)


# --------------------------------------------------------------------- model lab plots
class DotPlot(Canvas):
    """One row per metric, one dot per model, range line behind; axis lo..hi."""

    def __init__(self, lo=0.5, hi=1.0):
        super().__init__()
        self.lo, self.hi = lo, hi
        self.rows = []          # [(metric, {model: value})]
        self.setMinimumHeight(170)

    def set_rows(self, rows):
        self.rows = rows
        self.update()

    def paint(self, p, r):
        lab, pad = 90, 16
        x0, x1 = lab, r.width() - pad
        n = max(len(self.rows), 1)
        rh = (r.height() - 40) / n
        sx = lambda v: x0 + (v - self.lo) / (self.hi - self.lo) * (x1 - x0)
        for t in range(6):
            v = self.lo + (self.hi - self.lo) * t / 5
            p.setPen(QPen(theme.qc("hair"), 1))
            p.drawLine(QPointF(sx(v), 4), QPointF(sx(v), r.height() - 22))
            draw.text(p, QRectF(sx(v) - 20, r.height() - 20, 40, 14), f"{v:.2f}", theme.mono_font(10),
                      theme.qc("text_faint"), draw.CENTER)
        for i, (name, vals) in enumerate(self.rows):
            cy = 6 + rh * (i + 0.5)
            draw.text(p, QRectF(0, cy - 9, lab - 8, 18), name, theme.ui_font(11.5, True), theme.qc("text_muted"))
            vs = [v for v in vals.values() if v is not None]
            if vs:
                p.setPen(QPen(theme.qc("border_strong"), 3, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(QPointF(sx(min(vs)), cy), QPointF(sx(max(vs)), cy))
            for m, v in vals.items():
                if v is None:
                    continue
                col = QColor(theme.model_color(m))
                p.setPen(QPen(theme.qc("panel"), 1.5))
                p.setBrush(col)
                p.drawEllipse(QPointF(sx(v), cy), 5.5, 5.5)
                if m in ("FinBERT", "Naive Bayes"):
                    draw.text(p, QRectF(sx(v) - 28, cy - 22, 56, 14), f"{v:.3f}", theme.mono_font(10), col, draw.CENTER)


class Dumbbell(Canvas):
    """Per model: hollow dot = PhraseBank, filled dot = Twitter; axis lo..hi."""

    def __init__(self, lo=0.70, hi=1.0):
        super().__init__()
        self.lo, self.hi = lo, hi
        self.rows = []          # [(model, pb, tw)]
        self.setMinimumHeight(150)

    def set_rows(self, rows):
        self.rows = rows
        self.update()

    def paint(self, p, r):
        lab, pad = 90, 16
        x0, x1 = lab, r.width() - pad
        n = max(len(self.rows), 1)
        rh = (r.height() - 54) / n
        sx = lambda v: x0 + (max(self.lo, min(self.hi, v)) - self.lo) / (self.hi - self.lo) * (x1 - x0)
        for t in range(7):
            v = self.lo + (self.hi - self.lo) * t / 6
            p.setPen(QPen(theme.qc("hair"), 1))
            p.drawLine(QPointF(sx(v), 4), QPointF(sx(v), r.height() - 40))
            draw.text(p, QRectF(sx(v) - 20, r.height() - 38, 40, 14), f"{v:.2f}", theme.mono_font(10),
                      theme.qc("text_faint"), draw.CENTER)
        for i, (m, pb, tw) in enumerate(self.rows):
            cy = 6 + rh * (i + 0.5)
            col = QColor(theme.model_color(m))
            draw.model_square(p, 2, cy, m)
            draw.text(p, QRectF(14, cy - 9, lab - 14, 18), m, theme.ui_font(11.5, True), theme.qc("text_muted"))
            if pb is None or tw is None:
                continue
            p.setPen(QPen(theme.tint(col.name(), 0.6), 3, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(sx(pb), cy), QPointF(sx(tw), cy))
            p.setPen(QPen(col, 2))
            p.setBrush(theme.qc("panel"))
            p.drawEllipse(QPointF(sx(pb), cy), 5.5, 5.5)
            p.setPen(QPen(theme.qc("panel"), 1.5))
            p.setBrush(col)
            p.drawEllipse(QPointF(sx(tw), cy), 5.5, 5.5)
        # legend
        y = r.height() - 14
        p.setPen(QPen(theme.qc("text_muted"), 2))
        p.setBrush(theme.qc("panel"))
        p.drawEllipse(QPointF(x0 + 6, y + 6), 4.5, 4.5)
        draw.text(p, QRectF(x0 + 16, y - 1, 120, 14), "PhraseBank", theme.ui_font(10.5), theme.qc("text_muted"))
        p.setPen(Qt.NoPen)
        p.setBrush(theme.qc("text_muted"))
        p.drawEllipse(QPointF(x0 + 140, y + 6), 4.5, 4.5)
        draw.text(p, QRectF(x0 + 150, y - 1, 120, 14), "Twitter", theme.ui_font(10.5), theme.qc("text_muted"))


class PairedBars(Canvas):
    """ECE raw vs after temperature scaling per model; Ensemble is one outlined 'not scaled' bar."""

    def __init__(self):
        super().__init__()
        self.rows = []          # [(model, raw, scaled|None, T|None)]
        self.setMinimumHeight(170)

    def set_rows(self, rows):
        self.rows = rows
        self.update()

    def paint(self, p, r):
        lab, val = 96, 70
        x0, x1 = lab, r.width() - val
        n = max(len(self.rows), 1)
        rh = (r.height() - 22) / n
        mx = max([max(a or 0, b or 0) for _, a, b, _t in self.rows] + [0.01]) * 1.1
        sx = lambda v: (v / mx) * (x1 - x0)
        for i, (m, raw, sc, T) in enumerate(self.rows):
            y = 4 + rh * i
            col = QColor(theme.model_color(m))
            draw.model_square(p, 2, y + rh / 2, m)
            draw.text(p, QRectF(14, y + rh / 2 - 9, lab - 14, 18), m, theme.ui_font(11.5, True), theme.qc("text_muted"))
            bh = min(11.0, rh / 2 - 4)
            if sc is None:         # unscaled ensemble
                warn = theme.qc("warn")
                p.setPen(QPen(warn, 1.6))
                p.setBrush(theme.tint(theme.c("warn"), 0.14))
                p.drawRoundedRect(QRectF(x0, y + rh / 2 - bh / 2, sx(raw), bh), 3, 3)
                draw.text(p, QRectF(x0 + sx(raw) + 6, y + rh / 2 - 9, 140, 18), f"{raw:.3f}  not scaled",
                          theme.mono_font(10.5), warn)
                continue
            p.setPen(Qt.NoPen)
            p.setBrush(theme.tint(col.name(), 0.38))
            p.drawRoundedRect(QRectF(x0, y + rh / 2 - bh - 1, sx(raw), bh), 3, 3)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(x0, y + rh / 2 + 1, sx(sc), bh), 3, 3)
            draw.text(p, QRectF(x0 + sx(raw) + 6, y + rh / 2 - bh - 5, 90, 14), f"{raw:.3f}", theme.mono_font(10),
                      theme.qc("text_faint"))
            draw.text(p, QRectF(x0 + sx(sc) + 6, y + rh / 2 + 1, 150, 14),
                      f"{sc:.3f}" + (f"   T={T:.2f}" if T else ""), theme.mono_font(10), theme.qc("text"))
        draw.text(p, QRectF(x0, r.height() - 16, r.width() - x0, 14), "ECE · faint = raw, solid = after temperature scaling",
                  theme.ui_font(10), theme.qc("text_faint"))
