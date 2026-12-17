"""ui/v4/draw.py - tiny QPainter helpers shared by delegates and painted widgets."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QFontMetricsF

from ui import theme

LEFT_VC = Qt.AlignLeft | Qt.AlignVCenter
RIGHT_VC = Qt.AlignRight | Qt.AlignVCenter
CENTER = Qt.AlignCenter


def text(p: QPainter, rect, s, font, color, flags=LEFT_VC):
    p.setFont(font)
    p.setPen(QColor(color) if not isinstance(color, QColor) else color)
    p.drawText(QRectF(rect), flags, s)


def elide(p: QPainter, s: str, width: float, mode=Qt.ElideRight) -> str:
    return QFontMetricsF(p.font()).elidedText(s, mode, width)


def prob_bar(p: QPainter, r: QRectF, dist: dict, radius=3):
    """Segmented positive / neutral / negative probability bar."""
    p.setPen(Qt.NoPen)
    p.setBrush(theme.qc("track"))
    p.drawRoundedRect(r, radius, radius)
    if not dist:
        return
    path = QPainterPath()
    path.addRoundedRect(r, radius, radius)
    p.save()
    p.setClipPath(path)
    x = r.left()
    for key, col in (("positive", "pos"), ("neutral", "neu"), ("negative", "neg")):
        w = r.width() * max(0.0, min(1.0, float(dist.get(key, 0.0))))
        if w > 0:
            p.setBrush(theme.qc(col))
            p.drawRect(QRectF(x, r.top(), w, r.height()))
            x += w
    p.restore()


def count_bar(p: QPainter, r: QRectF, mix: dict, radius=3):
    tot = sum(mix.values()) or 0
    if not tot:
        p.setPen(Qt.NoPen)
        p.setBrush(theme.qc("track"))
        p.drawRoundedRect(r, radius, radius)
        return
    prob_bar(p, r, {k: v / tot for k, v in mix.items()}, radius)


def sparkline(p: QPainter, r: QRectF, vals, color=None, width=1.4):
    if not vals or len(vals) < 2:
        p.setPen(QPen(theme.qc("hair"), 1))
        p.drawLine(QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y()))
        return
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    col = QColor(color) if color else QColor(theme.c("pos" if vals[-1] >= vals[0] else "neg"))
    pts = [QPointF(r.left() + r.width() * i / (len(vals) - 1), r.bottom() - r.height() * (v - lo) / span)
           for i, v in enumerate(vals)]
    path = QPainterPath(pts[0])
    for q in pts[1:]:
        path.lineTo(q)
    p.setPen(QPen(col, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)


def glyph(p: QPainter, cx: float, cy: float, label: str, size=9.0, color=None):
    """Triangle up / circle / triangle down centred at (cx, cy)."""
    col = QColor(color) if color else QColor(theme.sentiment_color(label))
    p.setPen(Qt.NoPen)
    p.setBrush(col)
    h = size / 2
    if label == "positive":
        p.drawPolygon([QPointF(cx, cy - h), QPointF(cx + h, cy + h * 0.8), QPointF(cx - h, cy + h * 0.8)])
    elif label == "negative":
        p.drawPolygon([QPointF(cx - h, cy - h * 0.8), QPointF(cx + h, cy - h * 0.8), QPointF(cx, cy + h)])
    else:
        p.drawEllipse(QPointF(cx, cy), h * 0.8, h * 0.8)


def model_square(p: QPainter, x: float, cy: float, model: str, s=8.0):
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(theme.model_color(model)))
    p.drawRoundedRect(QRectF(x, cy - s / 2, s, s), 2, 2)


def chip(p: QPainter, r: QRectF, s: str, fg, bg, font=None, radius=4):
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(bg) if not isinstance(bg, QColor) else bg)
    p.drawRoundedRect(r, radius, radius)
    text(p, r, s, font or theme.ui_font(10, True), fg, CENTER)


def fmt_price(v, d=2):
    return "-" if v is None else f"{v:,.{d}f}"


def fmt_pct(v, d=2, sign=True):
    return "-" if v is None else (f"{v:+.{d}f}%" if sign else f"{v:.{d}f}%")


def nice_ticks(lo, hi, n=5):
    import math
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.ceil(lo / step) * step
    out, v = [], start
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out
