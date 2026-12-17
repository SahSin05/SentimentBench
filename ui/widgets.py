"""ui/widgets.py - small reusable widgets shared by the views.

Anything colored reads from ui.theme at paint time, so a theme switch only
needs a repaint. Label styling goes through dynamic properties ("role" /
"tone") that the global stylesheet in ui/theme.py understands.
"""

from PySide6.QtCore import Qt, QRectF, QSize
from PySide6.QtGui import QPainter, QColor, QPen, QFont
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget, QSizePolicy

from ui import theme


# ------------------------------------------------------------------
# Property helpers
# ------------------------------------------------------------------
def _repolish(w: QWidget) -> None:
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()


def role(w: QWidget, name: str) -> QWidget:
    w.setProperty("role", name)
    _repolish(w)
    return w


def tone(w: QWidget, name: str) -> QWidget:
    w.setProperty("tone", name or "")
    _repolish(w)
    return w


def label(text: str = "", r: str = None, t: str = None, wrap: bool = False) -> QLabel:
    lbl = QLabel(text)
    if r:
        lbl.setProperty("role", r)
    if t:
        lbl.setProperty("tone", t)
    lbl.setWordWrap(wrap)
    return lbl


def chip(text: str, t: str = None) -> QLabel:
    lbl = label(text, "chip", t)
    lbl.setAlignment(Qt.AlignCenter)
    lbl.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
    return lbl


def button(text: str, variant: str = None, tooltip: str = None):
    from PySide6.QtWidgets import QPushButton
    b = QPushButton(text)
    if variant:
        b.setProperty("variant", variant)
    if tooltip:
        b.setToolTip(tooltip)
    b.setCursor(Qt.PointingHandCursor)
    return b


# ------------------------------------------------------------------
# Card + stat tile
# ------------------------------------------------------------------
class Card(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setFrameShape(QFrame.NoFrame)


class StatTile(Card):
    """Small card: UPPERCASE caption over a big value."""

    def __init__(self, title: str, value: str = "--"):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(2)
        self.title_lbl = label(title.upper(), "stat-title")
        self.value_lbl = label(value, "stat-value")
        self.sub_lbl = label("", "faint")
        self.sub_lbl.hide()
        lay.addWidget(self.title_lbl)
        lay.addWidget(self.value_lbl)
        lay.addWidget(self.sub_lbl)

    def set_value(self, text: str, t: str = None, sub: str = None):
        self.value_lbl.setText(text)
        tone(self.value_lbl, t or "")
        if sub:
            self.sub_lbl.setText(sub)
            self.sub_lbl.show()
        else:
            self.sub_lbl.hide()


# ------------------------------------------------------------------
# Stacked sentiment bar
# ------------------------------------------------------------------
class SentimentBar(QWidget):
    """Horizontal stacked bar: positive | neutral | negative (percent)."""

    def __init__(self, height: int = 22):
        super().__init__()
        self._pos = self._neu = self._neg = 0.0
        self._empty = True
        self.setFixedHeight(height)
        self.setMinimumWidth(160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_values(self, pos: float, neu: float, neg: float):
        self._pos, self._neu, self._neg = pos, neu, neg
        self._empty = (pos + neu + neg) <= 0
        self.setToolTip(f"Positive {pos:.1f}%  ·  Neutral {neu:.1f}%  ·  Negative {neg:.1f}%")
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        radius = r.height() / 2
        # clip to a pill so segment ends are rounded
        from PySide6.QtGui import QPainterPath
        path = QPainterPath()
        path.addRoundedRect(r, radius, radius)
        p.setClipPath(path)
        p.fillRect(r, QColor(theme.c("surface_alt")))
        if not self._empty:
            total = self._pos + self._neu + self._neg
            x = 0.0
            font = QFont(self.font())
            font.setPixelSize(11)
            font.setBold(True)
            p.setFont(font)
            for value, key in ((self._pos, "pos"), (self._neu, "neu"), (self._neg, "neg")):
                w = r.width() * value / total
                if w <= 0:
                    continue
                seg = QRectF(x, 0, w, r.height())
                p.fillRect(seg, QColor(theme.c(key)))
                if w > 38:
                    p.setPen(QColor("#ffffff"))
                    p.drawText(seg, Qt.AlignCenter, f"{value:.0f}%")
                x += w
        p.setClipping(False)
        p.setPen(QPen(QColor(theme.c("border")), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)


# ------------------------------------------------------------------
# Rating gauge (-100 .. +100)
# ------------------------------------------------------------------
class ScoreGauge(QWidget):
    """Horizontal gauge with sell/hold/buy zones and a marker."""

    def __init__(self, sell_threshold: float, buy_threshold: float):
        super().__init__()
        self._sell = sell_threshold
        self._buy = buy_threshold
        self._score = None
        self.setFixedHeight(54)
        self.setMinimumWidth(260)

    def set_score(self, score):
        self._score = score
        self.update()

    def sizeHint(self):
        return QSize(420, 54)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        left, right = 22.0, self.width() - 22.0
        span = right - left
        bar_y, bar_h = 14.0, 12.0

        def x_of(v):
            return left + (v + 100.0) / 200.0 * span

        zones = (
            (-100, self._sell, "neg"),
            (self._sell, self._buy, "warn"),
            (self._buy, 100, "pos"),
        )
        for lo, hi, key in zones:
            col = QColor(theme.c(key))
            col.setAlpha(190)
            p.fillRect(QRectF(x_of(lo), bar_y, x_of(hi) - x_of(lo), bar_h), col)

        small = QFont(self.font())
        small.setPixelSize(10)
        p.setFont(small)
        p.setPen(QColor(theme.c("text_faint")))
        for v, txt in ((-100, "-100"), (self._sell, f"{self._sell:+.0f}"), (0, "0"),
                       (self._buy, f"{self._buy:+.0f}"), (100, "+100")):
            tx = x_of(v)
            p.drawLine(int(tx), int(bar_y + bar_h), int(tx), int(bar_y + bar_h + 4))
            p.drawText(QRectF(tx - 20, bar_y + bar_h + 5, 40, 14), Qt.AlignCenter, txt)

        if self._score is not None:
            s = max(-100.0, min(100.0, self._score))
            mx = x_of(s)
            p.setPen(QPen(QColor(theme.c("text")), 2))
            p.drawLine(int(mx), int(bar_y - 6), int(mx), int(bar_y + bar_h + 2))
            p.setBrush(QColor(theme.c("text")))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QRectF(mx - 5, bar_y - 11, 10, 10))


class EmptyState(QLabel):
    def __init__(self, text: str):
        super().__init__(text)
        self.setProperty("role", "empty")
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)


class DivergingBar(QWidget):
    """Centered bar for a -100..+100 net score: negative grows left in
    red, positive grows right in green. Replaces the old QProgressBar
    which could not show a signed value correctly."""

    def __init__(self, height: int = 18):
        super().__init__()
        self._v = 0.0
        self._has = False
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_value(self, v):
        self._has = v is not None
        self._v = 0.0 if v is None else max(-100.0, min(100.0, float(v)))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        rad = r.height() / 2
        p.setPen(QPen(QColor(theme.c("border")), 1))
        p.setBrush(QColor(theme.c("surface_alt")))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), rad, rad)
        mid = r.width() / 2
        if self._has and abs(self._v) > 0.05:
            key = "pos" if self._v > 5 else ("neg" if self._v < -5 else "warn")
            w = abs(self._v) / 100.0 * mid
            x = mid if self._v > 0 else mid - w
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.c(key)))
            p.drawRoundedRect(QRectF(x, 2, max(w, 3), r.height() - 4), rad - 2, rad - 2)
        p.setPen(QPen(QColor(theme.c("text_faint")), 1))
        p.drawLine(int(mid), 1, int(mid), int(r.height() - 1))
