"""ui/training_dashboard.py - live, animated training dashboard.

Everything drawn here is REAL data streamed from the training loop
(per-step loss / learning rate / gradient norm / throughput / GPU memory,
per-epoch validation accuracy, macro-F1 and confusion matrix, and the
Naive Bayes hyper-parameter search). Nothing is simulated; before training
starts it shows an idle state.

It is deliberately a dark "stage" in both app themes so it reads well on a
projector. `TrainingDashboard.feed(model, event)` is the single entry
point; `replay()` lets a second dashboard (full-screen showcase) catch up.
"""

import math
import random
import time

from PySide6.QtCore import Qt, QTimer, QPointF, QRectF, Signal
from PySide6.QtGui import (
    QColor, QPainter, QPen, QBrush, QFont, QLinearGradient, QPainterPath, QRadialGradient
)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, QLabel, QSizePolicy
)

from ui import theme

BG = QColor("#0a0f1f")
PANEL = QColor("#111a35")
EDGE = QColor("#1f2c55")
TEXT = QColor("#e8edff")
MUTED = QColor("#7d8ab5")
GOOD = QColor("#2fd48a")
WARN = QColor("#f5a524")
MODELS = ("Naive Bayes", "BERT", "FinBERT")


def _col(name: str) -> QColor:
    return QColor(theme.MODEL_COLORS.get(name, "#4f8cff"))


def _alpha(c: QColor, a: int) -> QColor:
    d = QColor(c)
    d.setAlpha(a)
    return d


def _fmt_secs(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else (f"{s // 60}m {s % 60:02d}s" if s >= 60 else f"{s}s")


class _Run:
    """All streamed data for one model's training run."""

    def __init__(self, name: str):
        self.name = name
        self.color = _col(name)
        self.t0 = time.time()
        self.t_end = None
        self.total_steps = 0
        self.epochs_total = 0
        self.steps, self.loss, self.ema, self.lr, self.gn = [], [], [], [], []
        self.epoch_marks = []     # step index where each epoch ended
        self.epochs = []          # per-epoch validation dicts
        self.confusion = None
        self.labels = []
        self.sps = 0.0
        self.gpu_mb = 0.0
        self.last_t = None
        self.grid = {}            # (ngram tuple, alpha) -> f1
        self.grid_axes = None
        self.grid_best = None
        self.done = False
        self.kind = "nb" if name == "Naive Bayes" else "tf"
        self.n_train = 0
        self._ema = None

    @property
    def progress(self) -> float:
        if self.kind == "nb":
            if not self.grid_axes:
                return 1.0 if self.done else 0.0
            return min(1.0, len(self.grid) / (len(self.grid_axes[0]) * len(self.grid_axes[1])))
        return min(1.0, self.steps[-1] / self.total_steps) if self.steps and self.total_steps else (1.0 if self.done else 0.0)

    @property
    def best_f1(self):
        if self.kind == "nb":
            return max(self.grid.values()) if self.grid else None
        return max((e["val_macro_f1"] for e in self.epochs), default=None)

    @property
    def elapsed(self) -> float:
        return (self.t_end or time.time()) - self.t0


class _Panel(QWidget):
    """Common look: rounded dark card with a small caption."""
    title = ""

    def __init__(self, dash):
        super().__init__()
        self.dash = dash
        self.setAttribute(Qt.WA_OpaquePaintEvent, False)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(EDGE, 1))
        p.setBrush(PANEL)
        p.drawRoundedRect(r, 12, 12)
        f = QFont(self.font())
        f.setPointSizeF(8.5)
        f.setBold(True)
        f.setLetterSpacing(QFont.AbsoluteSpacing, 1.2)
        p.setFont(f)
        p.setPen(MUTED)
        p.drawText(QRectF(16, 10, r.width() - 32, 16), Qt.AlignLeft | Qt.AlignVCenter, self.title.upper())
        self.draw(p, QRectF(16, 32, r.width() - 32, r.height() - 44))
        p.end()

    def draw(self, p: QPainter, r: QRectF):
        pass

    def idle_text(self, p, r, msg="Waiting for training…"):
        p.setPen(MUTED)
        p.drawText(r, Qt.AlignCenter, msg)


# ------------------------------------------------------------------
class _Pulse(QWidget):
    """Neural-network banner: pulses travel along edges; their rate
    follows the real training throughput."""

    def __init__(self, dash):
        super().__init__()
        self.dash = dash
        self.setFixedHeight(84)
        rnd = random.Random(7)
        self.layers = [4, 6, 7, 6, 3]
        self.nodes = []   # (layer, idx, jitter)
        for li, n in enumerate(self.layers):
            for k in range(n):
                self.nodes.append((li, k, rnd.uniform(-0.15, 0.15)))
        self.edges = []
        for i, a in enumerate(self.nodes):
            for j, b in enumerate(self.nodes):
                if b[0] == a[0] + 1 and rnd.random() < 0.45:
                    self.edges.append((i, j))
        self.pulses = []  # [edge_index, t]
        self.glow = [0.0] * len(self.nodes)
        self._rnd = rnd

    def _pos(self, node, w, h):
        li, k, jit = node
        n = self.layers[li]
        x = 40 + li * (w - 80) / (len(self.layers) - 1)
        y = h * (0.5 + ((k + 0.5) / n - 0.5) * 0.82 + jit * 0.2)
        return QPointF(x, y)

    def tick(self, active: bool, rate: float):
        spawn = (0.15 + min(rate, 60) / 60 * 1.3) if active else 0.03
        if self._rnd.random() < spawn:
            self.pulses.append([self._rnd.randrange(len(self.edges)), 0.0])
        speed = 0.035 + (min(rate, 60) / 60) * 0.05 if active else 0.02
        keep = []
        for pl in self.pulses:
            pl[1] += speed
            if pl[1] >= 1.0:
                self.glow[self.edges[pl[0]][1]] = 1.0
            else:
                keep.append(pl)
        self.pulses = keep[:80]
        self.glow = [g * 0.9 for g in self.glow]

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        g = QLinearGradient(0, 0, w, 0)
        g.setColorAt(0, QColor("#0d1530"))
        g.setColorAt(1, QColor("#101c40"))
        p.setPen(QPen(EDGE, 1))
        p.setBrush(g)
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 12, 12)
        run = self.dash.run
        c = run.color if run else QColor("#4f8cff")
        pts = [self._pos(n, w, h) for n in self.nodes]
        p.setPen(QPen(_alpha(c, 38), 1))
        for a, b in self.edges:
            p.drawLine(pts[a], pts[b])
        for e, t in self.pulses:
            a, b = self.edges[e]
            pt = pts[a] + (pts[b] - pts[a]) * t
            rg = QRadialGradient(pt, 9)
            rg.setColorAt(0, _alpha(c, 230))
            rg.setColorAt(1, _alpha(c, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(rg)
            p.drawEllipse(pt, 9, 9)
        for i, pt in enumerate(pts):
            gl = self.glow[i]
            if gl > 0.05:
                rg = QRadialGradient(pt, 14)
                rg.setColorAt(0, _alpha(c, int(200 * gl)))
                rg.setColorAt(1, _alpha(c, 0))
                p.setBrush(rg)
                p.setPen(Qt.NoPen)
                p.drawEllipse(pt, 14, 14)
            p.setBrush(_alpha(c, 120 + int(135 * gl)))
            p.setPen(QPen(_alpha(c, 200), 1))
            p.drawEllipse(pt, 3.2, 3.2)
        p.end()


# ------------------------------------------------------------------
class _LossPanel(_Panel):
    title = "Training loss"

    def __init__(self, dash):
        super().__init__(dash)
        self._ymax = 1.2
        self.setMinimumHeight(250)

    def draw(self, p, r):
        run = self.dash.run
        if run is None or run.kind == "nb":
            self.idle_text(p, r, "Naive Bayes has no gradient loss — see the search grid →" if run else "Waiting for training…")
            return
        if not run.steps:
            self.idle_text(p, r, "Starting…")
            return
        left, bottom = 44, 22
        plot = QRectF(r.left() + left, r.top() + 34, r.width() - left - 8, r.height() - 34 - bottom)
        ymax_t = max(run.ema) * 1.25 if run.ema else 1.2
        ymax_t = max(ymax_t, max(run.loss[-400:]) * 0.9 if run.loss else 0, 0.3)
        self._ymax += (ymax_t - self._ymax) * 0.12
        ymax = self._ymax
        tot = max(run.total_steps, 1)

        def X(s):
            return plot.left() + plot.width() * s / tot

        def Y(v):
            return plot.bottom() - plot.height() * min(max(v, 0) / ymax, 1.0)

        # grid + axis labels
        p.setPen(QPen(_alpha(EDGE, 200), 1))
        small = QFont(self.font()); small.setPointSizeF(7.5)
        p.setFont(small)
        for k in range(5):
            v = ymax * k / 4
            y = Y(v)
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(MUTED)
            p.drawText(QRectF(r.left(), y - 8, left - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.2f}")
            p.setPen(QPen(_alpha(EDGE, 200), 1))
        # epoch boundaries
        for i, s in enumerate(run.epoch_marks):
            p.setPen(QPen(_alpha(MUTED, 90), 1, Qt.DashLine))
            p.drawLine(QPointF(X(s), plot.top()), QPointF(X(s), plot.bottom()))
            p.setPen(MUTED)
            p.drawText(QRectF(X(s) - 20, plot.bottom() + 3, 40, 14), Qt.AlignCenter, f"epoch {i + 1}")

        stride = max(1, len(run.steps) // 900)
        raw = [QPointF(X(s), Y(v)) for s, v in zip(run.steps[::stride], run.loss[::stride])]
        smooth = [QPointF(X(s), Y(v)) for s, v in zip(run.steps[::stride], run.ema[::stride])]
        if len(raw) > 1:
            path = QPainterPath(raw[0])
            for q in raw[1:]:
                path.lineTo(q)
            p.setPen(QPen(_alpha(run.color, 55), 1))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        if len(smooth) > 1:
            path = QPainterPath(smooth[0])
            for q in smooth[1:]:
                path.lineTo(q)
            fill = QPainterPath(path)
            fill.lineTo(smooth[-1].x(), plot.bottom())
            fill.lineTo(smooth[0].x(), plot.bottom())
            fill.closeSubpath()
            gr = QLinearGradient(0, plot.top(), 0, plot.bottom())
            gr.setColorAt(0, _alpha(run.color, 110))
            gr.setColorAt(1, _alpha(run.color, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(gr)
            p.drawPath(fill)
            p.setBrush(Qt.NoBrush)
            for wd, al in ((11, 22), (6, 45), (2.6, 255)):
                p.setPen(QPen(_alpha(run.color, al), wd, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPath(path)
            head = smooth[-1]
            pulse = 5 + 2.5 * math.sin(self.dash.phase * 3)
            rg = QRadialGradient(head, pulse * 3)
            rg.setColorAt(0, _alpha(run.color, 200))
            rg.setColorAt(1, _alpha(run.color, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(rg)
            p.drawEllipse(head, pulse * 3, pulse * 3)
            p.setBrush(QColor("white"))
            p.drawEllipse(head, 3.2, 3.2)

        big = QFont(self.font()); big.setPointSizeF(19); big.setBold(True)
        p.setFont(big)
        p.setPen(TEXT)
        cur = run.ema[-1]
        p.drawText(QRectF(r.left(), r.top() - 4, 140, 34), Qt.AlignLeft | Qt.AlignVCenter, f"{cur:.4f}")
        p.setFont(small)
        p.setPen(MUTED)
        if len(run.ema) > 30:
            first = run.ema[min(5, len(run.ema) - 1)]
            drop = (1 - cur / first) * 100 if first else 0
            p.setPen(GOOD if drop > 0 else WARN)
            p.drawText(QRectF(r.left() + 120, r.top() - 4, 220, 34), Qt.AlignLeft | Qt.AlignVCenter,
                       f"{'▼' if drop > 0 else '▲'} {abs(drop):.0f}% since start")


class _Ring(QWidget):
    def __init__(self, dash):
        super().__init__()
        self.dash = dash
        self._p = 0.0
        self.setMinimumSize(190, 190)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(QPen(EDGE, 1))
        p.setBrush(PANEL)
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 12, 12)
        run = self.dash.run
        target = run.progress if run else 0.0
        self._p += (target - self._p) * 0.15
        side = min(w, h) - 44
        rect = QRectF((w - side) / 2, 14, side, side)
        c = run.color if run else QColor("#4f8cff")
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(_alpha(EDGE, 255), 12, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 0, 360 * 16)
        for wd, al in ((18, 25), (14, 50), (10, 255)):
            p.setPen(QPen(_alpha(c, al), wd, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, 90 * 16, int(-self._p * 360 * 16))
        p.setPen(TEXT)
        f = QFont(self.font()); f.setPointSizeF(24); f.setBold(True)
        p.setFont(f)
        p.drawText(rect, Qt.AlignCenter, f"{self._p * 100:.0f}%")
        f.setPointSizeF(8.5); f.setBold(False)
        p.setFont(f)
        p.setPen(MUTED)
        if run:
            if run.done:
                sub = f"done in {_fmt_secs(run.elapsed)}"
            elif run.progress > 0.02:
                sub = f"~{_fmt_secs(run.elapsed / run.progress - run.elapsed)} left"
            else:
                sub = "starting…"
        else:
            sub = "idle"
        p.drawText(QRectF(0, rect.bottom() - 4, w, 22), Qt.AlignCenter, sub)
        p.end()


class _Sparks(_Panel):
    """Learning-rate schedule + gradient norm, side by side."""
    title = "Optimizer"

    def draw(self, p, r):
        run = self.dash.run
        if run is None or run.kind == "nb" or not run.lr:
            self.idle_text(p, r, "—")
            return
        half = r.width() / 2 - 8
        for k, (label_, data, col) in enumerate((("learning rate", run.lr, QColor("#f5a524")),
                                                  ("gradient norm", run.gn, QColor("#22d3ee")))):
            box = QRectF(r.left() + k * (half + 16), r.top() + 14, half, r.height() - 14)
            small = QFont(self.font()); small.setPointSizeF(7.5)
            p.setFont(small)
            p.setPen(MUTED)
            p.drawText(QRectF(box.left(), r.top() - 2, half, 14), Qt.AlignLeft, label_)
            stride = max(1, len(data) // 300)
            d = data[::stride]
            lo, hi = min(d), max(d)
            span = (hi - lo) or 1.0
            tot = max(run.total_steps, 1)
            pts = [QPointF(box.left() + box.width() * s / tot, box.bottom() - box.height() * (v - lo) / span)
                   for s, v in zip(run.steps[::stride], d)]
            if len(pts) > 1:
                path = QPainterPath(pts[0])
                for q in pts[1:]:
                    path.lineTo(q)
                for wd, al in ((6, 30), (2, 255)):
                    p.setPen(QPen(_alpha(col, al), wd, Qt.SolidLine, Qt.RoundCap))
                    p.drawPath(path)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("white"))
                p.drawEllipse(pts[-1], 3, 3)
            p.setPen(TEXT)
            p.drawText(QRectF(box.left(), box.top(), half, 14), Qt.AlignRight,
                       f"{data[-1]:.2e}" if k == 0 else f"{data[-1]:.2f}")


class _StatRow(_Panel):
    title = "Live telemetry"

    def draw(self, p, r):
        run = self.dash.run
        items = []
        if run:
            sps = run.sps
            items = [
                ("Throughput", f"{sps:,.0f}/s" if run.kind == "tf" else "—", "samples"),
                ("GPU memory", (f"{run.gpu_mb / 1024:.1f} GB" if run.gpu_mb >= 1024 else f"{run.gpu_mb:.0f} MB") if run.gpu_mb else "CPU", "allocated"),
                ("Best val F1", f"{run.best_f1:.3f}" if run.best_f1 is not None else "—", "macro"),
                ("Elapsed", _fmt_secs(run.elapsed), f"{run.n_train:,} train rows" if run.n_train else ""),
            ]
        if not items:
            self.idle_text(p, r)
            return
        cw = r.width() / len(items)
        for i, (t, v, s) in enumerate(items):
            x = r.left() + i * cw
            f = QFont(self.font()); f.setPointSizeF(7.5)
            p.setFont(f); p.setPen(MUTED)
            p.drawText(QRectF(x, r.top(), cw, 14), Qt.AlignLeft, t)
            f.setPointSizeF(13); f.setBold(True)
            p.setFont(f); p.setPen(TEXT)
            p.drawText(QRectF(x, r.top() + 14, cw - 6, 28), Qt.AlignLeft | Qt.AlignVCenter, v)
            f.setPointSizeF(7.5); f.setBold(False)
            p.setFont(f); p.setPen(MUTED)
            p.drawText(QRectF(x, r.top() + 40, cw, 14), Qt.AlignLeft, s)


class _EpochPanel(_Panel):
    title = "Validation per epoch"

    def __init__(self, dash):
        super().__init__(dash)
        self._h = {}

    def draw(self, p, r):
        run = self.dash.run
        if run is None or run.kind == "nb" or not run.epochs:
            self.idle_text(p, r, "Bars appear after the first epoch" if run and run.kind == "tf" else "—")
            return
        n = max(run.epochs_total, len(run.epochs))
        gw = r.width() / n
        base = r.bottom() - 20
        top = r.top() + 8
        hgt = base - top
        best = max(range(len(run.epochs)), key=lambda i: run.epochs[i]["val_macro_f1"])
        small = QFont(self.font()); small.setPointSizeF(7.5)
        p.setFont(small)
        for k in range(n):
            x = r.left() + k * gw
            p.setPen(MUTED)
            p.drawText(QRectF(x, base + 3, gw, 14), Qt.AlignCenter, f"epoch {k + 1}")
            if k >= len(run.epochs):
                continue
            e = run.epochs[k]
            for j, (key, col) in enumerate((("val_acc", QColor("#7c9cff")), ("val_macro_f1", run.color))):
                tgt = e[key]
                cur = self._h.get((run.name, k, key), 0.0)
                cur += (tgt - cur) * 0.14
                self._h[(run.name, k, key)] = cur
                bw = gw * 0.28
                gap = bw * 0.1
                bx = x + gw / 2 - (2 * bw + gap) / 2 + j * (bw + gap)
                bh = hgt * cur
                rect = QRectF(bx, base - bh, bw, bh)
                gr = QLinearGradient(0, rect.top(), 0, rect.bottom())
                gr.setColorAt(0, col)
                gr.setColorAt(1, _alpha(col, 60))
                p.setPen(Qt.NoPen)
                p.setBrush(gr)
                p.drawRoundedRect(rect, 4, 4)
                p.setPen(TEXT)
                p.drawText(QRectF(bx - 10, rect.top() - 14, bw + 20, 13), Qt.AlignCenter, f"{tgt:.3f}")
            if k == best:
                p.setPen(WARN)
                p.drawText(QRectF(x, r.top() - 6, gw, 12), Qt.AlignCenter, "★ best")
        # legend
        p.setPen(MUTED)
        p.drawText(QRectF(r.right() - 120, r.top() - 8, 120, 12), Qt.AlignRight, "accuracy · macro-F1")


class _ConfusionPanel(_Panel):
    title = "Confusion (validation)"

    def __init__(self, dash):
        super().__init__(dash)
        self._cells = None

    def draw(self, p, r):
        run = self.dash.run
        if run is None or run.kind == "nb" or not run.confusion:
            self.idle_text(p, r, "Morphs after every epoch" if run and run.kind == "tf" else "—")
            self._cells = None
            return
        cm = run.confusion
        n = len(cm)
        rows = [[v / max(sum(row), 1) for v in row] for row in cm]
        if self._cells is None or len(self._cells) != n:
            self._cells = [[0.0] * n for _ in range(n)]
        side = min(r.width() - 70, r.height() - 28)
        cs = side / n
        ox, oy = r.left() + 62, r.top() + 14
        small = QFont(self.font()); small.setPointSizeF(7.5)
        p.setFont(small)
        for i in range(n):
            for j in range(n):
                self._cells[i][j] += (rows[i][j] - self._cells[i][j]) * 0.15
                v = self._cells[i][j]
                diag = i == j
                base = GOOD if diag else QColor("#ef5b6b")
                rect = QRectF(ox + j * cs + 2, oy + i * cs + 2, cs - 4, cs - 4)
                p.setPen(Qt.NoPen)
                p.setBrush(_alpha(base, int(25 + 215 * min(v / (0.9 if diag else 0.5), 1.0))))
                p.drawRoundedRect(rect, 6, 6)
                p.setPen(TEXT)
                p.drawText(rect, Qt.AlignCenter, f"{v * 100:.0f}%")
        lab = [s[:3].upper() for s in run.labels] if run.labels else [str(i) for i in range(n)]
        p.setPen(MUTED)
        p.drawText(QRectF(r.left(), r.top() - 6, 60, 12), Qt.AlignRight, "true ↓  pred →")
        for i in range(n):
            p.drawText(QRectF(r.left(), oy + i * cs, 58, cs), Qt.AlignRight | Qt.AlignVCenter, lab[i])
            p.drawText(QRectF(ox + i * cs, oy + n * cs + 1, cs, 12), Qt.AlignCenter, lab[i])


class _GridPanel(_Panel):
    """Naive Bayes hyper-parameter search, filled cell by cell."""
    title = "Naive Bayes search · val F1"

    def __init__(self, dash):
        super().__init__(dash)
        self._a = {}

    def draw(self, p, r):
        run = self.dash.run
        if run is None or run.kind != "nb" or not run.grid_axes:
            self.idle_text(p, r, "Shown while Naive Bayes trains" if run is None or run.kind != "nb" else "Searching…")
            return
        ngrams, alphas = run.grid_axes
        lo = min(run.grid.values(), default=0.0)
        hi = max(run.grid.values(), default=1.0)
        span = (hi - lo) or 1.0
        lw = 62
        cw = (r.width() - lw) / len(alphas)
        ch = min((r.height() - 20) / len(ngrams), 46)
        small = QFont(self.font()); small.setPointSizeF(7.5)
        p.setFont(small)
        for j, a in enumerate(alphas):
            p.setPen(MUTED)
            p.drawText(QRectF(r.left() + lw + j * cw, r.top(), cw, 14), Qt.AlignCenter, f"α={a}")
        for i, ng in enumerate(ngrams):
            y = r.top() + 18 + i * ch
            p.setPen(MUTED)
            p.drawText(QRectF(r.left(), y, lw - 6, ch), Qt.AlignRight | Qt.AlignVCenter, f"{ng[0]}–{ng[1]}-gram")
            for j, a in enumerate(alphas):
                key = (tuple(ng), a)
                rect = QRectF(r.left() + lw + j * cw + 2, y + 2, cw - 4, ch - 4)
                if key not in run.grid:
                    p.setPen(QPen(_alpha(EDGE, 255), 1, Qt.DashLine))
                    p.setBrush(Qt.NoBrush)
                    p.drawRoundedRect(rect, 6, 6)
                    continue
                v = run.grid[key]
                t = self._a.get((i, j), 0.0)
                t += (1 - t) * 0.2
                self._a[(i, j)] = t
                heat = (v - lo) / span
                col = QColor.fromHsvF(0.58 - 0.22 * heat, 0.7, 0.95)
                p.setPen(Qt.NoPen)
                p.setBrush(_alpha(col, int(70 + 170 * t * (0.4 + 0.6 * heat))))
                p.drawRoundedRect(rect, 6, 6)
                best = run.grid_best and key == (tuple(run.grid_best[0]), run.grid_best[1])
                if best:
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(QColor("white"), 2))
                    p.drawRoundedRect(rect, 6, 6)
                p.setPen(TEXT)
                p.drawText(rect, Qt.AlignCenter, f"{v:.3f}" + (" ★" if best else ""))


# ------------------------------------------------------------------
class TrainingDashboard(QWidget):
    event_fed = Signal(str, dict)

    def __init__(self, big: bool = False):
        super().__init__()
        self.runs = {}
        self.run = None
        self._pinned = False
        self.phase = 0.0
        self._history = []
        self.setStyleSheet("background: transparent;")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        head = QHBoxLayout()
        self.title = QLabel("Live training dashboard")
        self.title.hide()
        self.title.setStyleSheet("font-size: 15px; font-weight: 800;")
        head.addWidget(self.title)
        head.addStretch()
        self.chips = {}
        for m in MODELS:
            b = QPushButton(m)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, name=m: self.select(name))
            b.setStyleSheet(
                "QPushButton{background:#111a35;color:#9aa6d1;border:1px solid #1f2c55;border-radius:12px;"
                "padding:4px 12px;font-weight:700;}"
                f"QPushButton:checked{{background:{theme.MODEL_COLORS[m]};color:white;border-color:{theme.MODEL_COLORS[m]};}}"
                "QPushButton:disabled{color:#47527a;}")
            b.setEnabled(False)
            self.chips[m] = b
            head.addWidget(b)
        outer.addLayout(head)

        self.pulse = _Pulse(self)
        outer.addWidget(self.pulse)

        mid = QHBoxLayout()
        mid.setSpacing(10)
        self.loss = _LossPanel(self)
        self.ring = _Ring(self)
        self.ring.setFixedWidth(210)
        mid.addWidget(self.loss, 1)
        mid.addWidget(self.ring)
        outer.addLayout(mid, 3)

        low = QHBoxLayout()
        low.setSpacing(10)
        self.stats = _StatRow(self)
        self.sparks = _Sparks(self)
        self.epoch_panel = _EpochPanel(self)
        self.conf = _ConfusionPanel(self)
        self.grid = _GridPanel(self)
        col1 = QVBoxLayout(); col1.setSpacing(10)
        col1.addWidget(self.stats, 1)
        col1.addWidget(self.sparks, 1)
        low.addLayout(col1, 3)
        low.addWidget(self.epoch_panel, 3)
        low.addWidget(self.conf, 2)
        low.addWidget(self.grid, 3)
        outer.addLayout(low, 3)
        self.setMinimumHeight(640 if not big else 700)

        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)

    # ---------------- data ----------------
    def reset(self):
        self.runs.clear()
        self.run = None
        self._pinned = False
        self._history.clear()
        for b in self.chips.values():
            b.setEnabled(False)
            b.setChecked(False)
            b.setText(b.text().split("  ")[0])
        self.repaint_all()

    def replay(self, events):
        for m, e in events:
            self._apply(m, e)

    def feed(self, model: str, ev: dict):
        if len(self._history) < 60000:
            self._history.append((model, ev))
        self._apply(model, ev)
        self.event_fed.emit(model, ev)

    def history(self):
        return list(self._history)

    def _apply(self, model: str, ev: dict):
        t = ev.get("type")
        if t == "start":
            r = _Run(model)
            r.n_train = ev.get("n_train", 0)
            self.runs[model] = r
            self.run = r
            self._pinned = False
            self.chips[model].setEnabled(True)
            self._mark_chips()
            if not self.timer.isActive():
                self.timer.start()
            return
        r = self.runs.get(model)
        if r is None:
            return
        now = time.time()
        if t == "step":
            r.total_steps = ev["total_steps"]
            r.epochs_total = ev["epochs"]
            r.steps.append(ev["step"])
            r.loss.append(ev["loss"])
            r._ema = ev["loss"] if r._ema is None else r._ema * 0.96 + ev["loss"] * 0.04
            r.ema.append(r._ema)
            r.lr.append(ev["lr"])
            r.gn.append(ev["grad_norm"])
            r.gpu_mb = ev.get("gpu_mb", 0.0)
            if r.last_t:
                dt = max(now - r.last_t, 1e-4)
                inst = ev.get("batch_size", 0) / dt
                r.sps = inst if r.sps == 0 else r.sps * 0.9 + inst * 0.1
            r.last_t = now
        elif t == "epoch":
            r.epochs.append({"val_acc": ev["val_acc"], "val_macro_f1": ev["val_macro_f1"],
                             "train_loss": ev["train_loss"]})
            r.confusion = ev["confusion"]
            r.labels = ev.get("labels", [])
            if r.steps:
                r.epoch_marks.append(r.steps[-1])
        elif t == "grid":
            r.grid_axes = ([tuple(n) for n in ev["ngrams"]], list(ev["alphas"]))
            r.grid[(tuple(ev["ngram"]), ev["alpha"])] = ev["f1"]
        elif t == "grid_done":
            r.grid_best = (tuple(ev["ngram"]), ev["alpha"])
        elif t == "done":
            r.done = True
            r.t_end = now
            self._mark_chips()

    def select(self, model: str):
        if model in self.runs:
            self.run = self.runs[model]
            self._pinned = True
            self._mark_chips()
            self.repaint_all()

    def _mark_chips(self):
        for m, b in self.chips.items():
            r = self.runs.get(m)
            b.setChecked(bool(r and r is self.run))
            if r:
                b.setText(f"{m}  {'✓' if r.done else '●'}")
                b.setMinimumWidth(b.fontMetrics().horizontalAdvance(b.text()) + 34)

    # ---------------- animation ----------------
    def _tick(self):
        self.phase += 0.033
        r = self.run
        active = bool(r and not r.done)
        rate = r.sps if r else 0.0
        if r and r.kind == "nb" and active:
            rate = 40
        self.pulse.tick(active, rate)
        if not self.isVisible():
            return
        self.repaint_all()
        if not any(not x.done for x in self.runs.values()) and self.phase % 1 < 0.05 and self.phase > 5:
            pass

    def stop(self):
        self.timer.stop()

    def repaint_all(self):
        for w in (self.pulse, self.loss, self.ring, self.stats, self.sparks,
                  self.epoch_panel, self.conf, self.grid):
            w.update()

    def showEvent(self, e):
        super().showEvent(e)
        if self.runs and not self.timer.isActive():
            self.timer.start()

    def hideEvent(self, e):
        super().hideEvent(e)


class ShowcaseWindow(QWidget):
    """Full-screen presentation view that mirrors the live run."""

    def __init__(self, source: TrainingDashboard):
        super().__init__()
        self.setWindowTitle("SentimentBench — live training")
        self.setStyleSheet("background:#0a0f1f; color:#e8edff;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 20, 28, 20)
        top = QHBoxLayout()
        t = QLabel("SentimentBench  ·  fine-tuning in real time")
        t.setStyleSheet("font-size: 22px; font-weight: 800;")
        hint = QLabel("Esc / F11 to exit")
        hint.setStyleSheet("color:#7d8ab5;")
        top.addWidget(t); top.addStretch(); top.addWidget(hint)
        lay.addLayout(top)
        self.dash = TrainingDashboard(big=True)
        self.dash.title.hide()
        lay.addWidget(self.dash, 1)
        self.dash.replay(source.history())
        self.dash._history = source.history()
        if source.run:
            self.dash.select(source.run.name)
            self.dash._pinned = False
        source.event_fed.connect(self._mirror)
        self._source = source
        self.dash.timer.start()

    def _mirror(self, model, ev):
        self.dash.feed(model, ev)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Escape, Qt.Key_F11):
            self.close()
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e):
        try:
            self._source.event_fed.disconnect(self._mirror)
        except (RuntimeError, TypeError):
            pass
        self.dash.stop()
        super().closeEvent(e)
