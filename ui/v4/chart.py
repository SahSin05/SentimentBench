"""ui/v4/chart.py - QPainter market chart: price / volume / sentiment panes.

Features (all of the v3 chart plus the sentiment pane):
  candles / line / area, SMA 20, SMA 50, Bollinger bands (20, 2.0), volume, sentiment pane
  (daily consensus bars + 5-day rolling line), news markers on the price pane,
  snapped dashed crosshair with axis tags and tooltip card, wheel zoom at the cursor,
  drag to pan, double-click to reset, Shift+drag measure, Save PNG, last-price axis tag.
The static scene is cached in a device-pixel-ratio pixmap; only the crosshair overlay is
painted per mouse move.
"""

import numpy as np
import pandas as pd
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from ui import theme
from ui.v4 import draw

_MIN_BARS = 8
AXIS_W = 58
AXIS_H = 20


def _human(v: float) -> str:
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(v) >= div:
            return f"{v / div:.2f}{unit}"
    return f"{v:,.0f}"


class ChartWidget(QWidget):
    bar_selected = Signal(int)
    view_changed = Signal()

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.opt = {"mode": "candle", "sma20": True, "sma50": True, "bb": True, "volume": True,
                    "sent": True, "news": True}
        self.df = None
        self.ticker = ""
        self._idx_utc = None
        self._news_raw, self._news_by_bar = [], {}
        self._sent_raw = []
        self._sent = None
        self.v0, self.v1 = 0.0, 1.0
        self._pan = None
        self._moved = False
        self._measure = None
        self._hover = None          # (bar, x, y)
        self.sel = -1
        self._scene = None
        self._scene_key = None
        self._geo = {}

    # ------------------------------------------------------------------ data API
    def set_data(self, df: pd.DataFrame, ticker: str):
        df = df.copy()
        idx = df.index
        if getattr(idx, "tz", None) is not None:
            self._idx_utc = idx.tz_convert("UTC")
            try:
                df.index = idx.tz_convert("America/New_York")
            except Exception:  # noqa: BLE001
                pass
        else:
            self._idx_utc = idx.tz_localize("UTC")
        self.df, self.ticker = df, ticker
        c = df["Close"].astype(float)
        self._c = c.values
        self._o, self._h, self._l = (df[k].astype(float).values for k in ("Open", "High", "Low"))
        self._v = df["Volume"].astype(float).values
        self.sma20 = c.rolling(20).mean().values
        self.sma50 = c.rolling(50).mean().values
        sd = c.rolling(20).std(ddof=0)
        self.bb_up = (c.rolling(20).mean() + 2 * sd).values
        self.bb_lo = (c.rolling(20).mean() - 2 * sd).values
        self._measure = None
        self.sel = -1
        self._map_news()
        self._map_sentiment()
        self.reset_view()

    def clear(self):
        self.df = None
        self._scene = None
        self.update()

    def set_news(self, items: list):
        self._news_raw = items or []
        self._map_news()
        self._dirty()

    def set_sentiment(self, timeline: list):
        """[(date, net in -1..1, n_headlines)]"""
        self._sent_raw = timeline or []
        self._map_sentiment()
        self._dirty()

    def set_option(self, key, value):
        self.opt[key] = value
        self._dirty()

    def reset_view(self):
        n = len(self.df) if self.df is not None else 1
        self.v0, self.v1 = 0.0, n + 1.5
        self._measure = None
        self._dirty()
        self.view_changed.emit()

    def export_png(self, path: str):
        self.grab().save(path)

    def period_stats(self) -> dict:
        if self.df is None or self.df.empty:
            return {}
        c = pd.Series(self._c)
        rets = c.pct_change().dropna()
        return {"high": float(self._h.max()), "low": float(self._l.min()),
                "ret": float(c.iloc[-1] / self._o[0] - 1) * 100 if self._o[0] else 0.0,
                "avg_vol": float(self._v.mean()), "vol": float(rets.std() * 100) if len(rets) > 1 else 0.0,
                "bars": len(self.df)}

    def news_for_bar(self, i):
        return list(self._news_by_bar.get(i, []))

    def bar_label(self, i) -> str:
        return self._fmt_dt(self.df.index[i], long=True) if self.df is not None and 0 <= i < len(self.df) else ""

    def last_bar(self) -> int:
        return len(self.df) - 1 if self.df is not None else -1

    # ------------------------------------------------------------------ mapping
    def _map_news(self):
        self._news_by_bar = {}
        if self.df is None or self._idx_utc is None or not self._news_raw or len(self.df) < 2:
            return
        idx = self._idx_utc
        spacing = pd.Series(idx).diff().median()
        horizon = max(spacing * 3, pd.Timedelta(days=1))
        for item in self._news_raw:
            t = pd.to_datetime(item.get("time"), utc=True, errors="coerce")
            if pd.isna(t):
                continue
            pos = int(idx.searchsorted(t, side="right")) - 1
            if pos < 0 or (pos == len(idx) - 1 and t - idx[-1] > horizon):
                continue
            self._news_by_bar.setdefault(pos, []).append(item)

    def _map_sentiment(self):
        self._sent = None
        if self.df is None or not self._sent_raw:
            return
        days = {}
        for d, net, n in self._sent_raw:
            days[pd.Timestamp(d).date()] = (float(net), int(n))
        idx = self.df.index
        vals = np.full(len(idx), np.nan)
        for i, ts in enumerate(idx):
            hit = days.get(ts.date())
            if hit:
                vals[i] = hit[0]
        s = pd.Series(vals)
        roll = s.rolling(5, min_periods=1).mean()
        roll[s.isna() & s.shift(1).isna()] = np.nan if False else roll[s.isna() & s.shift(1).isna()]
        self._sent = (vals, roll.values)

    # ------------------------------------------------------------------ geometry
    def _dirty(self):
        self._scene_key = None
        self.update()

    def _panes(self):
        W, H = self.width(), self.height()
        top, bottom = 6, AXIS_H
        have = [("price", 1.0)]
        if self.opt["volume"]:
            have.append(("volume", 0.22))
        if self.opt["sent"]:
            have.append(("sent", 0.42))
        tot = sum(w for _, w in have)
        avail = H - top - bottom - 6 * (len(have) - 1)
        panes, y = {}, top
        scale = (0.60 / 1.0) if len(have) == 3 else (0.72 if len(have) == 2 else 1.0)
        # price gets a fixed share, the rest split by weight
        price_h = avail * (scale if len(have) > 1 else 1.0)
        rest = avail - price_h
        rest_w = sum(w for n, w in have if n != "price") or 1
        for name, w in have:
            h = price_h if name == "price" else rest * w / rest_w
            panes[name] = QRectF(0, y, W - AXIS_W, max(h, 20))
            y += h + 6
        return panes

    def _x(self, i, plot_w):
        return (i + 0.5 - self.v0) / (self.v1 - self.v0) * plot_w

    def _bar_at(self, x, plot_w):
        i = int(np.floor(self.v0 + x / plot_w * (self.v1 - self.v0)))
        return i if self.df is not None and 0 <= i < len(self.df) else -1

    def _visible(self):
        n = len(self.df)
        a = max(0, int(np.floor(self.v0)) - 1)
        b = min(n, int(np.ceil(self.v1)) + 1)
        return a, b

    # ------------------------------------------------------------------ interaction
    def resizeEvent(self, e):
        self._dirty()

    def wheelEvent(self, e):
        if self.df is None:
            return
        pw = self.width() - AXIS_W
        fx = min(max(e.position().x() / pw, 0), 1)
        span = self.v1 - self.v0
        k = 0.85 if e.angleDelta().y() > 0 else 1 / 0.85
        new = min(max(span * k, min(_MIN_BARS, len(self.df))), len(self.df) * 1.6 + 4)
        anchor = self.v0 + fx * span
        self.v0 = anchor - fx * new
        self.v1 = self.v0 + new
        self._clamp()
        self._dirty()
        self.view_changed.emit()

    def _clamp(self):
        n, span = len(self.df), self.v1 - self.v0
        lo, hi = -span * 0.3, n + span * 0.3
        if self.v0 < lo:
            self.v0, self.v1 = lo, lo + span
        if self.v1 > hi:
            self.v0, self.v1 = hi - span, hi

    def mousePressEvent(self, e):
        if self.df is None or e.button() != Qt.LeftButton:
            return
        self.setFocus()
        pw = self.width() - AXIS_W
        self._moved = False
        if e.modifiers() & Qt.ShiftModifier:
            i = self._bar_at(e.position().x(), pw)
            if i >= 0:
                self._measure = [i, i]
                self.update()
            return
        self._measure = None
        self._pan = (e.position().x(), self.v0, self.v1)
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.df is None:
            return
        pw = self.width() - AXIS_W
        x, y = e.position().x(), e.position().y()
        if self._pan is not None:
            dx = x - self._pan[0]
            if abs(dx) > 3:
                self._moved = True
            shift = -dx / pw * (self._pan[2] - self._pan[1])
            self.v0, self.v1 = self._pan[1] + shift, self._pan[2] + shift
            self._clamp()
            self._dirty()
            return
        if self._measure is not None and e.buttons() & Qt.LeftButton:
            i = self._bar_at(x, pw)
            if i >= 0:
                self._measure[1] = i
                self.update()
            return
        i = self._bar_at(x, pw) if x < pw else -1
        self._hover = (i, x, y) if i >= 0 else None
        self.update()

    def mouseReleaseEvent(self, e):
        if self._pan is not None:
            if not self._moved:
                i = self._bar_at(e.position().x(), self.width() - AXIS_W)
                if i >= 0:
                    self.sel = i
                    self.bar_selected.emit(i)
                    self.update()
            self._pan = None
            self.setCursor(Qt.ArrowCursor)
            self.view_changed.emit()

    def mouseDoubleClickEvent(self, e):
        self.reset_view()

    def leaveEvent(self, e):
        self._hover = None
        self.update()

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _):
        p = QPainter(self)
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), dpr, round(self.v0, 4), round(self.v1, 4), theme.current(),
               tuple(sorted(self.opt.items())), id(self.df), self.sel)
        if self._scene is None or key != self._scene_key:
            pm = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
            pm.setDevicePixelRatio(dpr)
            pm.fill(theme.qc("panel"))
            sp = QPainter(pm)
            sp.setRenderHint(QPainter.Antialiasing)
            if self.df is not None and len(self.df) > 0:
                self._paint_scene(sp)
            sp.end()
            self._scene, self._scene_key = pm, key
        p.drawPixmap(0, 0, self._scene)
        if self.df is not None and len(self.df) > 0:
            p.setRenderHint(QPainter.Antialiasing)
            self._paint_overlay(p)
        p.end()

    def _price_range(self, a, b):
        lo = float(np.nanmin(self._l[a:b]))
        hi = float(np.nanmax(self._h[a:b]))
        if self.opt["bb"]:
            lo = min(lo, float(np.nanmin(np.where(np.isnan(self.bb_lo[a:b]), lo, self.bb_lo[a:b]))))
            hi = max(hi, float(np.nanmax(np.where(np.isnan(self.bb_up[a:b]), hi, self.bb_up[a:b]))))
        pad = (hi - lo) * 0.06 or max(hi * 0.01, 0.01)
        return lo - pad, hi + pad

    def _paint_scene(self, p: QPainter):
        panes = self._panes()
        a, b = self._visible()
        if b <= a:
            return
        pw = self.width() - AXIS_W
        self._geo = {"panes": panes, "pw": pw}
        pos, neg = theme.qc("pos"), theme.qc("neg")
        grid = QPen(theme.qc("hair"), 1)
        small = theme.ui_font(10)
        mono = theme.mono_font(10.5)

        # ---- price
        pr = panes["price"]
        lo, hi = self._price_range(a, b)
        self._geo["price_range"] = (lo, hi)

        def Y(v):
            return pr.bottom() - (v - lo) / (hi - lo) * pr.height()

        p.save()
        for t in draw.nice_ticks(lo, hi, max(3, int(pr.height() // 56))):
            y = round(Y(t)) + 0.5
            p.setPen(grid)
            p.drawLine(QPointF(0, y), QPointF(pw, y))
            draw.text(p, QRectF(pw + 6, y - 8, AXIS_W - 6, 16), f"{t:,.2f}", mono, theme.c("text_faint"))
        p.restore()
        # vertical date grid + axis labels (use the bottom-most pane for labels)
        last_pane = list(panes.values())[-1]
        self._date_axis(p, panes, pw, last_pane)

        p.save()
        p.setClipRect(QRectF(0, pr.top(), pw, pr.height()))
        if self.opt["bb"]:
            up, lw = self.bb_up, self.bb_lo
            pts_u = [(i, up[i]) for i in range(a, b) if not np.isnan(up[i])]
            pts_l = [(i, lw[i]) for i in range(a, b) if not np.isnan(lw[i])]
            if len(pts_u) > 1:
                poly = QPolygonF([QPointF(self._x(i, pw), Y(v)) for i, v in pts_u] +
                                 [QPointF(self._x(i, pw), Y(v)) for i, v in reversed(pts_l)])
                p.setPen(Qt.NoPen)
                p.setBrush(theme.tint(theme.c("accent"), 0.09))
                p.drawPolygon(poly)
                for pts in (pts_u, pts_l):
                    p.setPen(QPen(theme.tint(theme.c("accent"), 0.45), 1))
                    p.setBrush(Qt.NoBrush)
                    p.drawPolyline(QPolygonF([QPointF(self._x(i, pw), Y(v)) for i, v in pts]))
        bw = pw / (self.v1 - self.v0)
        cw = max(1.0, min(bw * 0.64, 14.0))
        mode = self.opt["mode"]
        if mode == "candle":
            for i in range(a, b):
                x = self._x(i, pw)
                up_ = self._c[i] >= self._o[i]
                col = pos if up_ else neg
                p.setPen(QPen(col, 1))
                p.drawLine(QPointF(x, Y(self._h[i])), QPointF(x, Y(self._l[i])))
                y1, y2 = Y(self._o[i]), Y(self._c[i])
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawRect(QRectF(x - cw / 2, min(y1, y2), cw, max(abs(y2 - y1), 1.0)))
        else:
            path = QPainterPath()
            for k, i in enumerate(range(a, b)):
                pt = QPointF(self._x(i, pw), Y(self._c[i]))
                path.moveTo(pt) if k == 0 else path.lineTo(pt)
            if mode == "area":
                fill = QPainterPath(path)
                fill.lineTo(QPointF(self._x(b - 1, pw), pr.bottom()))
                fill.lineTo(QPointF(self._x(a, pw), pr.bottom()))
                fill.closeSubpath()
                p.setPen(Qt.NoPen)
                p.setBrush(theme.tint(theme.c("accent"), 0.14))
                p.drawPath(fill)
            p.setPen(QPen(theme.qc("accent"), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        for key, arr, col in (("sma20", self.sma20, theme.c("warn")), ("sma50", self.sma50, theme.c("bert"))):
            if self.opt[key]:
                pts = [QPointF(self._x(i, pw), Y(arr[i])) for i in range(a, b) if not np.isnan(arr[i])]
                if len(pts) > 1:
                    p.setPen(QPen(QColor(col), 1.3))
                    p.setBrush(Qt.NoBrush)
                    p.drawPolyline(QPolygonF(pts))
        if self.opt["news"]:
            for i, items in self._news_by_bar.items():
                if not a <= i < b:
                    continue
                net = float(np.mean([it["net"] for it in items]))
                lab = "positive" if net > 0.2 else ("negative" if net < -0.2 else "neutral")
                x, y = self._x(i, pw), Y(self._l[i]) + 11
                p.setPen(QPen(theme.qc("panel"), 1.6))
                draw.glyph(p, x, y, lab, 9)
                p.setPen(QPen(theme.qc("panel"), 1.2))
                p.setBrush(Qt.NoBrush)
        p.restore()
        # last price tag + dashed line
        lastp = float(self._c[-1])
        if lo <= lastp <= hi:
            col = theme.qc("pos" if self._c[-1] >= self._o[-1] else "neg")
            y = Y(lastp)
            p.setPen(QPen(theme.tint(col.name(), 0.5), 1, Qt.DashLine))
            p.drawLine(QPointF(0, y), QPointF(pw, y))
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(pw + 2, y - 9, AXIS_W - 4, 18), 3, 3)
            draw.text(p, QRectF(pw + 2, y - 9, AXIS_W - 4, 18), f"{lastp:,.2f}", theme.mono_font(10.5, True),
                      theme.c("on_accent"), draw.CENTER)
        # legend inside the chart
        self._legend(p, pr)

        # ---- volume
        if "volume" in panes:
            vr = panes["volume"]
            vmax = float(np.nanmax(self._v[a:b])) or 1.0
            p.save()
            p.setClipRect(QRectF(0, vr.top(), pw, vr.height()))
            p.setPen(grid)
            p.drawLine(QPointF(0, round(vr.top()) + 0.5), QPointF(pw, round(vr.top()) + 0.5))
            for i in range(a, b):
                h = vr.height() * 0.92 * self._v[i] / vmax
                col = QColor(pos if self._c[i] >= self._o[i] else neg)
                col.setAlphaF(0.5)
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawRect(QRectF(self._x(i, pw) - cw / 2, vr.bottom() - h, cw, h))
            p.restore()
            draw.text(p, QRectF(6, vr.top() + 2, 90, 14), "VOLUME", theme.title_font(9), theme.c("text_faint"))
            draw.text(p, QRectF(pw + 6, vr.top() + 1, AXIS_W - 6, 16), _human(vmax), mono, theme.c("text_faint"))

        # ---- sentiment
        if "sent" in panes:
            sr = panes["sent"]
            mid = sr.center().y()
            p.setPen(grid)
            p.drawLine(QPointF(0, round(sr.top()) + 0.5), QPointF(pw, round(sr.top()) + 0.5))
            draw.text(p, QRectF(6, sr.top() + 2, 120, 14), "SENTIMENT", theme.title_font(9), theme.c("text_faint"))
            if self._sent is None:
                draw.text(p, sr, "no headline sentiment for this range", small, theme.c("text_faint"), draw.CENTER)
            else:
                vals, roll = self._sent
                amp = max(0.5, float(np.nanmax(np.abs(vals[a:b]))) if np.isfinite(vals[a:b]).any() else 0.5)
                half = sr.height() / 2 - 6
                p.setPen(QPen(theme.qc("text_faint"), 1, Qt.DashLine))
                p.drawLine(QPointF(0, mid), QPointF(pw, mid))
                for i in range(a, b):
                    v = vals[i]
                    if np.isnan(v):
                        continue
                    h = half * v / amp
                    col = QColor(pos if v >= 0 else neg)
                    col.setAlphaF(0.75)
                    p.setPen(Qt.NoPen)
                    p.setBrush(col)
                    p.drawRect(QRectF(self._x(i, pw) - cw / 2, min(mid, mid - h), cw, max(abs(h), 1)))
                pts = [QPointF(self._x(i, pw), mid - half * roll[i] / amp) for i in range(a, b) if not np.isnan(roll[i])]
                if len(pts) > 1:
                    p.setPen(QPen(theme.qc("accent"), 1.5))
                    p.setBrush(Qt.NoBrush)
                    p.drawPolyline(QPolygonF(pts))
                draw.text(p, QRectF(pw + 6, sr.top() + 1, AXIS_W - 6, 16), f"+{amp:.1f}", mono, theme.c("text_faint"))
                draw.text(p, QRectF(pw + 6, sr.bottom() - 16, AXIS_W - 6, 16), f"-{amp:.1f}", mono, theme.c("text_faint"))
        # selected bar outline
        if 0 <= self.sel < len(self.df) and a <= self.sel < b:
            x = self._x(self.sel, pw)
            p.setPen(QPen(theme.tint(theme.c("accent"), 0.55), 1))
            p.drawLine(QPointF(x, panes["price"].top()), QPointF(x, last_pane.bottom()))

    def _legend(self, p, pr):
        items = [("SMA 20", theme.c("warn"), self.opt["sma20"]), ("SMA 50", theme.c("bert"), self.opt["sma50"]),
                 ("BB (20, 2.0)", theme.c("accent"), self.opt["bb"])]
        x = 10
        f = theme.ui_font(10.5)
        for name, col, on in items:
            if not on:
                continue
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(col))
            p.drawRoundedRect(QRectF(x, pr.top() + 10, 8, 3), 1.5, 1.5)
            draw.text(p, QRectF(x + 12, pr.top() + 4, 90, 15), name, f, theme.c("text_muted"))
            x += 22 + len(name) * 6

    def _fmt_dt(self, ts, long=False):
        intraday = self._intraday()
        if intraday:
            return ts.strftime("%b %d %H:%M") if long else ts.strftime("%H:%M")
        return ts.strftime("%a %b %d, %Y") if long else ts.strftime("%b %d")

    def _intraday(self):
        if self.df is None or len(self.df) < 3:
            return False
        return pd.Series(self.df.index).diff().median() < pd.Timedelta(hours=20)

    def _date_axis(self, p, panes, pw, last_pane):
        a, b = self._visible()
        span_px = 78
        step = max(1, int(np.ceil(span_px / (pw / (self.v1 - self.v0)))))
        y0, y1 = list(panes.values())[0].top(), last_pane.bottom()
        grid = QPen(theme.qc("hair"), 1, Qt.DotLine)
        f = theme.ui_font(10)
        for i in range(a - a % step, b, step):
            if i < 0 or i >= len(self.df):
                continue
            x = round(self._x(i, pw)) + 0.5
            p.setPen(grid)
            p.drawLine(QPointF(x, y0), QPointF(x, y1))
            draw.text(p, QRectF(x - 40, y1 + 3, 80, 15), self._fmt_dt(self.df.index[i]), f, theme.c("text_faint"),
                      draw.CENTER)

    # ------------------------------------------------------------------ overlay
    def _paint_overlay(self, p: QPainter):
        g = self._geo
        if not g:
            return
        panes, pw = g["panes"], g["pw"]
        last_pane = list(panes.values())[-1]
        # measure
        if self._measure is not None:
            i0, i1 = sorted(self._measure)
            x0, x1 = self._x(i0, pw), self._x(i1, pw)
            pr = panes["price"]
            col = theme.qc("pos" if self._c[self._measure[1]] >= self._c[self._measure[0]] else "neg")
            fill = QColor(col)
            fill.setAlphaF(0.12)
            p.setPen(QPen(col, 1, Qt.DashLine))
            p.setBrush(fill)
            p.drawRect(QRectF(x0, pr.top(), x1 - x0, pr.height()))
            ch = (self._c[self._measure[1]] / self._c[self._measure[0]] - 1) * 100
            lab = f"{ch:+.1f}% · {abs(i1 - i0)} bars"
            r = QRectF((x0 + x1) / 2 - 50, pr.top() + 22, 100, 20)
            draw.chip(p, r, lab, theme.c("on_accent"), col, theme.mono_font(11, True), 4)
        h = self._hover
        if not h or self._pan is not None:
            return
        i, x, y = h
        if i < 0 or i >= len(self.df):
            return
        sx = self._x(i, pw)
        p.setPen(QPen(theme.qc("text_muted"), 1, Qt.DashLine))
        p.drawLine(QPointF(sx, panes["price"].top()), QPointF(sx, last_pane.bottom()))
        for name, r in panes.items():
            if r.top() <= y <= r.bottom():
                p.drawLine(QPointF(0, y), QPointF(pw, y))
                tag = None
                if name == "price":
                    lo, hi = g["price_range"]
                    tag = f"{lo + (r.bottom() - y) / r.height() * (hi - lo):,.2f}"
                elif name == "volume":
                    tag = _human(self._v[i])
                if tag:
                    draw.chip(p, QRectF(pw + 2, y - 9, AXIS_W - 4, 18), tag, theme.c("text"), theme.c("track"),
                              theme.mono_font(10.5), 3)
        draw.chip(p, QRectF(sx - 40, last_pane.bottom() + 2, 80, 16), self._fmt_dt(self.df.index[i]),
                  theme.c("text"), theme.c("track"), theme.ui_font(10, True), 3)
        self._tooltip(p, i, sx, y, pw)

    def _tooltip(self, p, i, sx, y, pw):
        o, hh, l, c, v = self._o[i], self._h[i], self._l[i], self._c[i], self._v[i]
        prev = self._c[i - 1] if i > 0 else o
        ch = (c / prev - 1) * 100 if prev else 0.0
        news = self._news_by_bar.get(i, [])
        lines = [(self._fmt_dt(self.df.index[i], True), "text_muted"),
                 (f"O {o:,.2f}  H {hh:,.2f}  L {l:,.2f}", "text"),
                 (f"C {c:,.2f}  {ch:+.2f}%  Vol {_human(v)}", "pos" if ch >= 0 else "neg")]
        if news:
            net = float(np.mean([it["net"] for it in news]))
            lab = "positive" if net > 0.2 else ("negative" if net < -0.2 else "neutral")
            lines.append((f"{len(news)} headline{'s' if len(news) > 1 else ''} · consensus {lab}", lab))
        f = theme.mono_font(11)
        w = max(p.fontMetrics().horizontalAdvance("x") * 0 + len(t) * 7.0 for t, _ in lines) + 20
        hgt = 10 + 17 * len(lines)
        x0 = sx + 16 if sx + 16 + w < pw else sx - 16 - w
        y0 = min(max(y - hgt / 2, 8), self.height() - hgt - 24)
        r = QRectF(x0, y0, w, hgt)
        p.setPen(QPen(theme.qc("border_strong"), 1))
        p.setBrush(theme.qc("raised"))
        p.drawRoundedRect(r, 6, 6)
        for k, (t, col) in enumerate(lines):
            colr = theme.sentiment_color(col) if col in ("positive", "negative", "neutral") else theme.c(col)
            draw.text(p, QRectF(x0 + 10, y0 + 5 + 17 * k, w - 12, 17), t, f, colr)
