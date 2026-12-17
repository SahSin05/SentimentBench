"""ui/v4/panel.py - panel chrome shared by every dock.

Panel      content widget with loading / empty / error / content states, an optional
           API-key banner, link-group behaviour and refresh/export hooks.
PanelDock  QDockWidget whose 34 px header carries the link chip, title and "..." menu.
"""

import csv

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal, QPointF
from PySide6.QtGui import QPainter, QPen, QColor, QLinearGradient
from PySide6.QtWidgets import (
    QDockWidget, QFileDialog, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QSizePolicy,
    QStackedWidget, QToolButton, QVBoxLayout, QWidget
)

from ui import icons, theme


# ------------------------------------------------------------------ small widgets
class LinkChip(QWidget):
    """8 px square: solid accent = linked to the active symbol group, hollow ring = unlinked."""
    toggled = Signal(bool)

    def __init__(self, linked=True):
        super().__init__()
        self.linked = linked
        self.setFixedSize(16, 16)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Linked to the active symbol - click to unlink")
        self.setFocusPolicy(Qt.TabFocus)

    def set_linked(self, v):
        self.linked = v
        self.setToolTip("Linked to the active symbol - click to unlink" if v
                        else "Unlinked (keeps its own symbol) - click to link")
        self.update()
        self.toggled.emit(v)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.set_linked(not self.linked)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Space, Qt.Key_Return):
            self.set_linked(not self.linked)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(4, 4, 8, 8)
        acc = theme.qc("accent")
        if self.linked:
            p.setPen(Qt.NoPen)
            p.setBrush(acc)
            p.drawRoundedRect(r, 2, 2)
        else:
            p.setPen(QPen(acc, 1.4))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(.7, .7, -.7, -.7), 2, 2)
        if self.hasFocus():
            p.setPen(QPen(theme.qc("accent"), 1))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(QRectF(1.5, 1.5, 13, 13), 4, 4)


class Segmented(QWidget):
    """Pill / segmented selector. changed(key)."""
    changed = Signal(str)

    def __init__(self, items, current=None, variant="pill"):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4 if variant == "pill" else 0)
        self.btns = {}
        for key, text in items:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("variant", "pill" if variant == "pill" else "secondary")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.set_current(k, True))
            lay.addWidget(b)
            self.btns[key] = b
        self.current = current or items[0][0]
        self.set_current(self.current, False)

    def set_current(self, key, emit=False):
        self.current = key
        for k, b in self.btns.items():
            b.setChecked(k == key)
        if emit:
            self.changed.emit(key)


def tool_button(icon_name, tip, checkable=False, size=16):
    b = QToolButton()
    b.setIcon(icons.icon(icon_name, size=size))
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setCursor(Qt.PointingHandCursor)
    b.setAutoRaise(True)
    b.setProperty("icon_name", icon_name)
    return b


def retint_buttons(root: QWidget):
    for b in root.findChildren(QToolButton):
        n = b.property("icon_name")
        if n:
            b.setIcon(icons.icon(n))


def clear_layout(lay):
    """Remove and delete every widget in a layout immediately (no ghost widgets while deleteLater is pending)."""
    while lay.count():
        w = lay.takeAt(0).widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()


def flat_label(text="", color=None, px=12, mono=False, bold=False, align=None):
    lb = QLabel(text)
    lb.setFont(theme.mono_font(px, bold) if mono else theme.ui_font(px, bold))
    if color:
        lb.setProperty("ckey", color)
        lb.setStyleSheet(f"color: {theme.c(color)};")
    if align:
        lb.setAlignment(align)
    return lb


# ------------------------------------------------------------------ states
class StateView(QWidget):
    """Loading skeleton, empty and error states for a panel."""
    action = Signal()

    def __init__(self):
        super().__init__()
        self.mode, self.text, self.hint, self.btn_text = "empty", "", "", ""
        self.phase = 0.0
        self.btn = QPushButton()
        self.btn.setProperty("variant", "secondary")
        self.btn.clicked.connect(self.action)
        lay = QVBoxLayout(self)
        lay.addStretch(1)
        lay.addWidget(self.btn, 0, Qt.AlignHCenter)
        lay.addSpacing(26)
        lay.addStretch(1)
        self.btn.hide()
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._tick)

    def set_mode(self, mode, text="", hint="", button=""):
        self.mode, self.text, self.hint = mode, text, hint
        self.btn.setVisible(bool(button))
        self.btn.setText(button)
        self._sync_timer()
        self.update()

    def _sync_timer(self):
        if self.mode == "loading" and self.isVisible() and not theme.reduce_motion:
            self.timer.start()
        else:
            self.timer.stop()

    def showEvent(self, e):
        self._sync_timer()

    def hideEvent(self, e):
        self.timer.stop()

    def _tick(self):
        self.phase = (self.phase + 0.03) % 1.0
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if self.mode == "loading":
            track = theme.qc("track")
            rows = max(3, min(9, int((h - 24) // 30)))
            sweep = self.phase * (w + 200) - 100
            for i in range(rows):
                y = 14 + i * 30
                bw = w * (0.92 - 0.12 * (i % 3)) - 24
                r = QRectF(12, y, max(bw, 40), 16)
                p.setPen(Qt.NoPen)
                p.setBrush(track)
                p.drawRoundedRect(r, 4, 4)
                if not theme.reduce_motion:
                    g = QLinearGradient(sweep - 60, 0, sweep + 60, 0)
                    hi = theme.qc("hair")
                    clear = QColor(hi)
                    clear.setAlpha(0)
                    g.setColorAt(0, clear)
                    g.setColorAt(0.5, hi)
                    g.setColorAt(1, clear)
                    p.setBrush(g)
                    p.drawRoundedRect(r, 4, 4)
            if self.text:
                p.setPen(theme.qc("text_faint"))
                p.setFont(theme.ui_font(11))
                p.drawText(QRectF(0, h - 26, w, 20), Qt.AlignCenter, self.text)
            return
        err = self.mode == "error"
        ic = icons.pixmap("warn" if err else "info", theme.c("neg" if err else "text_faint"), 24)
        cx, cy = w / 2, h / 2 - (22 if self.btn.isVisible() else 8)
        p.drawPixmap(QPointF(cx - 12, cy - 34), ic)
        p.setPen(theme.qc("neg" if err else "text_muted"))
        p.setFont(theme.ui_font(12, True))
        p.drawText(QRectF(12, cy - 4, w - 24, 20), Qt.AlignCenter, self.text)
        if self.hint:
            p.setPen(theme.qc("text_faint"))
            p.setFont(theme.ui_font(11))
            p.drawText(QRectF(24, cy + 16, w - 48, 48), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self.hint)


# ------------------------------------------------------------------ Panel
class Panel(QWidget):
    key = "panel"
    title = "Panel"
    linkable = True
    header_height = 34
    default_open = True

    def __init__(self, hub):
        super().__init__()
        self.hub = hub
        self.linked = True
        self.dock = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.banner = QLabel()
        self.banner.setProperty("role", "banner")
        self.banner.setWordWrap(True)
        self.banner.hide()
        lay.addWidget(self.banner)
        self.stack = QStackedWidget()
        self.host = QWidget()
        self.body = QVBoxLayout(self.host)
        self.body.setContentsMargins(10, 10, 10, 10)
        self.body.setSpacing(8)
        self.state = StateView()
        self.state.action.connect(self.on_state_action)
        self.stack.addWidget(self.host)
        self.stack.addWidget(self.state)
        lay.addWidget(self.stack, 1)

    # ---- states
    def show_content(self):
        self.stack.setCurrentWidget(self.host)

    def show_loading(self, text="Loading..."):
        self.state.set_mode("loading", text)
        self.stack.setCurrentWidget(self.state)

    def show_empty(self, text, hint="", button=""):
        self.state.set_mode("empty", text, hint, button)
        self.stack.setCurrentWidget(self.state)

    def show_error(self, text, hint="", button="Retry"):
        self.state.set_mode("error", text, hint, button)
        self.stack.setCurrentWidget(self.state)

    def on_state_action(self):
        self.refresh()

    def set_banner(self, text="", tone=None):
        self.banner.setText(text)
        self.banner.setProperty("tone", tone or "")
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)
        self.banner.setVisible(bool(text))

    # ---- link group
    def link(self, signal, slot):
        """Connect a hub signal; ignored while this panel is unlinked."""
        signal.connect(lambda *a: slot(*a) if self.linked else None)

    def set_linked(self, v):
        was = self.linked
        self.linked = v
        if v and not was:
            self.on_relink()

    def on_relink(self):
        pass

    # ---- hooks for the header menu
    def header_widget(self):
        return None

    def header_extras(self):
        return []

    def refresh(self):
        pass

    def apply_theme(self):
        retint_buttons(self)
        self.update()

    def csv_rows(self):
        """Return (header_list, rows_list) to enable 'Export CSV', else None."""
        return None

    def export_csv(self, path):
        data = self.csv_rows()
        if not data:
            return False
        head, rows = data
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(rows)
        return True


# ------------------------------------------------------------------ Dock
class PanelHeader(QFrame):
    def __init__(self, panel: Panel, dock):
        super().__init__()
        self.setObjectName("panelHead")
        self.panel, self.dock = panel, dock
        h = panel.header_height
        self.setFixedHeight(h)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 6, 0)
        lay.setSpacing(8)
        self.chip = LinkChip()
        self.chip.toggled.connect(panel.set_linked)
        if panel.linkable:
            lay.addWidget(self.chip)
        custom = panel.header_widget()
        if custom is not None:
            lay.addWidget(custom, 1)
        else:
            self.title = QLabel(panel.title)
            self.title.setFont(theme.title_font(11.5))
            self.title.setStyleSheet(f"color: {theme.c('text_muted')};")
            lay.addWidget(self.title)
            lay.addStretch(1)
        for w in panel.header_extras():
            lay.addWidget(w)
        self.more = tool_button("more", "Panel menu")
        self.more.setPopupMode(QToolButton.InstantPopup)
        self.more.setMenu(self._menu())
        lay.addWidget(self.more)

    def sizeHint(self):
        return QSize(super().sizeHint().width(), self.panel.header_height)

    def minimumSizeHint(self):
        return QSize(120, self.panel.header_height)

    def _menu(self):
        m = QMenu(self)
        m.addAction(icons.icon("refresh"), "Refresh", self.panel.refresh)
        if self.panel.csv_rows() is not None or hasattr(self.panel, "csv_rows") and type(self.panel).csv_rows is not Panel.csv_rows:
            m.addAction(icons.icon("export"), "Export CSV...", self._export_csv)
        m.addAction(icons.icon("camera"), "Export PNG...", self._export_png)
        m.addSeparator()
        m.addAction(icons.icon("popout"), "Pop out", lambda: self.dock.setFloating(True))
        m.addAction(icons.icon("reset"), "Reset layout", self._reset)
        return m

    def _export_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", f"{self.panel.key}.csv", "CSV (*.csv)")
        if path:
            self.panel.export_csv(path)

    def _export_png(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export PNG", f"{self.panel.key}.png", "PNG (*.png)")
        if path:
            self.panel.grab().save(path)

    def _reset(self):
        win = self.dock.parent()
        if hasattr(win, "reset_workspace"):
            win.reset_workspace()

    def retheme(self):
        if hasattr(self, "title"):
            self.title.setStyleSheet(f"color: {theme.c('text_muted')};")
        self.more.setIcon(icons.icon("more"))
        self.chip.update()


class PanelDock(QDockWidget):
    def __init__(self, panel: Panel):
        super().__init__(panel.title)
        self.panel = panel
        panel.dock = self
        self.setObjectName(panel.key)
        self.setFeatures(QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.setAllowedAreas(Qt.AllDockWidgetAreas)
        self.header = PanelHeader(panel, self)
        self.setTitleBarWidget(self.header)
        body = QFrame()
        body.setObjectName("panelBody")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(panel)
        self.setWidget(body)
        self.setMinimumSize(160, 90)

    def retheme(self):
        self.header.retheme()
        self.panel.apply_theme()
