"""ui/icons.py - one set of line icons (24-unit grid, 1.4 px stroke at 16 px, round caps).

SVG paths live here as resources; icon() renders them with QSvgRenderer,
tinted to any colour, at the screen's device pixel ratio, and caches the result.
"""

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_P = {
    "monitor": '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/><path d="M6 12l3-3 3 2 4-4"/>',
    "charts": '<path d="M4 4v16h16"/><path d="M8 15v-4M12 15V8M16 15v-6"/><path d="M8 9v-2M12 6V4M16 7V5"/>',
    "lab": '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.7 3h10.6a2 2 0 0 0 1.7-3l-5-9V3"/><path d="M7.5 15h9"/>',
    "news": '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M8 9h8M8 13h8M8 17h5"/>',
    "scanner": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3.5"/><path d="M12 12l5-5"/>',
    "signal": '<path d="M4 17a8 8 0 0 1 16 0"/><path d="M12 17l4-6"/><circle cx="12" cy="17" r="1.2"/>',
    "playground": '<path d="M4 6l6 6-6 6"/><path d="M13 18h7"/>',
    "search": '<circle cx="11" cy="11" r="6"/><path d="M20 20l-4.2-4.2"/>',
    "refresh": '<path d="M20 11a8 8 0 0 0-14-4M4 5v4h4"/><path d="M4 13a8 8 0 0 0 14 4M20 19v-4h-4"/>',
    "more": '<circle cx="5" cy="12" r="1.2"/><circle cx="12" cy="12" r="1.2"/><circle cx="19" cy="12" r="1.2"/>',
    "popout": '<path d="M14 4h6v6M20 4l-8 8"/><path d="M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6L7 7M17 17l1.4 1.4M5.6 18.4L7 17M17 7l1.4-1.4"/>',
    "moon": '<path d="M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z"/>',
    "help": '<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.4-1 .9-1 1.7M12 17v.1"/>',
    "export": '<path d="M12 4v11M8 8l4-4 4 4"/><path d="M5 15v4h14v-4"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "close": '<path d="M6 6l12 12M18 6L6 18"/>',
    "filter": '<path d="M4 6h16M7 12h10M10 18h4"/>',
    "sort": '<path d="M8 5v14M5 16l3 3 3-3"/><path d="M16 19V5M13 8l3-3 3 3"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "warn": '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.1"/>',
    "cpu": '<rect x="7" y="7" width="10" height="10" rx="1.5"/><path d="M10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4"/>',
    "candles": '<path d="M7 4v3M7 14v3M17 6v2M17 15v4"/><rect x="5" y="7" width="4" height="7" rx="1"/><rect x="15" y="8" width="4" height="7" rx="1"/>',
    "line": '<path d="M4 16l5-5 4 3 7-8"/>',
    "area": '<path d="M4 17l5-6 4 3 7-8v12H4z"/>',
    "measure": '<path d="M4 15l11-11 5 5L9 20z"/><path d="M8 11l2 2M11 8l2 2M14 5l2 2"/>',
    "camera": '<rect x="3" y="7" width="18" height="12" rx="2"/><path d="M8 7l1.5-2h5L16 7"/><circle cx="12" cy="13" r="3"/>',
    "reset": '<path d="M4 12a8 8 0 1 0 3-6.2M4 4v4h4"/>',
    "star": '<path d="M12 4l2.5 5 5.5.8-4 3.9.9 5.5L12 16.6 7.1 19.2 8 13.7 4 9.8l5.5-.8z"/>',
    "list": '<path d="M8 6h12M8 12h12M8 18h12M4 6h.1M4 12h.1M4 18h.1"/>',
    "layout": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M10 10v10"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8v.1"/>',
    "bolt": '<path d="M13 3L5 14h6l-1 7 8-11h-6z"/>',
    "scale": '<path d="M12 4v16M6 20h12M5 8h14"/><path d="M5 8l-2 6a3 3 0 0 0 4 0zM19 8l-2 6a3 3 0 0 0 4 0z"/>',
}

_cache = {}


def has(name: str) -> bool:
    return name in _P


def pixmap(name: str, color: str, size: int = 16, stroke: float = 1.4) -> QPixmap:
    scr = QGuiApplication.primaryScreen()
    dpr = scr.devicePixelRatio() if scr else 1.0
    key = (name, color, size, stroke, dpr)
    pm = _cache.get(key)
    if pm is not None:
        return pm
    body = _P.get(name, _P["info"])
    # stroke width is expressed in 24-unit space so it renders as `stroke` px at 16 px
    sw = stroke * 24.0 / 16.0
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           f'stroke-width="{sw:.3f}" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')
    r = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    px = max(1, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    r.render(p)
    p.end()
    pm.setDevicePixelRatio(dpr)
    _cache[key] = pm
    return pm


def icon(name: str, color: str = None, size: int = 16, active: str = None) -> QIcon:
    """QIcon tinted with `color` (default: theme secondary text); `active` tints the checked/selected state."""
    from ui import theme
    color = color or theme.c("text_muted")
    ic = QIcon()
    ic.addPixmap(pixmap(name, color, size), QIcon.Normal, QIcon.Off)
    ic.addPixmap(pixmap(name, active or theme.c("accent"), size), QIcon.Normal, QIcon.On)
    ic.addPixmap(pixmap(name, theme.c("text_faint"), size), QIcon.Disabled, QIcon.Off)
    return ic


def clear_cache():
    _cache.clear()
