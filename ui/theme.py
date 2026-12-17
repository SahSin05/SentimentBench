"""ui/theme.py - single source of truth for design tokens (v4 workstation).

Everything visual derives from DARK / LIGHT below: the app stylesheet, the
QPalette, the painted charts (via c()/qc()), fonts and sentiment glyphs.
Old v3 keys (surface, surface_alt, text_muted, ...) are kept as aliases so
legacy views keep rendering with the new palette.
"""

from PySide6.QtGui import QColor, QFont, QPalette

# ----------------------------------------------------------------- tokens
_DARK_BASE = {
    "window": "#090C12", "panel": "#0F131B", "raised": "#151A24", "track": "#1B2230",
    "hair": "#212836", "border_strong": "#2E3748",
    "text": "#E8ECF4", "text_muted": "#9AA4B8", "text_faint": "#7F8A9E",
    "accent": "#8E9BFF", "on_accent": "#090C12",
    "pos": "#34D3A5", "neg": "#FF6B7A", "neu": "#98A2B8", "warn": "#F2B84B",
    "nb": "#F2B84B", "bert": "#4DB6FF", "finbert": "#E07CFF", "ensemble": "#E8ECF4",
}
_LIGHT_BASE = {
    "window": "#EEF1F6", "panel": "#FFFFFF", "raised": "#F4F6FA", "track": "#E6EAF1",
    "hair": "#E1E5ED", "border_strong": "#CBD2DE",
    "text": "#121722", "text_muted": "#4A5468", "text_faint": "#5F6A80",
    "accent": "#4F5FE0", "on_accent": "#FFFFFF",
    "pos": "#0A7F5E", "neg": "#C9283C", "neu": "#5F6A80", "warn": "#A86A00",
    "nb": "#B26B00", "bert": "#0B6FC2", "finbert": "#A236C9", "ensemble": "#121722",
}


def mix(a: str, b: str, t: float) -> str:
    """Blend hex colour a towards b by t (0..1)."""
    ca, cb = QColor(a), QColor(b)
    r = round(ca.red() + (cb.red() - ca.red()) * t)
    g = round(ca.green() + (cb.green() - ca.green()) * t)
    bl = round(ca.blue() + (cb.blue() - ca.blue()) * t)
    return f"#{r:02X}{g:02X}{bl:02X}"


def _derive(base: dict) -> dict:
    p = dict(base)
    panel, accent = p["panel"], p["accent"]
    p.update({
        # legacy aliases used by the v3 widgets
        "bg": p["window"], "surface": panel, "surface_alt": p["raised"], "border": p["hair"],
        "accent_soft": mix(panel, accent, 0.14), "accent_hover": mix(accent, p["text"], 0.15),
        "accent_pressed": mix(accent, p["window"], 0.2),
        "pos_soft": mix(panel, p["pos"], 0.14), "neg_soft": mix(panel, p["neg"], 0.14),
        "neu_soft": mix(panel, p["neu"], 0.14), "warn_soft": mix(panel, p["warn"], 0.14),
        "warn_border": mix(panel, p["warn"], 0.5), "warn_text": p["warn"],
        "disabled_bg": p["track"], "disabled_text": p["text_faint"],
        "chart_grid": p["hair"], "tooltip_bg": p["raised"], "focus": accent,
    })
    return p


DARK = _derive(_DARK_BASE)
LIGHT = _derive(_LIGHT_BASE)

MODEL_ORDER = ("Naive Bayes", "BERT", "FinBERT", "Ensemble")
CORE = ("Naive Bayes", "BERT", "FinBERT")
MODEL_SHORT = {"Naive Bayes": "NB", "BERT": "BERT", "FinBERT": "FIN", "Ensemble": "ENS"}
_MODEL_KEYS = {"Naive Bayes": "nb", "BERT": "bert", "FinBERT": "finbert", "Ensemble": "ensemble"}
MODEL_COLORS = {}          # filled in place by set_theme() so `theme.MODEL_COLORS[...]` is always current
GLYPH = {"positive": "▲", "neutral": "●", "negative": "▼"}

UI_FAMILIES = ["Inter", "Segoe UI Variable", "Segoe UI", "Arial"]
MONO_FAMILIES = ["JetBrains Mono", "Cascadia Mono", "Consolas", "Courier New"]

_current = "dark"
reduce_motion = False


def current() -> str:
    return _current


def palette() -> dict:
    return DARK if _current == "dark" else LIGHT


def set_theme(name: str) -> None:
    global _current
    _current = "light" if name == "light" else "dark"
    for model, key in _MODEL_KEYS.items():
        MODEL_COLORS[model] = palette()[key]


set_theme("dark")


def c(name: str) -> str:
    return palette()[name]


def qc(name: str, alpha: float = 1.0) -> QColor:
    col = QColor(palette()[name])
    if alpha < 1.0:
        col.setAlphaF(alpha)
    return col


def tint(hexcol: str, alpha: float) -> QColor:
    col = QColor(hexcol)
    col.setAlphaF(alpha)
    return col


def model_color(model: str) -> str:
    return palette()[_MODEL_KEYS.get(model, "accent")]


def sentiment_color(label: str) -> str:
    return {"positive": c("pos"), "negative": c("neg")}.get(label, c("neu"))


def sentiment_soft(label: str) -> str:
    return {"positive": c("pos_soft"), "negative": c("neg_soft")}.get(label, c("neu_soft"))


def sentiment_text(label: str) -> str:
    return f"{GLYPH.get(label, GLYPH['neutral'])} {label.capitalize()}"


def dur(ms: int) -> int:
    """Animation duration honouring the 'reduce motion' setting."""
    return 0 if reduce_motion else ms


def set_reduce_motion(flag: bool) -> None:
    global reduce_motion
    reduce_motion = bool(flag)


def ui_font(px: float = 12, bold: bool = False, weight: int = None) -> QFont:
    f = QFont()
    f.setFamilies(UI_FAMILIES)
    f.setPixelSize(int(round(px)))
    f.setWeight(QFont.Weight(weight) if weight else (QFont.Bold if bold else QFont.Normal))
    return f


def mono_font(px: float = 12, bold: bool = False) -> QFont:
    f = QFont()
    f.setFamilies(MONO_FAMILIES)
    f.setStyleHint(QFont.Monospace)
    f.setPixelSize(int(round(px)))
    f.setWeight(QFont.Bold if bold else QFont.Normal)
    f.setKerning(False)
    return f


def title_font(px: float = 11.5) -> QFont:
    f = ui_font(px, weight=600)
    f.setCapitalization(QFont.AllUppercase)
    f.setLetterSpacing(QFont.AbsoluteSpacing, px * 0.07)
    return f


def build_palette() -> QPalette:
    p = palette()
    pal = QPalette()
    for role, key in ((QPalette.Window, "window"), (QPalette.Base, "panel"), (QPalette.AlternateBase, "raised"),
                      (QPalette.Button, "raised"), (QPalette.ToolTipBase, "raised"),
                      (QPalette.Text, "text"), (QPalette.WindowText, "text"), (QPalette.ButtonText, "text"),
                      (QPalette.ToolTipText, "text"), (QPalette.Highlight, "accent_soft"),
                      (QPalette.HighlightedText, "text"), (QPalette.PlaceholderText, "text_faint"),
                      (QPalette.Link, "accent")):
        pal.setColor(role, QColor(p[key]))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(p["text_faint"]))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(p["text_faint"]))
    return pal


def build_stylesheet() -> str:
    p = palette()
    fam = ", ".join(f"'{x}'" for x in UI_FAMILIES)
    mono = ", ".join(f"'{x}'" for x in MONO_FAMILIES)
    return f"""
QWidget {{ background: transparent; color: {p['text']}; font-family: {fam}; font-size: 12px; }}
QMainWindow, QDialog, QMessageBox {{ background-color: {p['window']}; }}
QMainWindow::separator {{ background: {p['hair']}; width: 1px; height: 1px; }}
QMainWindow::separator:hover {{ background: {p['accent']}; }}
QToolTip {{ background-color: {p['raised']}; color: {p['text']}; border: 1px solid {p['border_strong']};
           padding: 5px 8px; border-radius: 4px; }}
QAbstractItemView {{ background-color: {p['panel']}; }}

QMenuBar {{ background: {p['window']}; color: {p['text_muted']}; }}
QMenuBar::item {{ padding: 6px 10px; border-radius: 4px; background: transparent; }}
QMenuBar::item:selected {{ background: {p['track']}; color: {p['text']}; }}
QMenu {{ background-color: {p['raised']}; border: 1px solid {p['border_strong']}; padding: 4px; border-radius: 6px; }}
QMenu::item {{ padding: 6px 22px 6px 14px; border-radius: 4px; }}
QMenu::item:selected {{ background-color: {p['accent_soft']}; color: {p['text']}; }}
QMenu::separator {{ height: 1px; background: {p['hair']}; margin: 4px 6px; }}

QFrame#card, QFrame#panelBody {{ background-color: {p['panel']}; border: 1px solid {p['hair']}; border-radius: 8px; }}
QFrame#panelHead {{ background-color: {p['raised']}; border: 1px solid {p['hair']}; border-bottom: none;
                   border-top-left-radius: 8px; border-top-right-radius: 8px; }}
QFrame#panelBody {{ border-top: none; border-top-left-radius: 0; border-top-right-radius: 0; }}
QFrame#moduleRow {{ background-color: {p['window']}; border: none; border-bottom: 1px solid {p['hair']}; }}
QFrame#tape {{ background-color: {p['panel']}; border: none; border-top: 1px solid {p['hair']}; border-bottom: 1px solid {p['hair']}; }}
QFrame#hair {{ background: {p['hair']}; border: none; }}

QLineEdit, QComboBox, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {p['raised']}; border: 1px solid {p['hair']}; border-radius: 6px; padding: 5px 8px;
    selection-background-color: {p['accent_soft']}; selection-color: {p['text']}; }}
QLineEdit:focus, QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus {{ border: 1px solid {p['accent']}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background-color: {p['raised']}; border: 1px solid {p['border_strong']};
    selection-background-color: {p['accent_soft']}; selection-color: {p['text']}; outline: none; }}

QPushButton {{ background-color: {p['accent']}; color: {p['on_accent']}; border: 1px solid transparent;
    border-radius: 6px; padding: 6px 14px; font-weight: 600; }}
QPushButton:hover {{ background-color: {p['accent_hover']}; }}
QPushButton:pressed {{ background-color: {p['accent_pressed']}; }}
QPushButton:disabled {{ background-color: {p['track']}; color: {p['text_faint']}; }}
QPushButton:focus {{ border: 1px solid {p['text']}; }}
QPushButton[variant="secondary"] {{ background-color: {p['raised']}; color: {p['text']}; border: 1px solid {p['border_strong']}; }}
QPushButton[variant="secondary"]:hover {{ background-color: {p['track']}; }}
QPushButton[variant="secondary"]:disabled {{ background-color: {p['raised']}; color: {p['text_faint']}; border: 1px solid {p['hair']}; }}
QPushButton[variant="secondary"]:checked {{ background-color: {p['accent_soft']}; color: {p['accent']};
    border: 1px solid {p['accent']}; font-weight: 700; }}
QPushButton[variant="danger"] {{ background-color: {p['neg']}; color: {p['on_accent']}; }}
QPushButton[variant="ghost"] {{ background: transparent; color: {p['accent']}; padding: 3px 6px; }}
QPushButton[variant="ghost"]:hover {{ background: {p['accent_soft']}; }}
QPushButton[variant="pill"] {{ background: transparent; color: {p['text_muted']}; border: 1px solid {p['hair']};
    border-radius: 11px; padding: 2px 10px; font-weight: 600; font-size: 11px; }}
QPushButton[variant="pill"]:hover {{ color: {p['text']}; border-color: {p['border_strong']}; }}
QPushButton[variant="pill"]:checked {{ color: {p['accent']}; border: 1px solid {p['accent']}; background: transparent; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 3px; color: {p['text_muted']}; }}
QToolButton:hover {{ background: {p['track']}; }}
QToolButton:checked {{ background: {p['accent_soft']}; border: 1px solid {p['accent']}; }}
QToolButton:focus {{ border: 1px solid {p['accent']}; }}
QToolButton::menu-indicator {{ image: none; }}
QCheckBox {{ spacing: 8px; color: {p['text_muted']}; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border-radius: 4px; border: 1px solid {p['border_strong']}; background: {p['raised']}; }}
QCheckBox::indicator:checked {{ background: {p['accent']}; border-color: {p['accent']}; }}

QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {p['text_muted']}; padding: 6px 12px; border-bottom: 2px solid transparent;
    font-weight: 600; }}
QTabBar::tab:selected {{ color: {p['accent']}; border-bottom: 2px solid {p['accent']}; }}
QTabBar::tab:hover:!selected {{ color: {p['text']}; }}
QTabWidget::pane {{ border: none; }}

QTableView, QTableWidget, QListView, QTreeView {{ background-color: {p['panel']}; alternate-background-color: {p['raised']};
    gridline-color: {p['hair']}; border: none; selection-background-color: {p['accent_soft']}; selection-color: {p['text']};
    outline: none; }}
QTableWidget {{ border: 1px solid {p['hair']}; border-radius: 6px; }}
QHeaderView::section {{ background-color: {p['panel']}; color: {p['text_faint']}; padding: 6px 8px; border: none;
    border-bottom: 1px solid {p['hair']}; font-size: 10.5px; font-weight: 600; }}
QHeaderView::section:hover {{ color: {p['text']}; }}
QTableCornerButton::section {{ background: {p['panel']}; border: none; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {p['border_strong']}; border-radius: 3px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {p['text_faint']}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {p['border_strong']}; border-radius: 3px; min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QProgressBar {{ background-color: {p['track']}; border: none; border-radius: 3px; text-align: center; color: {p['text']};
    min-height: 6px; max-height: 14px; }}
QProgressBar::chunk {{ background-color: {p['accent']}; border-radius: 3px; }}
QStatusBar {{ background-color: {p['window']}; color: {p['text_muted']}; border-top: 1px solid {p['hair']}; }}
QStatusBar::item {{ border: none; }}
QSplitter::handle {{ background: {p['hair']}; }}
QGroupBox {{ background-color: {p['panel']}; border: 1px solid {p['hair']}; border-radius: 8px; margin-top: 14px;
    padding: 12px 10px 10px 10px; font-weight: 700; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; color: {p['accent']}; background-color: {p['window']}; }}
QCompleter QAbstractItemView {{ background-color: {p['raised']}; border: 1px solid {p['border_strong']}; }}

/* ---- semantic roles (widgets.role / widgets.tone) ---- */
QLabel[role="muted"] {{ color: {p['text_muted']}; }}
QLabel[role="faint"] {{ color: {p['text_faint']}; font-size: 11px; }}
QLabel[role="title"], QLabel[role="h1"] {{ font-size: 16px; font-weight: 700; }}
QLabel[role="h2"] {{ font-size: 13px; font-weight: 700; }}
QLabel[role="brandmark"] {{ background-color: {p['accent']}; color: {p['on_accent']}; border-radius: 6px; font-weight: 800; }}
QLabel[role="stat-title"] {{ color: {p['text_faint']}; font-size: 10px; font-weight: 700; letter-spacing: 1px; }}
QLabel[role="stat-value"] {{ font-family: {mono}; font-size: 20px; font-weight: 700; }}
QLabel[role="mono"] {{ font-family: {mono}; }}
QLabel[role="banner"] {{ color: {p['warn']}; background-color: {p['warn_soft']}; border: 1px solid {p['warn_border']};
    border-radius: 6px; padding: 6px 10px; font-weight: 600; }}
QLabel[role="banner"][tone="neg"] {{ color: {p['neg']}; background-color: {p['neg_soft']}; border: 1px solid {p['neg']}; }}
QLabel[role="banner"][tone="info"] {{ color: {p['accent']}; background-color: {p['accent_soft']}; border: 1px solid {p['accent']}; }}
QLabel[role="chip"] {{ border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: 700;
    background-color: {p['track']}; color: {p['text_muted']}; }}
QLabel[role="chip"][tone="pos"] {{ background-color: {p['pos_soft']}; color: {p['pos']}; }}
QLabel[role="chip"][tone="neg"] {{ background-color: {p['neg_soft']}; color: {p['neg']}; }}
QLabel[role="chip"][tone="warn"] {{ background-color: {p['warn_soft']}; color: {p['warn']}; }}
QLabel[role="chip"][tone="info"] {{ background-color: {p['accent_soft']}; color: {p['accent']}; }}
QLabel[tone="pos"] {{ color: {p['pos']}; }}
QLabel[tone="neg"] {{ color: {p['neg']}; }}
QLabel[tone="warn"] {{ color: {p['warn']}; }}
QLabel[tone="muted"] {{ color: {p['text_muted']}; }}
QLabel[role="pill-pos"] {{ background-color: {p['pos_soft']}; color: {p['pos']}; border-radius: 5px; padding: 3px 8px; font-weight: 700; }}
QLabel[role="pill-neg"] {{ background-color: {p['neg_soft']}; color: {p['neg']}; border-radius: 5px; padding: 3px 8px; font-weight: 700; }}
QLabel[role="pill-neu"] {{ background-color: {p['neu_soft']}; color: {p['text_muted']}; border-radius: 5px; padding: 3px 8px; font-weight: 700; }}
QLabel[role="hint"] {{ font-family: {mono}; font-size: 11px; color: {p['text_muted']}; background-color: {p['raised']};
    border: 1px solid {p['hair']}; border-radius: 6px; padding: 5px 10px; }}
QLabel[role="empty"] {{ color: {p['text_faint']}; font-size: 12px; padding: 20px; }}
"""
