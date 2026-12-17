"""
main.py

SentimentBench entry point (v4 workstation interface).

  1. Load configuration (config.py, .env)
  2. Apply the saved dark/light theme, show the splash screen
  3. Open the dockable workstation; the window silently loads the dataset report and any compatible saved models
"""

import sys

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen

import config
from logger import get_logger
from ui import theme

log = get_logger(__name__)


def _splash() -> QSplashScreen:
    pm = QPixmap(520, 260)
    pm.fill(QColor(theme.c("window")))
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    for i, (m, h) in enumerate((("Naive Bayes", 30), ("BERT", 50), ("FinBERT", 70))):
        p.setBrush(QColor(theme.model_color(m)))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(40 + i * 22, 120 - h, 16, h, 4, 4)
    p.setPen(QColor(theme.c("text")))
    p.setFont(theme.ui_font(28, True))
    p.drawText(130, 90, "SentimentBench")
    p.setPen(QColor(theme.c("text_muted")))
    p.setFont(theme.ui_font(13))
    p.drawText(132, 118, "Naive Bayes · BERT · FinBERT · Ensemble")
    p.end()
    return QSplashScreen(pm)


def main():
    if not config.ALPACA_API_KEY or not config.ALPACA_SECRET_KEY:
        log.warning("Alpaca credentials are not set - Market Data will show a clear error until configured.")
    if not config.NEWS_API_KEY:
        log.warning("NewsAPI key is not set - Live News will show a clear error until configured.")

    app = QApplication(sys.argv)
    app.setApplicationName(config.APP_NAME)
    app.setApplicationVersion(config.APP_VERSION)
    app.setStyle("Fusion")

    theme.set_theme(QSettings(config.APP_NAME, config.APP_NAME).value("theme", "dark"))
    app.setPalette(theme.build_palette())
    app.setStyleSheet(theme.build_stylesheet())

    splash = _splash()
    splash.show()
    splash.showMessage("Loading models and workspaces...", Qt.AlignBottom | Qt.AlignLeft, QColor(theme.c("text_muted")))
    app.processEvents()

    from ui.v4.window import WorkstationWindow
    window = WorkstationWindow()
    window.show()
    splash.finish(window)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
