"""Compatibility shim: v3 module name kept importable. Main window now lives in ui/v4/."""
from ui.v4.window import WorkstationWindow as MainWindow  # noqa: F401
