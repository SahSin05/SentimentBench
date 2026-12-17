"""Compatibility shim: v3 module name kept importable. Signal now lives in ui/v4/."""
from ui.v4.panels_market import SignalPanel as RatingView  # noqa: F401
from ui.v4.panels_desk import SignalBigPanel  # noqa: F401
