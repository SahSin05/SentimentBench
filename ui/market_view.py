"""Compatibility shim: v3 module name kept importable. Chart panel now lives in ui/v4/."""
from ui.v4.panels_market import ChartPanel as MarketView  # noqa: F401
