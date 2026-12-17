"""Compatibility shim: v3 module name kept importable. Watchlist and KPIs now lives in ui/v4/."""
from ui.v4.panels_market import WatchlistPanel as OverviewView  # noqa: F401
