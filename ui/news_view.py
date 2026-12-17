"""Compatibility shim: v3 module name kept importable. News Feed now lives in ui/v4/."""
from ui.v4.panels_market import NewsFeedPanel as NewsView  # noqa: F401
