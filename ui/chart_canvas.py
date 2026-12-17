"""Compatibility shim: v3 module name kept importable. Chart now lives in ui/v4/."""
from ui.v4.chart import ChartWidget as ChartCanvas  # noqa: F401
