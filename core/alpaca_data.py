"""
core/alpaca_data.py

Alpaca MARKET DATA only - historical bars, latest quote/trade. This
module deliberately never imports Alpaca's trading/order endpoints:
SentimentBench is an analysis/comparison application, not an automated
trading system.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd

import config
from logger import get_logger

log = get_logger(__name__)

_PERIOD_TO_DELTA = {
    "1D": timedelta(days=1),
    "5D": timedelta(days=5),
    "1M": timedelta(days=30),
    "3M": timedelta(days=90),
    "6M": timedelta(days=182),
    "1Y": timedelta(days=365),
    "5Y": timedelta(days=365 * 5),
}

_PERIOD_TO_TIMEFRAME_STR = {
    "1D": "5Min",
    "5D": "30Min",
    "1M": "1Day",
    "3M": "1Day",
    "6M": "1Day",
    "1Y": "1Day",
    "5Y": "1Week",
}


@dataclass
class MarketDataResult:
    ticker: str
    bars: Optional[pd.DataFrame] = None  # columns: open, high, low, close, volume; index: timestamp
    latest_price: Optional[float] = None
    previous_close: Optional[float] = None
    is_real_time: bool = False
    error: Optional[str] = None
    error_code: Optional[str] = None  # "missing_key" | "invalid_key" | "no_data" | "unsupported_symbol" | "network" | "unknown"

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def change(self) -> Optional[float]:
        if self.latest_price is None or self.previous_close in (None, 0):
            return None
        return self.latest_price - self.previous_close

    @property
    def pct_change(self) -> Optional[float]:
        if self.latest_price is None or not self.previous_close:
            return None
        return (self.latest_price - self.previous_close) / self.previous_close * 100


def _get_clients():
    """Lazily import/construct Alpaca clients so the app can start and
    show a clear credential error instead of crashing at import time
    if alpaca-py isn't configured yet."""
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest, StockLatestTradeRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    client = StockHistoricalDataClient(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY)
    return client, StockBarsRequest, StockLatestTradeRequest, TimeFrame, TimeFrameUnit


def _timeframe_for_period(period: str, TimeFrame, TimeFrameUnit):
    mapping = {
        "5Min": TimeFrame(5, TimeFrameUnit.Minute),
        "30Min": TimeFrame(30, TimeFrameUnit.Minute),
        "1Day": TimeFrame.Day,
        "1Week": TimeFrame.Week,
    }
    return mapping[_PERIOD_TO_TIMEFRAME_STR[period]]


def get_historical_bars(ticker: str, period: str = config.DEFAULT_CHART_PERIOD) -> MarketDataResult:
    if not config.ALPACA_API_KEY or not config.ALPACA_SECRET_KEY:
        return MarketDataResult(ticker=ticker, error="Alpaca API credentials are not configured.",
                                 error_code="missing_key")

    if period not in _PERIOD_TO_DELTA:
        period = config.DEFAULT_CHART_PERIOD

    try:
        client, StockBarsRequest, _, TimeFrame, TimeFrameUnit = _get_clients()
        timeframe = _timeframe_for_period(period, TimeFrame, TimeFrameUnit)
        start = datetime.utcnow() - _PERIOD_TO_DELTA[period]

        request = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=timeframe,
            start=start,
        )
        bars = client.get_stock_bars(request)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc).lower()
        if "unauthorized" in msg or "forbidden" in msg or "401" in msg:
            return MarketDataResult(ticker=ticker, error="Alpaca API key is invalid.",
                                     error_code="invalid_key")
        if "not found" in msg or "symbol" in msg and "invalid" in msg:
            return MarketDataResult(ticker=ticker, error=f"Symbol '{ticker}' is not supported.",
                                     error_code="unsupported_symbol")
        log.exception("Alpaca historical bars request failed for %s", ticker)
        return MarketDataResult(ticker=ticker, error=f"Alpaca request failed: {exc}",
                                 error_code="network")

    try:
        df = bars.df
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(ticker, level=0)
    except Exception:  # noqa: BLE001
        df = None

    if df is None or df.empty:
        return MarketDataResult(ticker=ticker, error="No market data available for this symbol/period.",
                                 error_code="no_data")

    df = df.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })[["Open", "High", "Low", "Close", "Volume"]]

    latest_price = float(df["Close"].iloc[-1])
    previous_close = float(df["Close"].iloc[-2]) if len(df) > 1 else latest_price

    return MarketDataResult(
        ticker=ticker,
        bars=df,
        latest_price=latest_price,
        previous_close=previous_close,
        is_real_time=False,
    )


def get_latest_trade(ticker: str) -> MarketDataResult:
    """Best-effort real-time/latest trade price. If streaming/latest data
    is unavailable on the account's feed tier, this clearly reports that
    rather than pretending to be real-time."""
    if not config.ALPACA_API_KEY or not config.ALPACA_SECRET_KEY:
        return MarketDataResult(ticker=ticker, error="Alpaca API credentials are not configured.",
                                 error_code="missing_key")
    try:
        client, _, StockLatestTradeRequest, _, _ = _get_clients()
        request = StockLatestTradeRequest(symbol_or_symbols=ticker)
        trades = client.get_stock_latest_trade(request)
        trade = trades.get(ticker)
        if trade is None:
            return MarketDataResult(ticker=ticker, error="No latest trade data available.",
                                     error_code="no_data")
        return MarketDataResult(
            ticker=ticker,
            latest_price=float(trade.price),
            is_real_time=True,
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("Alpaca latest trade request failed for %s", ticker)
        return MarketDataResult(ticker=ticker, error=f"Latest trade unavailable: {exc}",
                                 error_code="network")
