"""
core/stock_search.py

Resolves free-text company-name-or-ticker input into a concrete symbol.
Deliberately NOT restricted to a hard-coded list of tickers - a small
set of well-known companies is used only as a fast local shortcut, and
anything else falls through to Alpaca's tradable-assets search so the
user can look up any supported symbol.
"""

from dataclasses import dataclass
from typing import Optional

import config
from logger import get_logger

log = get_logger(__name__)

# Fast local shortcut for a handful of very common names, purely to
# avoid a network round-trip for the obvious cases. This is NOT the
# application's stock universe - see alpaca lookup fallback below.
_COMMON_NAME_TO_TICKER = {
    "microsoft": "MSFT",
    "apple": "AAPL",
    "nvidia": "NVDA",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "tesla": "TSLA",
    "meta": "META",
    "facebook": "META",
    "netflix": "NFLX",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
}


@dataclass
class ResolvedSymbol:
    ticker: Optional[str]
    company_name: Optional[str]
    exchange: Optional[str] = None
    error: Optional[str] = None
    error_code: Optional[str] = None  # "invalid_ticker" | "unknown_company" | "network"

    @property
    def ok(self) -> bool:
        return self.error is None and self.ticker is not None


def resolve(query: str) -> ResolvedSymbol:
    if not query or not query.strip():
        return ResolvedSymbol(None, None, error="Enter a company name or ticker.",
                               error_code="unknown_company")

    query = query.strip()
    lower = query.lower()

    if lower in _COMMON_NAME_TO_TICKER:
        ticker = _COMMON_NAME_TO_TICKER[lower]
        return ResolvedSymbol(ticker=ticker, company_name=query.title())

    # If it already looks like a ticker (short, all caps/alnum), try it
    # directly and let Alpaca's asset lookup confirm validity.
    looks_like_ticker = 1 <= len(query) <= 5 and query.replace(".", "").replace("-", "").isalpha() and " " not in query

    asset_info = _lookup_via_alpaca(query)
    if asset_info.ok:
        return asset_info

    if looks_like_ticker:
        # Accept it even if Alpaca lookup failed (e.g. missing creds) -
        # downstream calls will surface a clear error if it's genuinely
        # invalid when we try to fetch data for it.
        return ResolvedSymbol(ticker=query.upper(), company_name=None,
                               error=asset_info.error, error_code=asset_info.error_code)

    return ResolvedSymbol(
        None, None,
        error=f"Could not resolve '{query}' to a known ticker.",
        error_code="unknown_company",
    )


def _lookup_via_alpaca(query: str) -> ResolvedSymbol:
    if not config.ALPACA_API_KEY or not config.ALPACA_SECRET_KEY:
        return ResolvedSymbol(None, None, error="Alpaca credentials not configured.",
                               error_code="network")
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.trading.requests import GetAssetsRequest
        from alpaca.trading.enums import AssetClass

        client = TradingClient(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY, paper=True)

        # Try direct ticker lookup first.
        try:
            asset = client.get_asset(query.upper())
            if asset and asset.tradable:
                return ResolvedSymbol(
                    ticker=asset.symbol,
                    company_name=asset.name,
                    exchange=str(asset.exchange),
                )
        except Exception:  # noqa: BLE001
            pass

        # Fall back to a broader search across all tradable US-equity assets.
        request = GetAssetsRequest(asset_class=AssetClass.US_EQUITY)
        assets = client.get_all_assets(request)
        query_lower = query.lower()
        matches = [
            a for a in assets
            if a.tradable and (query_lower in (a.name or "").lower()
                                or query_lower == a.symbol.lower())
        ]
        if matches:
            best = matches[0]
            return ResolvedSymbol(ticker=best.symbol, company_name=best.name,
                                   exchange=str(best.exchange))

        return ResolvedSymbol(None, None, error=f"No tradable asset found for '{query}'.",
                               error_code="invalid_ticker")

    except Exception as exc:  # noqa: BLE001
        log.exception("Alpaca asset lookup failed for query=%s", query)
        return ResolvedSymbol(None, None, error=f"Symbol lookup failed: {exc}",
                               error_code="network")
