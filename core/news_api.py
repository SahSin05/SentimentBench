"""
core/news_api.py

Thin wrapper around NewsAPI (newsapi.org) for current/recent financial
news. Never raises uncaught exceptions into the GUI layer - every
failure mode returns a NewsResult with .error set instead.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional

import requests

import config
from logger import get_logger

log = get_logger(__name__)

_ENDPOINT = "https://newsapi.org/v2/everything"


@dataclass
class Article:
    headline: str
    source: str
    published_at: str
    description: Optional[str]
    url: str


@dataclass
class NewsResult:
    articles: List[Article] = field(default_factory=list)
    error: Optional[str] = None
    error_code: Optional[str] = None  # "missing_key" | "invalid_key" | "rate_limit" | "no_results" | "network" | "unknown"

    @property
    def ok(self) -> bool:
        return self.error is None


def fetch_news_for_company(
    company_name: str,
    ticker: Optional[str] = None,
    limit: int = config.NEWS_ARTICLE_LIMIT,
    lookback_days: int = config.NEWS_LOOKBACK_DAYS,
    language: str = config.NEWS_LANGUAGE,
    sort_by: str = "relevancy",
) -> NewsResult:
    if not config.NEWS_API_KEY:
        return NewsResult(error="NewsAPI key is not configured.", error_code="missing_key")

    # Search by company name primarily; OR in the ticker as an
    # alternative match rather than searching only the bare ticker,
    # which tends to under-match financial coverage.
    query_terms = [f'"{company_name}"']
    if ticker and ticker.upper() != company_name.upper():
        query_terms.append(ticker.upper())
    query = " OR ".join(query_terms)

    from_date = (datetime.utcnow() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    params = {
        "q": query,
        "from": from_date,
        "language": language,
        "sortBy": sort_by,
        "pageSize": min(max(limit, 1), 100),
        "apiKey": config.NEWS_API_KEY,
    }

    try:
        resp = requests.get(_ENDPOINT, params=params, timeout=10)
    except requests.exceptions.Timeout:
        return NewsResult(error="NewsAPI request timed out.", error_code="network")
    except requests.exceptions.RequestException as exc:
        log.exception("NewsAPI network error")
        return NewsResult(error=f"Network error contacting NewsAPI: {exc}", error_code="network")

    if resp.status_code == 401:
        return NewsResult(error="NewsAPI key is invalid or expired.", error_code="invalid_key")
    if resp.status_code == 429:
        return NewsResult(error="NewsAPI rate limit reached. Try again later.", error_code="rate_limit")
    if resp.status_code != 200:
        return NewsResult(
            error=f"NewsAPI returned an error (HTTP {resp.status_code}).",
            error_code="unknown",
        )

    try:
        payload = resp.json()
    except ValueError:
        return NewsResult(error="NewsAPI returned an unparsable response.", error_code="unknown")

    raw_articles = payload.get("articles", [])
    if not raw_articles:
        return NewsResult(articles=[], error=None, error_code="no_results")

    articles = []
    for a in raw_articles[:limit]:
        title = a.get("title")
        if not title or title == "[Removed]":
            continue
        articles.append(Article(
            headline=title,
            source=(a.get("source") or {}).get("name", "Unknown"),
            published_at=a.get("publishedAt", ""),
            description=a.get("description"),
            url=a.get("url", ""),
        ))

    if not articles:
        return NewsResult(articles=[], error=None, error_code="no_results")

    log.info("NewsAPI: fetched %d usable articles for %s", len(articles), company_name)
    return NewsResult(articles=articles)


def dedupe_articles(articles: list, jaccard: float = config.NEWS_DEDUPE_JACCARD) -> tuple:
    """Drop syndicated near-duplicates (same story, tiny wording changes,
    different outlet suffix) so one story isn't counted three times in
    the sentiment aggregates. Returns (kept, removed_count)."""
    import re
    kept, seen = [], []
    for a in articles:
        base = re.sub(r"\s+[-|]\s+[^-|]{2,40}$", "", a.headline or "")  # strip " - Outlet"
        toks = set(re.sub(r"[^a-z0-9 ]+", " ", base.lower()).split())
        dup = False
        for other in seen:
            union = len(toks | other)
            if union and len(toks & other) / union >= jaccard:
                dup = True
                break
        if not dup:
            kept.append(a)
            seen.append(toks)
    return kept, len(articles) - len(kept)
