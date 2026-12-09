"""Web search engine: DuckDuckGo text + news, safe page reading and caching."""

import asyncio
import ipaddress
import logging
import os
import re
import socket
from itertools import zip_longest
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS

from server.tools.cache import allow_request, cache_get, cache_set

logger = logging.getLogger(__name__)

MAX_RESULTS = 8
MAX_NEWS_RESULTS = 5
MAX_PAGES = 3
PAGE_CHARS = 5000
CACHE_TTL = 600
REQUEST_TIMEOUT = 10
SEARCH_TIMEOUT = 10
MAX_REDIRECTS = 3

# Try this many results to find MAX_PAGES that can actually be read.
MAX_PAGE_CANDIDATES = 6

# Sites that load their article text with JavaScript: nothing to read.
SKIP_PAGE_DOMAINS = {"msn.com"}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; NanbanAssistant/1.0)"
}

BLOCKED_DOMAINS = {
    "facebook.com",
    "instagram.com",
    "pinterest.com",
    "tiktok.com",
}

FILLER_WORDS = {
    "yaru", "yaaru", "enna", "epdi", "eppadi",
    "sollu", "sollunga", "please", "pa", "bro",
    "current", "latest", "today", "now", "ipa", "ippo",
}

TAMIL_TRANSLATIONS = {
    "tamilnadu": "Tamil Nadu",
    "madurai": "Madurai",
    "chennai": "Chennai",
}


def normalize_query(query: str) -> str:
    """Convert common Tanglish search terms into a cleaner query."""
    query = " ".join(str(query).strip().split())

    words = query.split()
    cleaned = []

    for word in words:
        lower = word.lower().strip("?!.,")
        if lower in FILLER_WORDS:
            continue

        cleaned.append(TAMIL_TRANSLATIONS.get(lower, word))

    return " ".join(cleaned).strip()


def build_queries(query: str) -> list[str]:
    """Create original and simplified search queries."""
    original = " ".join(str(query).split())
    normalized = normalize_query(original)

    candidates = [
        original,
        normalized,
        f"{normalized} latest news",
    ]

    unique = []
    for item in candidates:
        item = item.strip()
        if item and item.lower() not in [x.lower() for x in unique]:
            unique.append(item)

    return unique[:3]


def is_public_host(host: str) -> bool:
    """Reject localhost, private and reserved IP addresses."""
    try:
        addresses = socket.getaddrinfo(
            host, None, type=socket.SOCK_STREAM
        )

        for result in addresses:
            ip = ipaddress.ip_address(result[4][0])

            if not ip.is_global:
                return False

        return bool(addresses)

    except (OSError, ValueError):
        return False


async def is_safe_url(url: str) -> bool:
    """Basic SSRF protection for URLs before fetching."""
    try:
        parsed = urlparse(url)

        if parsed.scheme != "https":
            return False

        host = parsed.hostname

        if not host:
            return False

        if parsed.username or parsed.password:
            return False

        if any(
            host == domain or host.endswith("." + domain)
            for domain in BLOCKED_DOMAINS
        ):
            return False

        return await asyncio.to_thread(is_public_host, host)

    except Exception:
        return False


def search_ddgs(query: str) -> list[dict]:
    """Run synchronous DuckDuckGo text search."""
    try:
        return list(
            DDGS().text(
                query,
                max_results=MAX_RESULTS,
            )
        )
    except Exception as exc:
        logger.warning("DDGS search failed for '%s': %s", query, exc)
        return []


def search_news(query: str) -> list[dict]:
    """Run synchronous DuckDuckGo news search (results carry dates)."""
    try:
        return list(
            DDGS().news(
                query,
                max_results=MAX_NEWS_RESULTS,
            )
        )
    except Exception as exc:
        logger.warning("DDGS news search failed for '%s': %s", query, exc)
        return []


async def fetch_page(client: httpx.AsyncClient, url: str):
    """GET a page, following redirects manually.

    Every hop is checked with is_safe_url, so a public site cannot
    redirect us to an internal address (SSRF).
    """
    for _ in range(MAX_REDIRECTS + 1):
        if not await is_safe_url(url):
            return None

        response = await client.get(
            url,
            follow_redirects=False,
            timeout=REQUEST_TIMEOUT,
        )

        if response.is_redirect:
            location = response.headers.get("location")

            if not location:
                return None

            url = str(httpx.URL(url).join(location))
            continue

        return response

    return None


async def read_page(client: httpx.AsyncClient, url: str) -> str:
    """Read useful text from a public webpage."""
    try:
        response = await fetch_page(client, url)

        if response is None or response.status_code != 200:
            return ""

        content_type = response.headers.get("content-type", "")

        if "text/html" not in content_type.lower():
            return ""

        soup = BeautifulSoup(response.text, "html.parser")

        for element in soup(
            ["script", "style", "nav", "footer", "header", "noscript"]
        ):
            element.decompose()

        text = " ".join(soup.stripped_strings)

        return text[:PAGE_CHARS]

    except Exception as exc:
        logger.debug("Page reading failed for %s: %s", url, exc)
        return ""


def clean_result(item: dict) -> dict | None:
    """Keep only useful search result fields."""
    title = str(item.get("title") or "").strip()
    url = str(item.get("href") or item.get("url") or "").strip()
    snippet = str(item.get("body") or item.get("snippet") or "").strip()

    if not title or not url:
        return None

    parsed = urlparse(url)

    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None

    # News results carry a publication date: keep it so the LLM can
    # tell fresh reports from stale ones.
    date = str(item.get("date") or "").strip()

    if date:
        short = date[:10] if re.match(r"\d{4}-\d{2}-\d{2}", date) else date[:16]
        snippet = f"[{short}] {snippet}"

    return {
        "title": title[:300],
        "url": url,
        "snippet": snippet[:1500],
    }


TAVILY_URL = "https://api.tavily.com/search"
TAVILY_TIMEOUT = 25


async def tavily_request(client, api_key, query, topic):
    """One Tavily search (1 credit). Returns a list of raw result dicts."""
    payload = {
        "query": query,
        "search_depth": "basic",
        "topic": topic,
        "max_results": MAX_RESULTS,
        "include_raw_content": "text",
    }

    try:
        response = await client.post(
            TAVILY_URL,
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
        )
    except Exception as exc:
        logger.warning("Tavily %s request failed: %s", topic, exc)
        return []

    if response.status_code != 200:
        logger.warning(
            "Tavily %s returned HTTP %s: %s",
            topic,
            response.status_code,
            response.text[:200],
        )
        return []

    try:
        data = response.json()
    except ValueError:
        logger.warning("Tavily %s returned invalid JSON", topic)
        return []

    return [item for item in data.get("results") or [] if isinstance(item, dict)]


async def search_tavily(query: str, fresh: bool) -> dict | None:
    """Search with Tavily (results plus page text in one call).

    Returns None when TAVILY_API_KEY is not set or nothing came back, so
    the caller can fall back to DuckDuckGo.

    Normal questions use one "general" search (1 credit). Fresh questions
    also run a "news" search (2 credits in total) and the two result lists
    are interleaved, so reference pages (a list of ministers) and recent
    reports (what happened yesterday) both reach the model.
    """
    api_key = os.getenv("TAVILY_API_KEY", "").strip()

    if not api_key:
        return None

    topics = ["general", "news"] if fresh else ["general"]

    async with httpx.AsyncClient(timeout=TAVILY_TIMEOUT) as client:
        lists = await asyncio.gather(
            *[tavily_request(client, api_key, query, topic) for topic in topics]
        )

    results = []
    pages = []
    seen_urls = set()

    for group in zip_longest(*[items for items in lists if items]):
        for item in group:
            if not item:
                continue

            cleaned = clean_result({
                "title": item.get("title"),
                "url": item.get("url"),
                "body": item.get("content"),
                "date": item.get("published_date"),
            })

            if not cleaned or cleaned["url"] in seen_urls:
                continue

            seen_urls.add(cleaned["url"])
            results.append(cleaned)

            raw = str(item.get("raw_content") or "").strip()

            if raw and len(pages) < MAX_PAGES:
                pages.append({
                    "title": cleaned["title"],
                    "url": cleaned["url"],
                    "content": raw[:PAGE_CHARS],
                })

    if not results:
        return None

    return {"results": results[:MAX_RESULTS], "pages": pages}


def is_readable_site(url: str) -> bool:
    """False for sites whose text is loaded by JavaScript."""
    host = urlparse(url).hostname or ""

    return not any(
        host == domain or host.endswith("." + domain)
        for domain in SKIP_PAGE_DOMAINS
    )


async def search_web(query: str, fresh: bool = False) -> dict:
    """Search the web and read selected pages.

    fresh=True also searches dated news (for recent events). Timeless
    questions use text results only, which find reference pages.
    """
    query = " ".join(str(query).split())

    if not query:
        return {"results": [], "pages": [], "error": "Empty search query"}

    cache_key = f"web:{int(fresh)}:{query.lower()}"

    cached = await cache_get(cache_key)
    if cached is not None:
        return cached

    if not await allow_request("web_search", limit=20, window=60):
        return {
            "results": [],
            "pages": [],
            "error": "Search rate limit reached. Try again later.",
        }

    # Tavily first (reliable, returns page text). If it is not configured
    # or fails, the DuckDuckGo search below is used instead.
    tavily = await search_tavily(query, fresh)

    if tavily:
        output = {
            "results": tavily["results"],
            "pages": tavily["pages"],
            "error": None,
        }

        await cache_set(cache_key, output, ttl=CACHE_TTL)

        return output

    queries = build_queries(query)
    results = []
    seen_urls = set()

    def add_results(found):
        for item in found:
            result = clean_result(item)

            if not result or result["url"] in seen_urls:
                continue

            seen_urls.add(result["url"])
            results.append(result)

    # Text search always runs. Dated news is added only for fresh topics,
    # and both run at the same time.
    searches = [
        asyncio.wait_for(
            asyncio.to_thread(search_ddgs, queries[0]),
            timeout=SEARCH_TIMEOUT,
        )
    ]

    if fresh:
        searches.append(
            asyncio.wait_for(
                asyncio.to_thread(search_news, queries[0]),
                timeout=SEARCH_TIMEOUT,
            )
        )

    outcomes = await asyncio.gather(*searches, return_exceptions=True)

    found_lists = []

    for outcome in outcomes:
        if isinstance(outcome, list):
            found_lists.append(outcome)
        else:
            logger.warning("Search failed for '%s': %r", queries[0], outcome)

    # Interleave (text, news, text, news, ...) so reference pages and
    # recent reports both stay near the top.
    for group in zip_longest(*found_lists):
        add_results([item for item in group if item])

    # Simplified queries are only tried when the first round found little.
    for search_query in queries[1:]:
        if len(results) >= 5:
            break

        try:
            found = await asyncio.wait_for(
                asyncio.to_thread(search_ddgs, search_query),
                timeout=SEARCH_TIMEOUT,
            )
        except asyncio.TimeoutError:
            logger.warning("Search timeout: %s", search_query)
            continue

        add_results(found)

    if not results:
        return {
            "results": [],
            "pages": [],
            "error": "No search results found. Search provider may be unavailable.",
        }

    # Try several results and keep the first pages that can really be
    # read, instead of giving up when the top 3 are unreadable.
    candidates = [
        item for item in results if is_readable_site(item["url"])
    ][:MAX_PAGE_CANDIDATES]

    async with httpx.AsyncClient(
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
    ) as client:
        page_texts = await asyncio.gather(
            *[read_page(client, item["url"]) for item in candidates]
        )

    pages = []

    for result, content in zip(candidates, page_texts):
        if content:
            pages.append({
                "title": result["title"],
                "url": result["url"],
                "content": content,
            })

        if len(pages) >= MAX_PAGES:
            break

    output = {
        "results": results[:MAX_RESULTS],
        "pages": pages,
        "error": None,
    }

    await cache_set(cache_key, output, ttl=CACHE_TTL)

    return output