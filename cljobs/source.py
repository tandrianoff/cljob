"""Craigslist as a job source.

Reads what Craigslist already puts in its pages: the no-JS result list and the
schema.org JSON-LD block on search pages, plus the posting body on detail pages.
No headless browser, no proxy rotation. When Craigslist says no (403/429), we stop.

Craigslist's terms of use prohibit automated collection. Keep this low-volume and
personal; don't use it to republish or resell listings.
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Iterable, Protocol

import httpx
from selectolax.lexbor import LexborHTMLParser as HTMLParser, LexborNode as Node

from .geo import haversine_mi
from .models import Listing, Posting

USER_AGENT = "cljobs/0.1 (personal job search; low volume)"
AREAS_URL = "https://reference.craigslist.org/Areas"
SITE_SLACK_MI = 35  # metro center -> edge of that site's coverage, roughly

CATEGORY_JOBS = "jjj"
CATEGORY_GIGS = "ggg"


class CraigslistBlocked(RuntimeError):
    """Craigslist refused the request. Back off; don't route around it."""


class JobSource(Protocol):
    def sites_near(self, lat: float, lon: float, radius_mi: float) -> list[str]: ...
    def search(self, site: str, *, postal: str, radius_mi: int, query: str = "",
               category: str = CATEGORY_JOBS) -> list[Listing]: ...
    def get_posting(self, listing: Listing) -> Posting: ...


@dataclass
class Area:
    hostname: str
    lat: float
    lon: float


class CraigslistSource:
    def __init__(self, *, min_interval: float = 2.5, cache_ttl: float = 900, timeout: float = 20,
                 max_sites: int = 3, client: httpx.Client | None = None):
        self._client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US"},
            timeout=timeout, follow_redirects=True)
        self._min_interval = min_interval
        self._ttl = cache_ttl
        self._last = 0.0
        self._cache: dict[str, tuple[float, str]] = {}
        self._areas: list[Area] | None = None
        self.max_sites = max_sites
        self.requests_made = 0

    # -- HTTP -------------------------------------------------------------
    def _get(self, url: str, params: dict[str, Any] | None = None) -> str:
        key = str(httpx.URL(url, params=params))
        if (hit := self._cache.get(key)) and time.monotonic() - hit[0] < self._ttl:
            return hit[1]
        wait = self._min_interval + random.uniform(0, 1) - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        resp = self._client.get(url, params=params)
        self._last = time.monotonic()
        self.requests_made += 1
        if resp.status_code in (403, 429):
            raise CraigslistBlocked(f"HTTP {resp.status_code} from {resp.url}. Stopping; try again later.")
        resp.raise_for_status()
        self._cache[key] = (time.monotonic(), resp.text)
        return resp.text

    # -- Sites --------------------------------------------------------------
    def areas(self) -> list[Area]:
        if self._areas is None:
            self._areas = parse_areas(json.loads(self._get(AREAS_URL)))
        return self._areas

    def sites_near(self, lat: float, lon: float, radius_mi: float) -> list[str]:
        ranked = sorted((haversine_mi(lat, lon, a.lat, a.lon), a.hostname) for a in self.areas())
        if not ranked:
            raise RuntimeError("Craigslist area list came back empty; pass sites explicitly.")
        near = [host for dist, host in ranked if dist <= radius_mi + SITE_SLACK_MI]
        return (near or [ranked[0][1]])[: self.max_sites]

    # -- Search / detail ----------------------------------------------------
    def search(self, site: str, *, postal: str, radius_mi: int, query: str = "",
               category: str = CATEGORY_JOBS) -> list[Listing]:
        params: dict[str, Any] = {"postal": postal, "search_distance": radius_mi, "bundleDuplicates": 1}
        if query:
            params["query"] = query
        html = self._get(f"https://{site}.craigslist.org/search/{category}", params)
        return parse_search_page(html, site=site, category=category)

    def get_posting(self, listing: Listing) -> Posting:
        return parse_posting(self._get(listing.url), listing)


# ---------------------------------------------------------------------------
# Parsers: pure functions so they can be tested against saved HTML.
# ---------------------------------------------------------------------------

def parse_areas(data: Iterable[dict]) -> list[Area]:
    out = []
    for raw in data:
        d = {k.lower(): v for k, v in raw.items()}
        try:
            out.append(Area(hostname=str(d["hostname"]), lat=float(d["latitude"]), lon=float(d["longitude"])))
        except (KeyError, TypeError, ValueError):
            continue
    return out


_NUMERIC_ID = re.compile(r"/(\d{7,})\.html")


def posting_id_from_url(url: str) -> str:
    if m := _NUMERIC_ID.search(url):
        return m.group(1)
    return url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".html")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _text(node: Node | None) -> str | None:
    if node is None:
        return None
    t = re.sub(r"\s+", " ", node.text(separator=" ")).strip()
    return t or None


def _find_geo(obj: Any) -> tuple[float, float] | None:
    """Depth-first search for a dict holding latitude/longitude."""
    if isinstance(obj, dict):
        if "latitude" in obj and "longitude" in obj:
            try:
                return float(obj["latitude"]), float(obj["longitude"])
            except (TypeError, ValueError):
                return None
        for v in obj.values():
            if (g := _find_geo(v)) is not None:
                return g
    elif isinstance(obj, list):
        for v in obj:
            if (g := _find_geo(v)) is not None:
                return g
    return None


def _find_locality(obj: Any) -> str | None:
    if isinstance(obj, dict):
        if isinstance(obj.get("addressLocality"), str):
            return obj["addressLocality"]
        for v in obj.values():
            if (loc := _find_locality(v)) is not None:
                return loc
    elif isinstance(obj, list):
        for v in obj:
            if (loc := _find_locality(v)) is not None:
                return loc
    return None


def _jsonld_items(tree: HTMLParser) -> list[dict]:
    items: list[dict] = []
    for script in tree.css('script[type="application/ld+json"]'):
        try:
            data = json.loads(script.text())
        except json.JSONDecodeError:
            continue
        for block in data if isinstance(data, list) else [data]:
            if isinstance(block, dict) and block.get("@type") == "ItemList":
                for el in block.get("itemListElement", []):
                    item = el.get("item", el) if isinstance(el, dict) else None
                    if isinstance(item, dict):
                        items.append(item)
    return items


def parse_search_page(html: str, *, site: str, category: str = CATEGORY_JOBS) -> list[Listing]:
    tree = HTMLParser(html)

    # 1) The no-JS result list: titles and URLs.
    rows: list[dict[str, Any]] = []
    for li in tree.css("li.cl-static-search-result"):
        a = li.css_first("a[href]")
        if a is None:
            continue
        title = li.attributes.get("title") or _text(li.css_first(".title")) or _text(a) or ""
        rows.append({"title": title, "url": a.attributes["href"],
                     "location": _text(li.css_first(".location"))})

    # 2) JSON-LD: coordinates (and sometimes URLs).
    items = _jsonld_items(tree)

    if not rows:  # Fall back to JSON-LD alone if the static list is missing.
        rows = [{"title": it.get("name", ""), "url": it.get("url", ""), "location": None}
                for it in items if it.get("url")]

    # Pair JSON-LD with rows: by position when counts match, else by title.
    by_title = {_norm(it.get("name", "")): it for it in items}
    listings = []
    for i, row in enumerate(rows):
        if not row["url"]:
            continue
        item = items[i] if len(items) == len(rows) else by_title.get(_norm(row["title"]))
        geo = _find_geo(item) if item else None
        location = row["location"] or (_find_locality(item) if item else None)
        listings.append(Listing(
            id=posting_id_from_url(row["url"]), site=site, title=row["title"].strip(), url=row["url"],
            category=category, location=location,
            lat=geo[0] if geo else None, lon=geo[1] if geo else None))
    return listings


def parse_posting(html: str, listing: Listing) -> Posting:
    tree = HTMLParser(html)

    body_node = tree.css_first("section#postingbody")
    if body_node is not None:
        for junk in body_node.css(".print-information, .print-qrcode-container"):
            junk.decompose()
    body = body_node.text(separator="\n").strip() if body_node is not None else ""
    body = re.sub(r"\n{3,}", "\n\n", body)

    # Attributes come in two layouts: label/value spans, or "label: <b>value</b>".
    attrs: dict[str, str] = {}
    for attr in tree.css(".attrgroup .attr"):
        label, value = _text(attr.css_first(".labl")), _text(attr.css_first(".valu"))
        if label and value:
            attrs[label.rstrip(":").lower()] = value
    for span in tree.css("p.attrgroup > span"):
        t = _text(span) or ""
        if ":" in t:
            k, v = t.split(":", 1)
            attrs.setdefault(k.strip().lower(), v.strip())

    time_node = tree.css_first("time.date.timeago") or tree.css_first("time[datetime]")
    map_node = tree.css_first("#map")
    lat, lon = listing.lat, listing.lon
    if map_node is not None:
        try:
            lat = float(map_node.attributes.get("data-latitude"))
            lon = float(map_node.attributes.get("data-longitude"))
        except (TypeError, ValueError):
            pass

    base = {k: getattr(listing, k) for k in Listing.model_fields if k not in ("lat", "lon")}
    return Posting(
        **base,
        lat=lat, lon=lon,
        body=body,
        compensation=attrs.get("compensation"),
        employment_type=attrs.get("employment type"),
        posted_at=time_node.attributes.get("datetime") if time_node is not None else None,
        attributes=attrs,
    )
