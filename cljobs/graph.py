"""The deterministic pipeline, as a LangGraph StateGraph.

resolve -> search -> dedupe -> prefilter -> fetch_details -> classify -> rank

The LLM is used in exactly one node (classify). Everything else is plain code,
so a run costs a known number of Craigslist requests and LLM calls.
"""
from __future__ import annotations

import operator
import re
from typing import Annotated, Any, Callable, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from .classify import Classifier
from .geo import haversine_mi, resolve_location
from .heuristics import SEVERE, check_body, check_title, scam_signals
from .models import Assessment, Listing, Origin, Posting
from .source import CATEGORY_GIGS, CATEGORY_JOBS, CraigslistBlocked, JobSource

RISK_ORDER = {"low": 0, "medium": 1, "high": 2}


class JobSearchState(TypedDict, total=False):
    # inputs
    location: str
    radius_mi: int
    query: str
    include_gigs: bool
    max_details: int
    sites: list[str]            # optional override of the auto-picked Craigslist sites
    # working state
    origin: Origin
    listings: list[Listing]
    candidates: list[Listing]
    scores: dict[str, int]
    postings: list[Posting]
    assessments: dict[str, Assessment]
    blocked: bool
    # outputs
    results: list[dict[str, Any]]
    stats: dict[str, int]
    notes: Annotated[list[str], operator.add]


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def build_graph(source: JobSource, classifier: Classifier,
                geocoder: Callable[[str], Origin] = resolve_location):

    def resolve(state: JobSearchState) -> dict:
        origin = geocoder(state["location"])
        sites = state.get("sites") or source.sites_near(origin.lat, origin.lon, state["radius_mi"])
        return {"origin": origin, "sites": sites,
                "notes": [f"Searching {', '.join(sites)} within {state['radius_mi']} mi of {origin.label} ({origin.postal})"]}

    def search(state: JobSearchState) -> dict:
        cats = [CATEGORY_JOBS] + ([CATEGORY_GIGS] if state.get("include_gigs") else [])
        listings: list[Listing] = []
        notes: list[str] = []
        for site in state["sites"]:
            for cat in cats:
                try:
                    listings += source.search(site, postal=state["origin"].postal,
                                              radius_mi=state["radius_mi"],
                                              query=state.get("query", ""), category=cat)
                except CraigslistBlocked as e:
                    return {"listings": listings, "blocked": True, "notes": notes + [str(e)]}
                except httpx.HTTPError as e:
                    notes.append(f"{site}/{cat}: {e}")
        return {"listings": listings, "notes": notes}

    def dedupe(state: JobSearchState) -> dict:
        o, radius = state["origin"], state["radius_mi"]
        seen_ids, seen_keys, kept = set(), set(), []
        too_far = 0
        for item in state.get("listings", []):
            if item.lat is not None and item.lon is not None:
                item = item.model_copy(update={"distance_mi": round(haversine_mi(o.lat, o.lon, item.lat, item.lon), 1)})
                if item.distance_mi > radius * 1.1:  # small slack for geotag fuzz
                    too_far += 1
                    continue
            key = (_norm_title(item.title), (item.location or "").lower())
            if item.id in seen_ids or key in seen_keys:
                continue
            seen_ids.add(item.id)
            seen_keys.add(key)
            kept.append(item)
        return {"listings": kept,
                "stats": {"found": len(state.get("listings", [])), "unique": len(kept), "too_far": too_far}}

    def prefilter(state: JobSearchState) -> dict:
        scores, keep, rejected = {}, [], 0
        for item in state["listings"]:
            chk = check_title(item.title)
            if chk.reject:
                rejected += 1
                continue
            scores[item.id] = chk.score
            keep.append(item)
        keep.sort(key=lambda l: (-scores[l.id], l.distance_mi if l.distance_mi is not None else 1e9))
        limit = state.get("max_details", 25)
        return {"candidates": keep[:limit], "scores": scores,
                "stats": {**state["stats"], "title_rejected": rejected, "over_detail_limit": max(0, len(keep) - limit)}}

    def fetch_details(state: JobSearchState) -> dict:
        postings, scores, rejected, notes = [], dict(state["scores"]), 0, []
        for item in state["candidates"]:
            try:
                p = source.get_posting(item)
            except CraigslistBlocked as e:
                notes.append(str(e) + f" Kept the {len(postings)} postings fetched so far.")
                break
            except httpx.HTTPError as e:
                notes.append(f"{item.url}: {e}")
                continue
            chk = check_body(p.body)
            if chk.reject:
                rejected += 1
                continue
            scores[p.id] = scores.get(p.id, 0) + chk.score
            postings.append(p)
        return {"postings": postings, "scores": scores, "notes": notes,
                "stats": {**state["stats"], "detail_fetched": len(postings) + rejected, "body_rejected": rejected}}

    def classify(state: JobSearchState) -> dict:
        postings = state.get("postings", [])
        if not postings:
            return {"assessments": {}}
        hints = {p.id: scam_signals(f"{p.title}\n{p.compensation or ''}\n{p.body}") for p in postings}
        assessments = {}
        for a in classifier(postings, hints):
            if SEVERE & set(hints.get(a.id, [])) and a.scam_risk == "low":
                a = a.model_copy(update={"scam_risk": "medium",
                                         "scam_signals": a.scam_signals + ["regex: " + ", ".join(sorted(SEVERE & set(hints[a.id])))]})
            assessments[a.id] = a
        return {"assessments": assessments}

    def rank(state: JobSearchState) -> dict:
        by_id = {p.id: p for p in state.get("postings", [])}
        results, scams, not_entry = [], 0, 0
        for pid, a in state.get("assessments", {}).items():
            p = by_id[pid]
            if a.scam_risk == "high":
                scams += 1
                continue
            if not a.entry_level:
                not_entry += 1
                continue
            results.append({
                "title": p.title, "url": p.url, "location": p.location, "distance_mi": p.distance_mi,
                "compensation": p.compensation, "employment_type": p.employment_type, "posted_at": p.posted_at,
                "summary": a.summary, "confidence": round(a.confidence, 2), "evidence": a.evidence,
                "scam_risk": a.scam_risk, "scam_signals": a.scam_signals,
            })
        results.sort(key=lambda r: (RISK_ORDER[r["scam_risk"]], -r["confidence"],
                                    r["distance_mi"] if r["distance_mi"] is not None else 1e9))
        return {"results": results,
                "stats": {**state.get("stats", {}), "matches": len(results),
                          "scams_dropped": scams, "not_entry_level": not_entry}}

    def after_search(state: JobSearchState) -> str:
        return "dedupe" if state.get("listings") else "rank"

    g = StateGraph(JobSearchState)
    for name, fn in [("resolve", resolve), ("search", search), ("dedupe", dedupe), ("prefilter", prefilter),
                     ("fetch_details", fetch_details), ("classify", classify), ("rank", rank)]:
        g.add_node(name, fn)
    g.add_edge(START, "resolve")
    g.add_edge("resolve", "search")
    g.add_conditional_edges("search", after_search, ["dedupe", "rank"])
    g.add_edge("dedupe", "prefilter")
    g.add_edge("prefilter", "fetch_details")
    g.add_edge("fetch_details", "classify")
    g.add_edge("classify", "rank")
    g.add_edge("rank", END)
    return g.compile()


def run_search(graph, location: str, radius_mi: int = 10, *, query: str = "",
               include_gigs: bool = False, max_details: int = 25, sites: list[str] | None = None) -> JobSearchState:
    state: JobSearchState = {"location": location, "radius_mi": radius_mi, "query": query,
                             "include_gigs": include_gigs, "max_details": max_details, "notes": []}
    if sites:
        state["sites"] = sites
    return graph.invoke(state)
