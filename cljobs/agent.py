"""Conversational ReAct layer on top of the pipeline.

The agent doesn't scrape row by row. Its main tool runs the whole graph, and the
other tools let it drill into a posting or re-check a few. That keeps tool output
small and the number of Craigslist requests bounded.
"""
from __future__ import annotations

import json

from langchain.agents import create_agent
from langchain_core.tools import tool

from .classify import DEFAULT_MODEL, Classifier, cached, make_llm_classifier
from .geo import resolve_location
from .graph import build_graph, run_search
from .heuristics import scam_signals
from .models import Listing, Posting
from .source import CraigslistSource, JobSource, posting_id_from_url

AGENT_PROMPT = """\
You help people find entry-level jobs on Craigslist near them.

- Use find_entry_level_jobs for any new search or changed location/radius/keywords. It already
  filters, de-duplicates, checks for scams and ranks results. Don't call it repeatedly with
  small wording changes; ask the user what they want instead.
- Use get_posting when the user asks about one job (full text, pay, how to apply).
- Present results as a short list: title, place and distance, pay if known, one-line summary,
  link. Mention any medium scam risk plainly. Never recommend a high-risk posting.
- If the tool reports Craigslist blocked requests, tell the user and stop; don't retry.
- Remind users never to pay a fee, deposit a check, or give bank details to get a job."""


def build_tools(source: JobSource, classifier: Classifier, geocoder=resolve_location):
    graph = build_graph(source, classifier, geocoder=geocoder)
    seen: dict[str, Posting] = {}

    @tool
    def find_entry_level_jobs(location: str, radius_mi: int = 10, query: str = "",
                              include_gigs: bool = False) -> str:
        """Find entry-level Craigslist jobs near a location.

        Args:
            location: 5-digit US ZIP code or 'City, ST'.
            radius_mi: search radius in miles (1-100).
            query: optional keywords, e.g. 'warehouse' or 'barista'. Leave empty for all jobs.
            include_gigs: also search the gigs section (short-term/one-off work).
        """
        radius_mi = max(1, min(int(radius_mi), 100))
        state = run_search(graph, location, radius_mi, query=query, include_gigs=include_gigs)
        for p in state.get("postings", []):
            seen[p.url] = p
        return json.dumps({"notes": state.get("notes", []), "stats": state.get("stats", {}),
                           "results": state.get("results", [])[:15]}, default=str)

    @tool
    def get_posting(url: str) -> str:
        """Full text and details of one Craigslist posting, by its URL."""
        p = seen.get(url) or source.get_posting(
            Listing(id=posting_id_from_url(url), site="", title="", url=url))
        seen[url] = p
        return json.dumps({"title": p.title, "compensation": p.compensation,
                           "employment_type": p.employment_type, "posted_at": p.posted_at,
                           "attributes": p.attributes, "scam_regex_hits": scam_signals(p.body),
                           "body": p.body[:4000]}, default=str)

    return [find_entry_level_jobs, get_posting]


def build_agent(model=DEFAULT_MODEL, source: JobSource | None = None,
                classifier: Classifier | None = None, geocoder=resolve_location):
    source = source or CraigslistSource()
    classifier = cached(classifier or make_llm_classifier())
    return create_agent(model, tools=build_tools(source, classifier, geocoder), system_prompt=AGENT_PROMPT)
