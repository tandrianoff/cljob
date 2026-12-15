"""Conversational ReAct layer on top of the pipeline.

The agent doesn't scrape row by row. Its main tool runs the whole graph, and the
other tools let it drill into a posting or re-check a few. That keeps tool output
small and the number of Craigslist requests bounded.
"""
from __future__ import annotations

import json

from langchain.agents import create_agent
from langchain_core.tools import tool

from .classify import DEFAULT_MODEL, Classifier, TitlePicker, cached, make_llm_classifier, make_title_picker
from .geo import resolve_location
from .graph import build_graph, run_search
from .heuristics import scam_signals
from .models import Listing, Posting
from .source import CraigslistSource, JobSource, posting_id_from_url

AGENT_PROMPT = """\
You help people find jobs on Craigslist near them.

- Use find_jobs for any new search or changed location/radius/job type/keywords. It finds
  entry-level jobs unless you pass job_type, so pass the user's own description when they want
  something else. If they want entry-level work of some kind, say both in job_type. It already
  filters, de-duplicates, checks for scams and ranks results. Don't call it repeatedly with
  small wording changes; ask the user what they want instead.
- Use get_posting when the user asks about one job (full text, pay, how to apply).
- Present results as a short list: title, place and distance, pay if known, one-line summary,
  link. Mention any medium scam risk plainly. Never recommend a high-risk posting.
- If the tool reports Craigslist blocked requests, tell the user and stop; don't retry.
- Remind users never to pay a fee, deposit a check, or give bank details to get a job."""


def build_tools(source: JobSource, classifier: Classifier, geocoder=resolve_location,
                title_picker: TitlePicker | None = None):
    graph = build_graph(source, classifier, geocoder=geocoder, title_picker=title_picker)
    seen: dict[str, Posting] = {}

    @tool
    def find_jobs(location: str, job_type: str = "", radius_mi: int = 10, query: str = "",
                  include_gigs: bool = False) -> str:
        """Find Craigslist jobs near a location: entry-level ones, or a described type.

        Args:
            location: 5-digit US ZIP code or 'City, ST'.
            job_type: the kind of job wanted, in plain words, e.g. 'outdoor work, no customer
                service'. Leave empty for entry-level jobs.
            radius_mi: search radius in miles (1-100).
            query: optional keywords every posting must contain, e.g. 'warehouse'. Usually empty.
            include_gigs: also search the gigs section (short-term/one-off work).
        """
        radius_mi = max(1, min(int(radius_mi), 100))
        state = run_search(graph, location, radius_mi, query=query, job_type=job_type,
                           include_gigs=include_gigs)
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

    return [find_jobs, get_posting]


def build_agent(model=DEFAULT_MODEL, source: JobSource | None = None,
                classifier: Classifier | None = None, geocoder=resolve_location,
                title_picker: TitlePicker | None = None):
    source = source or CraigslistSource()
    classifier = cached(classifier or make_llm_classifier())
    title_picker = title_picker or make_title_picker()
    return create_agent(model, tools=build_tools(source, classifier, geocoder, title_picker), system_prompt=AGENT_PROMPT)
