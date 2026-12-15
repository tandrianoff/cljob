"""End-to-end through the graph with a fake source and a stub classifier: no network, no LLM."""
from pathlib import Path

from cljobs.classify import cached
from cljobs.graph import build_graph, run_search
from cljobs.models import Assessment, Origin
from cljobs.source import CraigslistBlocked, parse_posting, parse_search_page

FIX = Path(__file__).parent / "fixtures"
POSTINGS = {
    "7801234567": "posting_new_layout.html",
    "7801234569": "posting_old_layout.html",
}


class FakeSource:
    def __init__(self, block_details=False):
        self.block_details = block_details
        self.detail_calls = []

    def sites_near(self, lat, lon, radius_mi):
        return ["boston"]

    def search(self, site, *, postal, radius_mi, query="", category="jjj"):
        return parse_search_page((FIX / "search_jjj.html").read_text(), site=site, category=category)

    def get_posting(self, listing):
        self.detail_calls.append(listing.id)
        if self.block_details:
            raise CraigslistBlocked("HTTP 403")
        name = POSTINGS.get(listing.id, "posting_new_layout.html")
        return parse_posting((FIX / name).read_text(), listing)


def stub_classifier(postings, hints):
    out = []
    for p in postings:
        scammy = "check_deposit" in hints.get(p.id, [])
        out.append(Assessment(id=p.id, entry_level=True, confidence=0.9, evidence=["no experience"],
                              scam_risk="high" if scammy else "low", scam_signals=hints.get(p.id, []),
                              summary=p.title))
    return out


def geocoder(_):
    return Origin(lat=42.3736, lon=-71.1097, postal="02139", label="Cambridge, MA")


def test_pipeline():
    src = FakeSource()
    state = run_search(build_graph(src, stub_classifier, geocoder=geocoder), "02139", 10)
    titles = [r["title"] for r in state["results"]]
    assert titles == ["Warehouse Helper - No Experience Needed"]
    s = state["stats"]
    assert s["too_far"] == 1          # Providence is ~40 mi away
    assert s["title_rejected"] == 1   # Senior Software Engineer
    assert s["scams_dropped"] == 1    # the check-deposit personal assistant
    assert "7801234568" not in src.detail_calls  # rejected titles never cost a request


def test_regex_escalates_low_llm_risk():
    def naive(postings, hints):
        return [Assessment(id=p.id, entry_level=True, confidence=0.8, evidence=[], scam_risk="low",
                           summary=p.title) for p in postings]
    state = run_search(build_graph(FakeSource(), naive, geocoder=geocoder), "02139", 10)
    pa = next(r for r in state["results"] if "Personal Assistant" in r["title"])
    assert pa["scam_risk"] == "medium"
    assert state["results"][-1] is pa  # medium risk sorts after low


def test_blocked_stops_cleanly():
    state = run_search(build_graph(FakeSource(block_details=True), stub_classifier, geocoder=geocoder), "02139", 10)
    assert state["results"] == []
    assert any("403" in n for n in state["notes"])


def test_cached_classifier_skips_seen():
    calls = []
    def counting(postings, hints):
        calls.append(len(postings))
        return stub_classifier(postings, hints)
    graph = build_graph(FakeSource(), cached(counting), geocoder=geocoder)
    run_search(graph, "02139", 10)
    run_search(graph, "02139", 10)
    assert calls == [2]
