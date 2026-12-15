"""End-to-end through the graph with a fake source and a stub classifier: no network, no LLM."""
from pathlib import Path

from cljobs.classify import cached
from cljobs.graph import build_graph, normalize_job_type, run_search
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


def stub_classifier(postings, hints, job_type=""):
    out = []
    for p in postings:
        scammy = "check_deposit" in hints.get(p.id, [])
        out.append(Assessment(id=p.id, matches=True, confidence=0.9, evidence=["no experience"],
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
    def naive(postings, hints, job_type):
        return [Assessment(id=p.id, matches=True, confidence=0.8, evidence=[], scam_risk="low",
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
    def counting(postings, hints, job_type):
        calls.append(len(postings))
        return stub_classifier(postings, hints, job_type)
    graph = build_graph(FakeSource(), cached(counting), geocoder=geocoder)
    run_search(graph, "02139", 10)
    run_search(graph, "02139", 10)
    assert calls == [2]


def test_job_type_uses_shortlist_not_entry_level_rules():
    src, asked = FakeSource(), []

    def picker(listings, job_type):
        asked.append(job_type)
        return {"7801234568": 3}  # Senior Software Engineer, which the entry-level rules reject

    graph = build_graph(src, stub_classifier, geocoder=geocoder, title_picker=picker)
    state = run_search(graph, "02139", 10, job_type="senior  software jobs")
    assert asked == ["senior software jobs"]
    assert src.detail_calls == ["7801234568"]  # only shortlisted titles cost a request
    assert len(state["results"]) == 1


def test_shortlist_opens_best_fit_first():
    src = FakeSource()
    graph = build_graph(src, stub_classifier, geocoder=geocoder,
                        title_picker=lambda ls, _: {l.id: 3 if l.id == "7801234569" else 1 for l in ls})
    state = run_search(graph, "02139", 10, job_type="assistant", max_details=1)
    assert src.detail_calls == ["7801234569"]
    assert state["stats"]["over_detail_limit"] > 0


def test_asking_for_entry_level_by_name_uses_the_default():
    assert normalize_job_type("Entry level jobs") == normalize_job_type("entry-level") == ""
    assert normalize_job_type("entry level warehouse") == "entry level warehouse"


def test_cache_is_per_job_type():
    calls = []
    def counting(postings, hints, job_type):
        calls.append(job_type)
        return stub_classifier(postings, hints, job_type)
    graph = build_graph(FakeSource(), cached(counting), geocoder=geocoder,
                        title_picker=lambda ls, _: {l.id: 2 for l in ls})
    for job_type in ("", "driving", "driving"):
        run_search(graph, "02139", 10, job_type=job_type)
    assert calls == ["", "driving"]
