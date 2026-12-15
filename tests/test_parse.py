from pathlib import Path

from cljobs.models import Listing
from cljobs.source import parse_areas, parse_posting, parse_search_page, posting_id_from_url

FIX = Path(__file__).parent / "fixtures"


def test_search_page_pairs_rows_with_jsonld():
    rows = parse_search_page((FIX / "search_jjj.html").read_text(), site="boston")
    assert [r.id for r in rows] == ["7801234567", "7801234568", "7801234569", "7801234570"]
    first = rows[0]
    assert first.title == "Warehouse Helper - No Experience Needed"
    assert first.location == "Somerville"
    assert (first.lat, first.lon) == (42.3876, -71.0995)


def test_search_page_falls_back_to_jsonld_urls():
    html = ('<script type="application/ld+json">{"@type":"ItemList","itemListElement":['
            '{"item":{"name":"Dishwasher","url":"https://x.craigslist.org/fbh/d/dishwasher/7000000001.html",'
            '"geo":{"latitude":1,"longitude":2}}}]}</script>')
    rows = parse_search_page(html, site="x")
    assert rows[0].id == "7000000001" and rows[0].lat == 1.0


def test_posting_new_layout():
    base = Listing(id="7801234567", site="boston", title="Warehouse Helper", url="u")
    p = parse_posting((FIX / "posting_new_layout.html").read_text(), base)
    assert p.compensation == "$19/hr"
    assert p.employment_type == "full-time"
    assert "QR Code" not in p.body and "will train you" in p.body
    assert p.posted_at.startswith("2026-12-10")
    assert p.lat == 42.3876


def test_posting_old_layout():
    base = Listing(id="1", site="boston", title="PA", url="u", lat=1.0, lon=2.0)
    p = parse_posting((FIX / "posting_old_layout.html").read_text(), base)
    assert p.compensation == "$900/week"
    assert p.employment_type == "part-time"
    assert (p.lat, p.lon) == (1.0, 2.0)  # no #map: keep search-page coordinates


def test_ids_and_areas():
    assert posting_id_from_url("https://boston.craigslist.org/gbs/lab/d/x/7801234567.html") == "7801234567"
    assert posting_id_from_url("https://www.craigslist.org/view/d/brooklyn-x/1Z6ehVThLq") == "1Z6ehVThLq"
    areas = parse_areas([{"Hostname": "boston", "Latitude": "42.36", "Longitude": "-71.06"}, {"Hostname": "bad"}])
    assert len(areas) == 1 and areas[0].hostname == "boston"
