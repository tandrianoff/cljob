"""Smoke test against the real site. Run with:  pytest -m live
If this fails while the offline tests pass, Craigslist changed its markup:
save a real search page and posting into tests/fixtures and update the parsers."""
import pytest

from cljobs.source import CraigslistSource


@pytest.mark.live
def test_live_search_and_posting():
    src = CraigslistSource()
    rows = src.search("boston", postal="02139", radius_mi=10)
    assert rows, "no rows parsed: selectors or JSON-LD shape probably changed"
    assert sum(r.lat is not None for r in rows) > len(rows) // 2, "geo pairing failed"
    p = src.get_posting(rows[0])
    assert len(p.body) > 40
