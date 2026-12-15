"""Prompt selection and title-pick handling, with a scripted model instead of a real one."""
from cljobs import classify
from cljobs.models import Listing, TitlePick, TitlePicks


def test_prompt_follows_job_type():
    entry, custom = classify.system_prompt(""), classify.system_prompt("dog {walking}")
    assert "ENTRY-LEVEL" in entry and "<wanted>" not in entry
    assert "<wanted>dog {walking}</wanted>" in custom and "ENTRY-LEVEL" not in custom
    assert "scam_risk" in entry and "scam_risk" in custom


def test_title_picker_maps_numbers_across_batches(monkeypatch):
    replies = iter([
        TitlePicks(picks=[TitlePick(number=2, fit=3), TitlePick(number=99, fit=3)]),  # 99 is made up
        TitlePicks(picks=[TitlePick(number=1, fit=1)]),
    ])

    class FakeLLM:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return next(replies)

    monkeypatch.setattr(classify, "init_chat_model", lambda *a, **k: FakeLLM())
    listings = [Listing(id=i, site="boston", title=i, url="") for i in "abc"]
    assert classify.make_title_picker("fake", batch_size=2)(listings, "x") == {"b": 3, "c": 1}
