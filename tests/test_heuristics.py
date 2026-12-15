from cljobs.heuristics import check_body, check_title, max_years_required, scam_signals


def test_titles():
    assert check_title("Senior Software Engineer").reject
    assert not check_title("Assistant Manager Trainee").reject  # ambiguous: keep for the LLM
    assert check_title("Warehouse Helper - No Experience Needed").score > 0


def test_years():
    assert max_years_required("Requires 3+ years of experience in sales") == 3
    assert max_years_required("2-4 yrs exp preferred") == 2
    assert max_years_required("Open 7 days a week") is None
    assert check_body("Minimum 5 years experience required.").reject
    assert not check_body("5 years experience a plus, but we will train the right person").reject


def test_scams():
    text = ("Personal assistant for an executive who travels abroad. No experience needed. "
            "Deposit the check with mobile deposit, then buy gift cards. $50/hr. Contact on WhatsApp.")
    hits = set(scam_signals(text))
    assert {"check_deposit", "gift_cards", "off_platform_chat", "absent_boss_assistant",
            "pay_too_high_for_no_experience"} <= hits
    assert scam_signals("Line cook, $19/hr, will train. Apply in person.") == []
