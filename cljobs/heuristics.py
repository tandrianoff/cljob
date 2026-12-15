"""Cheap regex passes that run before (and alongside) the LLM.

Their job is to save tokens and catch obvious scam patterns, not to be the final
word: the LLM sees the regex scam hits as hints and can dismiss them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

I = re.IGNORECASE

SENIOR_TITLE = re.compile(
    r"\b(senior|sr\.?|lead|principal|staff|manager|director|head of|supervisor|superintendent|architect|vp)\b", I)

ENTRY = re.compile(
    r"\b(entry[- ]level|no experience|no exp(erience)? (needed|required|necessary)|will train|"
    r"training provided|paid training|on[- ]the[- ]job training|trainee|apprentice|junior|jr\.?|"
    r"intern(ship)?|helper|beginners? welcome|first job|students? welcome)\b", I)

# "3+ years of experience", "2-4 yrs exp", "minimum 5 years experience"
YEARS_REQUIRED = re.compile(
    r"(?:minimum|min\.?|at least)?\s*(\d{1,2})\s*\+?\s*(?:-|to)?\s*(?:\d{1,2})?\s*(?:years?|yrs?)"
    r"(?:\s+of)?[^.\n]{0,30}?\b(?:experience|exp)\b", I)

LICENSE_REQUIRED = re.compile(
    r"\b(CDL(?:[- ]?[AB])?|RN|LPN|journeyman|master (electrician|plumber)|licensed (electrician|plumber)|"
    r"must (have|hold) (a |an )?(valid )?(\w+ )?(license|certification))\b", I)


@dataclass
class TitleCheck:
    reject: bool
    score: int
    reasons: list[str] = field(default_factory=list)


def check_title(title: str) -> TitleCheck:
    entry, senior = ENTRY.search(title), SENIOR_TITLE.search(title)
    # "Assistant Manager" and "Lead Trainee" are ambiguous: senior word + entry word -> keep.
    if senior and not entry:
        return TitleCheck(True, -5, [f"senior title: {senior.group(0)!r}"])
    score, reasons = 0, []
    if entry:
        score += 3
        reasons.append(f"entry signal in title: {entry.group(0)!r}")
    return TitleCheck(False, score, reasons)


def max_years_required(text: str) -> int | None:
    years = [int(m.group(1)) for m in YEARS_REQUIRED.finditer(text)]
    return max(years) if years else None


@dataclass
class BodyCheck:
    reject: bool
    score: int
    reasons: list[str] = field(default_factory=list)


def check_body(text: str) -> BodyCheck:
    score, reasons = 0, []
    entry_hits = {m.group(0).lower() for m in ENTRY.finditer(text)}
    if entry_hits:
        score += 2 + min(len(entry_hits), 3)
        reasons.append("entry signals: " + ", ".join(sorted(entry_hits)[:3]))
    years = max_years_required(text)
    if years is not None and years >= 3 and not entry_hits:
        return BodyCheck(True, score - 5, reasons + [f"asks for {years}+ years of experience"])
    if years is not None and years >= 2:
        score -= 2
        reasons.append(f"mentions {years} years of experience")
    if (lic := LICENSE_REQUIRED.search(text)):
        score -= 2
        reasons.append(f"license/cert: {lic.group(0)!r}")
    return BodyCheck(False, score, reasons)


# ---------------------------------------------------------------------------
# Scam signals
# ---------------------------------------------------------------------------

SCAM_PATTERNS: dict[str, re.Pattern] = {
    "check_deposit": re.compile(r"(mobile|remote) deposit|deposit (a|the|this) check|cash(ing)? (a |the )?check|send (you )?a check", I),
    "gift_cards": re.compile(r"gift ?cards?|itunes cards?|google play cards?", I),
    "upfront_fee": re.compile(r"(registration|training|starter kit|application|background check|equipment) fee|pay (a |an |the )?(small |one[- ]time )?fee", I),
    "crypto_or_wire": re.compile(r"bitcoin|crypto(currency)?|western union|moneygram|wire (the )?(money|funds|transfer)|bitcoin atm", I),
    "reshipping": re.compile(r"reship|package forwarding|(receive|accept) (and )?(re)?ship(ping)? packages|forward (the )?packages", I),
    "sensitive_info": re.compile(r"\b(ssn|social security (number|#)|bank (account|login|details)|routing number|online banking (login|password))\b", I),
    "off_platform_chat": re.compile(r"\b(whatsapp|telegram|google hangouts|signal app|text me only|text only)\b", I),
    "mystery_shopper": re.compile(r"\b(secret|mystery) shopper\b", I),
    "absent_boss_assistant": re.compile(r"personal assistant.{0,120}(travel(ing)?|out of (the )?(country|town)|abroad|errands)", I | re.S),
}

# Hits on these push the final risk to at least "medium" even if the LLM disagrees.
SEVERE = {"check_deposit", "gift_cards", "upfront_fee", "crypto_or_wire", "reshipping", "sensitive_info"}

_HOURLY = re.compile(r"\$\s?(\d{2,4})(?:\.\d{1,2})?\s*(?:/|per|an|a)\s*(?:hr|hour)\b", I)
_WEEKLY = re.compile(r"\$\s?(\d{1,2},?\d{3})(?:\.\d{1,2})?\s*(?:/|per|a)\s*(?:wk|week)\b", I)


def scam_signals(text: str) -> list[str]:
    hits = [name for name, pat in SCAM_PATTERNS.items() if pat.search(text)]
    no_exp = bool(ENTRY.search(text))
    hourly = [int(m.group(1)) for m in _HOURLY.finditer(text)]
    weekly = [int(m.group(1).replace(",", "")) for m in _WEEKLY.finditer(text)]
    if no_exp and ((hourly and max(hourly) >= 45) or (weekly and max(weekly) >= 1800)):
        hits.append("pay_too_high_for_no_experience")
    return hits
