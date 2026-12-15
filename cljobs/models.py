"""Data models shared by the source, classifier, graph and agent."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Origin(BaseModel):
    lat: float
    lon: float
    postal: str
    label: str


class Listing(BaseModel):
    """One row from a Craigslist search results page."""

    id: str
    site: str
    title: str
    url: str
    category: str = "jjj"
    location: str | None = None
    lat: float | None = None
    lon: float | None = None
    distance_mi: float | None = None


class Posting(Listing):
    """A listing plus what only the detail page has."""

    body: str = ""
    compensation: str | None = None
    employment_type: str | None = None
    posted_at: str | None = None
    attributes: dict[str, str] = Field(default_factory=dict)


ScamRisk = Literal["low", "medium", "high"]


class Assessment(BaseModel):
    """LLM verdict for one posting. Also the structured-output schema."""

    id: str = Field(description="The posting id exactly as given")
    matches: bool = Field(description="Is this the kind of job the user is looking for?")
    confidence: float = Field(description="0 to 1")
    evidence: list[str] = Field(description="Up to 3 short phrases from the posting that justify the decision")
    scam_risk: ScamRisk
    scam_signals: list[str] = Field(default_factory=list, description="Specific red flags found, if any")
    summary: str = Field(description="One line: role, pay if stated, schedule if stated")


class BatchAssessment(BaseModel):
    assessments: list[Assessment]


class TitlePick(BaseModel):
    number: int = Field(description="The number in front of the title")
    fit: Literal[1, 2, 3] = Field(description="3 = clearly fits, 2 = probably, 1 = possible but vague")


class TitlePicks(BaseModel):
    """Structured-output schema for the title shortlist."""

    picks: list[TitlePick]
