"""LLM classifier: entry-level or not, plus scam risk, with evidence."""
from __future__ import annotations

import os
from typing import Callable, Sequence

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from .models import Assessment, BatchAssessment, Posting

# Any "provider:model" string init_chat_model accepts, e.g. "openai:gpt-5-mini",
# "anthropic:claude-haiku-5-5", "google_genai:gemini-2.5-flash", "ollama:llama3.1".
# The provider's API key comes from its usual env var (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...).
DEFAULT_MODEL = os.environ.get("CLJOBS_MODEL", "openai:gpt-5-mini")
MAX_BODY_CHARS = 2500

# (postings, {posting_id: regex scam hits}) -> assessments
Classifier = Callable[[Sequence[Posting], dict[str, list[str]]], list[Assessment]]

SYSTEM_PROMPT = """\
You screen Craigslist job postings for someone looking for ENTRY-LEVEL work.

For each posting, decide:

1. entry_level: true if a person with little or no paid experience in this kind of work could
   reasonably be hired. Signs it is: "no experience", "will train", trainee/helper/assistant/crew
   roles, at most 1 year required. Signs it isn't: 2+ years required; a professional license or
   certification the applicant must already hold (CDL, RN, journeyman); supervising others; a
   senior title. Part-time, seasonal and gig work can all be entry level.
2. confidence: 0 to 1.
3. evidence: up to 3 short phrases from the posting that support the decision.
4. scam_risk (low / medium / high) and scam_signals. Common Craigslist job scams: depositing or
   cashing checks, buying gift cards, reshipping packages, any fee for training, equipment or a
   background check, asking for an SSN or bank details before an interview, moving straight to
   text/WhatsApp/Telegram, vague "personal assistant" work for a boss who is away, pay far above
   market for unskilled work, no company name plus a generic email address.
   "Pre-detected signals" come from regexes and can be false positives (e.g. "we will NEVER ask
   for a fee"). Confirm or dismiss them; don't just copy them.
5. summary: one line with the role, pay if stated, and schedule if stated.

Judge only from the posting text. Return exactly one assessment per posting, using its id."""


def format_posting(p: Posting, hints: list[str]) -> str:
    body = p.body if len(p.body) <= MAX_BODY_CHARS else p.body[:MAX_BODY_CHARS] + " […]"
    lines = [f"<posting id=\"{p.id}\">", f"Title: {p.title}"]
    if p.location:
        lines.append(f"Location: {p.location}")
    if p.compensation:
        lines.append(f"Compensation: {p.compensation}")
    if p.employment_type:
        lines.append(f"Employment type: {p.employment_type}")
    if hints:
        lines.append("Pre-detected signals: " + ", ".join(hints))
    lines += ["", body, "</posting>"]
    return "\n".join(lines)


def make_llm_classifier(model: str = DEFAULT_MODEL, batch_size: int = 6) -> Classifier:
    llm = init_chat_model(model, temperature=0).with_structured_output(BatchAssessment)

    def classify(postings: Sequence[Posting], hints: dict[str, list[str]]) -> list[Assessment]:
        out: list[Assessment] = []
        for i in range(0, len(postings), batch_size):
            batch = postings[i : i + batch_size]
            prompt = "\n\n".join(format_posting(p, hints.get(p.id, [])) for p in batch)
            result: BatchAssessment = llm.invoke(
                [SystemMessage(SYSTEM_PROMPT), HumanMessage(prompt)])
            got = {a.id: a for a in result.assessments}
            for p in batch:  # The model occasionally drops one; don't silently lose it.
                out.append(got.get(p.id) or Assessment(
                    id=p.id, entry_level=False, confidence=0.0, evidence=["not assessed"],
                    scam_risk="low", scam_signals=[], summary=p.title))
        return out

    return classify


def cached(classifier: Classifier) -> Classifier:
    """Memoize assessments by posting id, so an agent re-running a search doesn't re-pay for them."""
    memo: dict[str, Assessment] = {}

    def classify(postings: Sequence[Posting], hints: dict[str, list[str]]) -> list[Assessment]:
        todo = [p for p in postings if p.id not in memo]
        if todo:
            for a in classifier(todo, hints):
                memo[a.id] = a
        return [memo[p.id] for p in postings if p.id in memo]

    return classify
