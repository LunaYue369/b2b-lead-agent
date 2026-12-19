"""The state of the drafting graph: everything it holds while it runs."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class DraftingState(TypedDict):
    """The state of one drafting conversation in progress."""

    messages: Annotated[list[str], operator.add]

    lead_id: int

    lead: dict[str, Any]

    knowledge: dict[str, Any]

    request: str

    round_start: int

    ai_plan: dict[str, Any]

    plan: dict[str, Any]

    plan_feedback: str

    decision: str
    drafts: dict[str, Any]
    draft_feedback: str
    written_now: list[int]
    verdicts: list[dict[str, Any]]
    notice: str


def initial_state(lead_id: int, request: str) -> dict:
    """The first state of a drafting conversation; whether request is set decides the first route."""
    return {
        "messages": [f"User: {request}"] if request else [],
        "lead_id": lead_id,
        "lead": {},
        "knowledge": {},
        "request": request,
        "round_start": 0,
        "ai_plan": {},
        "plan": {},
        "plan_feedback": "",
        "decision": "",
        "drafts": {},
        "draft_feedback": "",
        "written_now": [],
        "verdicts": [],
        "notice": "",
    }
