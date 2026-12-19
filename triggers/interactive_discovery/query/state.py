"""The state of the interactive discovery graph: everything it holds while it runs."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class InteractiveState(TypedDict):
    """The state of one conversation in progress."""

    messages: Annotated[list[str], operator.add]

    intent_result: dict[str, Any]

    clarify_rounds: Annotated[int, operator.add]

    knowledge: dict[str, Any]

    plan: dict[str, Any]

    plan_feedback: str

    decision: str

    run_id: int | None


def initial_state(first_line: str) -> dict:
    """The first state of a new conversation."""
    return {
        "messages": [f"User: {first_line}"],
        "intent_result": {},
        "clarify_rounds": 0,
        "knowledge": {},
        "plan": {},
        "plan_feedback": "",
        "decision": "",
        "run_id": None,
    }
