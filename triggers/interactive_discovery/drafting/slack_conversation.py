"""What the drafting graph hands to the runner: checkpoint key, where it starts, first state, how replies are
built.
"""

from __future__ import annotations

from typing import Any

from triggers.interactive_discovery.drafting import messages
from triggers.interactive_discovery.drafting.graph import build_graph
from triggers.interactive_discovery.drafting.state import initial_state
from triggers.interactive_discovery.runner import ConversationGraph


def _first_input(text: str, lead_id: int | None) -> dict:
    if lead_id is None:
        raise ValueError("a drafting conversation needs to know its company (lead_id is None)")
    return initial_state(lead_id, text)


_BEFORE_INTERRUPT = {
    "ask_request": "retrieve_knowledge",
    "await_plan": "plan_drafts",
    "await_write": "write_draft",
}


def _restart(values: dict) -> int:
    return values["lead_id"]


def _never(*_args: Any) -> None:
    return None


def _reply_for(result: dict) -> dict:
    interrupts = result.get("__interrupt__") or ()
    if interrupts:
        return messages.render_interrupt(interrupts[0].value)
    return messages.render_ended(result)


def drafting_graph() -> ConversationGraph:
    """Bundle those pieces into the ConversationGraph the runner takes."""
    return ConversationGraph(
        name="drafting",
        thread_prefix="draft",
        starts_in="lead_card",
        build=build_graph,
        first_input=_first_input,
        before_interrupt=_BEFORE_INTERRUPT,
        render=_reply_for,
        finished_text=messages.FINISHED_TEXT,
        restart=_restart,
        on_crash=_never,
        unfinished_retry=_never,
    )
