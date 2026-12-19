"""What the lead search graph hands to the runner: checkpoint key, where it starts, first state, replies,
crash handling.
"""

from __future__ import annotations

from typing import Any

from triggers.harvest import DiscoveryBusy
from triggers.interactive_discovery.budget import MonthlyCapReached
from triggers.interactive_discovery.query import messages
from triggers.interactive_discovery.query.graph import build_graph
from triggers.interactive_discovery.query.state import initial_state
from triggers.interactive_discovery.runner import ConversationGraph


def _first_input(text: str, lead_id: int | None) -> dict:
    return initial_state(text)


_BEFORE_INTERRUPT = {
    "await_go": "plan_queries",
    "ask_clarification": "understand_intent",
}


def _harvest_crash(snapshot: Any, err: Exception) -> tuple[str, str] | None:
    if tuple(snapshot.next) != ("run_harvest",):
        return None

    if isinstance(err, MonthlyCapReached):
        return (
            "await_go",
            f'Not run: {err} Nothing was spent. The plan is still here, same version below. Reply "never '
            'mind" to end this conversation; '
            "to raise the cap, change budget.monthly_cap_usd in config/interactive.yaml.",
        )

    reason = f"{type(err).__name__}: {err}"
    if isinstance(err, DiscoveryBusy):
        spent = "nothing was spent"
    else:
        spent = "money may already have been spent; check the runs table and the Apify console"
    return (
        "await_go",
        f'Not run ({reason}); {spent}. The plan is still here, same version below. Say "run" again to retry.',
    )


def _harvest_left_unfinished(snapshot: Any) -> tuple[str, str] | None:
    if tuple(snapshot.next) != ("run_harvest",):
        return None
    return (
        "await_go",
        "The last harvest stopped before it finished (the process was interrupted, or the cleanup itself "
        "failed). "
        "Check the runs table and the Apify console to see whether it cost anything. The plan is still "
        "here, same version below; "
        'say "run" again to retry.',
    )


def _reply_for(result: dict) -> dict:
    interrupts = result.get("__interrupt__") or ()
    if interrupts:
        return messages.render_interrupt(interrupts[0].value)
    return messages.render_ended(result)


def query_graph() -> ConversationGraph:
    """Bundle those pieces into the ConversationGraph the runner takes."""
    return ConversationGraph(
        name="query",
        thread_prefix="slack",
        starts_in="channel",
        build=build_graph,
        first_input=_first_input,
        before_interrupt=_BEFORE_INTERRUPT,
        render=_reply_for,
        finished_text=messages.FINISHED_TEXT,
        restart=None,
        on_crash=_harvest_crash,
        unfinished_retry=_harvest_left_unfinished,
    )
