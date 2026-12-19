"""Builds draft_revisions rows from state, and finds drafts nobody answered for too long."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping
from typing import Any

from persistence.draft_db import DraftRevision
from triggers.interactive_discovery.drafting.planner import WRITTEN

_WAITING_NODES = (("await_write",), ("await_plan",))


def revision_row(
    values: Mapping[str, Any],
    thread_id: str,
    *,
    number: int,
    verdict: str,
    feedback: str,
    reply_index: int,
    user_reply: str,
) -> DraftRevision:
    """One draft's current version plus a verdict, as a draft_revisions row."""
    entry = values["drafts"][str(number)]
    slot = next((s for s in values["plan"]["slots"] if s["number"] == number), None) or entry["slot"]
    return DraftRevision(
        thread_id=thread_id,
        lead_id=values["lead_id"],
        reply_index=reply_index,
        slot_number=number,
        draft_version=entry["version"],
        plan_version=entry["plan_version"],
        plan_slot=slot,
        form=slot["form"],
        recipient_name=slot["recipient"]["name"] if slot["recipient"] is not None else None,
        address=slot["address"],
        text=entry["text"],
        verdict=verdict,
        feedback=feedback,
        user_reply=user_reply,
    )


def abandoned_rows(
    snapshot: Any, thread_id: str, *, now: dt.datetime, after_days: int
) -> list[DraftRevision]:
    """The abandoned rows of one conversation that has waited at a stop for too long."""
    if snapshot.next not in _WAITING_NODES:
        return []
    stopped_at = dt.datetime.fromisoformat(snapshot.created_at)
    if now - stopped_at < dt.timedelta(days=after_days):
        return []
    values = snapshot.values
    return [
        revision_row(
            values,
            thread_id,
            number=int(key),
            verdict="abandoned",
            feedback="",
            reply_index=len(values["messages"]),
            user_reply="",
        )
        for key in sorted(values["drafts"], key=int)
        if values["drafts"][key]["status"] == WRITTEN
    ]


def sweep(app: Any, thread_ids: Iterable[str], *, now: dt.datetime, after_days: int) -> list[DraftRevision]:
    """Collect the abandoned rows of several conversations. Writes nothing."""
    rows: list[DraftRevision] = []
    for thread_id in sorted(thread_ids):
        snapshot = app.get_state({"configurable": {"thread_id": thread_id}})
        rows.extend(abandoned_rows(snapshot, thread_id, now=now, after_days=after_days))
    return rows
