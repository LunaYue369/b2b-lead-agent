"""Reads and writes of draft_revisions. Only the drafting graph's record_round writes it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import psycopg


@dataclass(frozen=True)
class DraftRevision:
    """One row: the verdict one user message gave to one version of one draft."""

    thread_id: str
    lead_id: int
    reply_index: int
    slot_number: int
    draft_version: int
    plan_version: int
    plan_slot: dict[str, Any]
    form: str
    recipient_name: str | None
    address: str | None
    text: str
    verdict: str
    feedback: str
    user_reply: str


def insert_revision(cur: psycopg.Cursor, row: DraftRevision) -> bool:
    """Insert one row; returns False when a rerun after a crash already wrote it."""
    cur.execute(
        """
        insert into draft_revisions
            (thread_id, lead_id, reply_index, slot_number, draft_version, plan_version, plan_slot,
             form, recipient_name, address, text, verdict, feedback, user_reply)
        values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        on conflict (thread_id, reply_index, slot_number) do nothing
        """,
        (
            row.thread_id,
            row.lead_id,
            row.reply_index,
            row.slot_number,
            row.draft_version,
            row.plan_version,
            json.dumps(row.plan_slot, ensure_ascii=False),
            row.form,
            row.recipient_name,
            row.address,
            row.text,
            row.verdict,
            row.feedback,
            row.user_reply,
        ),
    )
    return cur.rowcount == 1
