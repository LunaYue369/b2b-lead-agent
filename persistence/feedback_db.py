"""lead_feedback: the reviewer's verdicts on leads. Append-only; the newest row is the current one."""

from __future__ import annotations

import datetime as dt

import psycopg

from models import FeedbackType, LeadStatus

SYSTEM_AUTHOR = "system"


def record_feedback(
    cur: psycopg.Cursor,
    lead_id: int,
    *,
    feedback_type: FeedbackType,
    author: str,
    run_id: int | None = None,
    note: str | None = None,
) -> int:
    """Insert one feedback row. Never updates."""
    cur.execute(
        """
        insert into lead_feedback (lead_id, feedback_type, note, author, run_id)
        values (%s, %s, %s, %s, %s)
        returning id
        """,
        (lead_id, str(feedback_type), note, author, run_id),
    )
    row = cur.fetchone()
    if row is None:
        raise RuntimeError(f"insert returned no id, lead_id={lead_id}")
    return int(row[0])


def advance_to_draft(cur: psycopg.Cursor, lead_id: int) -> None:
    """After an approve, move the lead to in_draft."""
    cur.execute(
        """
        update leads
           set status = %s,
               updated_at = now()
         where id = %s
           and status in (%s, %s)
        """,
        (
            str(LeadStatus.IN_DRAFT),
            lead_id,
            str(LeadStatus.NEW),
            str(LeadStatus.PUSHED),
        ),
    )
    if cur.rowcount == 1:
        return

    cur.execute("select status from leads where id = %s", (lead_id,))
    row = cur.fetchone()
    if row is None:
        raise RuntimeError(f"no row with id={lead_id} in leads; the card and the database disagree")
    if row[0] != str(LeadStatus.IN_DRAFT):
        raise RuntimeError(
            f"lead {lead_id} has status {row[0]} and cannot move to in_draft (only new or pushed may)"
        )


def current_feedback(cur: psycopg.Cursor, lead_id: int) -> FeedbackType | None:
    """The current verdict on a lead: its newest row."""
    cur.execute(
        """
        select feedback_type
          from lead_feedback
         where lead_id = %s
         order by created_at desc, id desc
         limit 1
        """,
        (lead_id,),
    )
    row = cur.fetchone()
    return FeedbackType(row[0]) if row else None


def sweep_ignored(
    cur: psycopg.Cursor, *, now: dt.datetime, after_days: int, run_id: int | None = None
) -> list[int]:
    """Mark cards nobody acted on for too long as ignored."""
    cur.execute(
        """
        insert into lead_feedback (lead_id, feedback_type, note, author, run_id)
        select l.id, %s, null, %s, l.pushed_run_id
          from leads l
         where l.pushed_at is not null
           and l.pushed_at < %s - make_interval(days => %s)
           and (%s::bigint is null or l.pushed_run_id = %s)
           and not exists (
               select 1
                 from lead_feedback f
                where f.lead_id = l.id
                  and f.created_at > l.pushed_at
           )
        returning lead_id
        """,
        (
            str(FeedbackType.IGNORED),
            SYSTEM_AUTHOR,
            now,
            after_days,
            run_id,
            run_id,
        ),
    )
    return sorted(int(row[0]) for row in cur.fetchall())
