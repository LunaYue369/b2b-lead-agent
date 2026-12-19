"""Scheduled sweep of drafting conversations: drafts left unanswered for too long are recorded as
abandoned.
"""

from __future__ import annotations

import datetime as dt
import pathlib
import sys

import yaml

from persistence import db, draft_db
from triggers.interactive_discovery.drafting.graph import build_graph
from triggers.interactive_discovery.drafting.revisions import sweep
from triggers.interactive_discovery.runner import open_saver

CONFIG_PATH = pathlib.Path(__file__).resolve().parents[1] / "config" / "drafting.yaml"


def main() -> int:
    """Print the rows to write; write them only with --apply. Returns the exit code."""
    apply = "--apply" in sys.argv
    after_days = int(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["sweep"]["abandon_after_days"])
    now = dt.datetime.now(dt.UTC)

    with db.connect() as conn, conn.cursor() as cur:
        cur.execute("select distinct thread_id from checkpoints where thread_id like 'draft:%'")
        thread_ids = [row[0] for row in cur.fetchall()]

    with open_saver() as saver:
        rows = sweep(build_graph(saver), thread_ids, now=now, after_days=after_days)

    print(
        f"Checked {len(thread_ids)} drafting conversations; {len(rows)} drafts idle for more than "
        f"{after_days} days to mark abandoned:"
    )
    for row in rows:
        print(f"    {row.thread_id} draft {row.slot_number} version {row.draft_version}")
    if not apply:
        print("Dry run. Add --apply to write")
        return 0
    with db.connect() as conn, conn.cursor() as cur:
        written = sum(draft_db.insert_revision(cur, row) for row in rows)
    print(f"Wrote {written} rows (the rest were written by an earlier sweep)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
