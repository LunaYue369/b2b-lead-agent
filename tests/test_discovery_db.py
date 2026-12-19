from __future__ import annotations

import pytest

from models import ExecutionCounters, ExecutionStatus
from persistence.discovery_db import allow_long_idle, finish_execution, start_execution


class FakeCursor:
    def __init__(self) -> None:
        self.rows: dict[int, dict] = {}
        self._result: list[tuple] = []
        self._next_id = 31
        self.rowcount = 0

    def execute(self, sql: str, params: tuple = ()) -> None:
        text = " ".join(sql.split())

        if text.startswith("insert into query_executions"):
            run_id, query_id = params
            row_id = self._next_id
            self._next_id += 1
            self.rows[row_id] = {
                "run_id": run_id,
                "query_id": query_id,
                "status": "running",
                "finished_at": None,
                "error": None,
                "novel_lead_count": 0,
            }
            self._result = [(row_id,)]
            self.rowcount = 1
            return

        if text.startswith("update query_executions"):
            (
                status,
                error,
                raw_result_count,
                billed_item_count,
                signal_dropped_count,
                candidate_dropped_count,
                drop_reasons,
                unique_company_count,
                researchable_lead_count,
                cooldown_skipped_count,
                excluded_skipped_count,
                novel_lead_count,
                qualified_lead_count,
                row_id,
            ) = params
            row = self.rows.get(row_id)
            self.rowcount = 0 if row is None else 1
            if row is not None:
                row["status"] = str(status)
                row["error"] = error
                row["finished_at"] = "now()"
                row["novel_lead_count"] = novel_lead_count
                row["qualified_lead_count"] = qualified_lead_count
                row["drop_reasons"] = drop_reasons
            return

        raise AssertionError(f"the fake cursor does not know this SQL: {text[:60]}")

    def fetchone(self):
        return self._result[0] if self._result else None


def counters(**overrides) -> ExecutionCounters:
    base = ExecutionCounters(
        raw_result_count=191,
        billed_item_count=191,
        signal_dropped_count=65,
        candidate_dropped_count=28,
        drop_reasons={"no_relevance_signal": 65, "mention_fanout": 28},
        unique_company_count=86,
        researchable_lead_count=80,
        cooldown_skipped_count=4,
        excluded_skipped_count=2,
        novel_lead_count=70,
        qualified_lead_count=9,
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def test_starts_as_running_with_no_counters_yet():
    cur = FakeCursor()
    execution_id = start_execution(cur, run_id=7, query_id=2)
    assert execution_id == 31
    assert cur.rows[31]["status"] == "running"
    assert cur.rows[31]["finished_at"] is None


def test_finish_writes_status_and_counters():
    cur = FakeCursor()
    execution_id = start_execution(cur, run_id=7, query_id=2)
    finish_execution(cur, execution_id, status=ExecutionStatus.COMPLETED, counters=counters())
    assert cur.rows[31]["status"] == "completed"
    assert cur.rows[31]["finished_at"] == "now()"
    assert cur.rows[31]["novel_lead_count"] == 70


def test_failed_execution_keeps_half_counted_numbers():
    cur = FakeCursor()
    execution_id = start_execution(cur, run_id=7, query_id=2)
    half = counters(
        unique_company_count=0,
        researchable_lead_count=0,
        cooldown_skipped_count=0,
        excluded_skipped_count=0,
        novel_lead_count=0,
        qualified_lead_count=0,
    )
    finish_execution(cur, execution_id, status=ExecutionStatus.FAILED, counters=half, error="Apify 502")
    assert cur.rows[31]["status"] == "failed"
    assert cur.rows[31]["error"] == "Apify 502"


def test_completed_still_runs_the_full_self_check():
    cur = FakeCursor()
    execution_id = start_execution(cur, run_id=7, query_id=2)
    with pytest.raises(ValueError):
        finish_execution(
            cur,
            execution_id,
            status=ExecutionStatus.COMPLETED,
            counters=counters(cooldown_skipped_count=99),
        )
    assert cur.rows[31]["status"] == "running"


def test_running_is_not_a_way_to_finish():
    cur = FakeCursor()
    execution_id = start_execution(cur, run_id=7, query_id=2)
    with pytest.raises(ValueError):
        finish_execution(cur, execution_id, status=ExecutionStatus.RUNNING, counters=counters())


def test_typo_in_status_fails_at_the_call():
    cur = FakeCursor()
    execution_id = start_execution(cur, run_id=7, query_id=2)
    with pytest.raises(ValueError):
        finish_execution(cur, execution_id, status="complete", counters=counters())


def test_finishing_an_unknown_id_is_an_error():
    cur = FakeCursor()
    with pytest.raises(RuntimeError):
        finish_execution(cur, 999, status=ExecutionStatus.COMPLETED, counters=counters())


def test_allow_long_idle_only_touches_this_transaction():

    class _Recorder:
        def __init__(self) -> None:
            self.sql: list[str] = []

        def execute(self, sql: str, params: tuple = ()) -> None:
            self.sql.append(sql)

    cur = _Recorder()
    allow_long_idle(cur, 60)

    assert cur.sql == ["set local idle_in_transaction_session_timeout = '60min'"]
