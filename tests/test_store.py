from __future__ import annotations

import inspect
from datetime import UTC, datetime

import pytest

from models import DiscoveryHit, ExecutionCounters, ExecutionStatus, LeadStatus
from persistence.base import DiscoveryStore
from persistence.store import PostgresDiscoveryStore

NOW = datetime(2026, 9, 1, 7, 0, tzinfo=UTC)


class FakeCursor:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeConn:
    def __init__(self, *, autocommit: bool = False) -> None:
        self.autocommit = autocommit
        self.cursors: list[FakeCursor] = []
        self.calls: list[str] = []

    def cursor(self) -> FakeCursor:
        cur = FakeCursor()
        self.cursors.append(cur)
        return cur

    def commit(self) -> None:
        self.calls.append("commit")

    def rollback(self) -> None:
        self.calls.append("rollback")


def _store() -> tuple[PostgresDiscoveryStore, FakeConn]:
    conn = FakeConn()
    return PostgresDiscoveryStore(conn, run_id=77), conn


def _protocol_methods() -> list[str]:
    return [
        name
        for name, value in vars(DiscoveryStore).items()
        if not name.startswith("_") and inspect.isfunction(value)
    ]


def test_the_store_implements_every_method_with_the_same_signature():
    names = _protocol_methods()
    assert len(names) == 10, f"the number of protocol methods changed: {names}"

    for name in names:
        assert hasattr(PostgresDiscoveryStore, name), f"the store lacks {name}"
        expected = inspect.signature(getattr(DiscoveryStore, name))
        actual = inspect.signature(getattr(PostgresDiscoveryStore, name))
        assert str(actual) == str(expected), f"the signature of {name} differs from the protocol"


def test_run_id_is_an_attribute_not_a_parameter():
    store, _ = _store()
    assert store.run_id == 77
    assert "run_id" not in inspect.signature(PostgresDiscoveryStore.insert_signals).parameters


def test_autocommit_connection_is_refused_at_construction():
    with pytest.raises(ValueError, match="autocommit"):
        PostgresDiscoveryStore(FakeConn(autocommit=True), run_id=77)


def test_finish_commits_or_rolls_back_and_closes_the_cursor():
    store, conn = _store()
    store.finish(commit=True)
    assert conn.calls == ["commit"]
    assert conn.cursors[0].closed

    store2, conn2 = _store()
    store2.finish(commit=False)
    assert conn2.calls == ["rollback"]
    assert conn2.cursors[0].closed


def test_writing_after_finish_raises():
    store, _ = _store()
    store.finish(commit=True)

    with pytest.raises(RuntimeError, match="already finished"):
        store.insert_signals([])
    with pytest.raises(RuntimeError, match="already finished"):
        store.record_discovery_hits([])
    with pytest.raises(RuntimeError, match="already finished"):
        store.finish(commit=True)


def test_a_failing_commit_still_leaves_the_store_closed():
    conn = FakeConn()

    def boom() -> None:
        raise RuntimeError("connection lost")

    conn.commit = boom  # type: ignore[method-assign]
    store = PostgresDiscoveryStore(conn, run_id=77)

    with pytest.raises(RuntimeError, match="connection lost"):
        store.finish(commit=True)

    assert conn.cursors[0].closed
    with pytest.raises(RuntimeError, match="already finished"):
        store.mark_ran(30, ran_at=NOW)


def test_every_write_carries_the_bound_run_id(monkeypatch):
    seen: dict[str, int] = {}

    def fake_start_execution(cur, *, run_id, query_id):
        seen["start_execution"] = run_id
        return 1

    def fake_insert_signals(cur, signals, *, run_id):
        seen["insert_signals"] = run_id
        return {}

    def fake_save_clusters(cur, clusters, *, run_id, signal_ids):
        seen["save_clusters"] = run_id
        return ()

    def fake_record_hits(cur, hits, *, run_id):
        seen["record_discovery_hits"] = run_id

    monkeypatch.setattr("persistence.store.discovery_db.start_execution", fake_start_execution)
    monkeypatch.setattr("persistence.store.discovery_db.insert_signals", fake_insert_signals)
    monkeypatch.setattr("persistence.store.discovery_db.record_discovery_hits", fake_record_hits)
    monkeypatch.setattr("persistence.store.lead_db.save_clusters", fake_save_clusters)

    store, _ = _store()
    store.start_execution(query_id=30)
    store.insert_signals([])
    store.save_clusters([], signal_ids={})
    store.record_discovery_hits([DiscoveryHit(query_id=30, lead_id=501, novel=True)])

    assert seen == {
        "start_execution": 77,
        "insert_signals": 77,
        "save_clusters": 77,
        "record_discovery_hits": 77,
    }


def test_reads_and_per_lead_writes_do_not_take_a_run_id(monkeypatch):
    calls: list[str] = []

    def fake_seen(cur, *, days):
        calls.append(f"seen:{days}")
        return frozenset()

    def fake_states(cur, lead_ids):
        calls.append(f"states:{list(lead_ids)}")
        return {}

    def fake_mark_ran(cur, query_id, *, ran_at):
        calls.append(f"mark_ran:{query_id}")

    def fake_finish_execution(cur, execution_id, *, status, counters, error=None):
        calls.append(f"finish_execution:{execution_id}:{status}")

    monkeypatch.setattr("persistence.store.discovery_db.seen_content_hashes", fake_seen)
    monkeypatch.setattr("persistence.store.lead_db.lead_states", fake_states)
    monkeypatch.setattr("persistence.store.query_db.mark_ran", fake_mark_ran)
    monkeypatch.setattr("persistence.store.discovery_db.finish_execution", fake_finish_execution)

    store, _ = _store()
    assert store.seen_content_hashes(days=10) == frozenset()
    assert store.lead_states([501, 502]) == {}
    store.mark_ran(30, ran_at=NOW)
    store.finish_execution(1, status=ExecutionStatus.COMPLETED, counters=ExecutionCounters(), error=None)

    assert calls == [
        "seen:10",
        "states:[501, 502]",
        "mark_ran:30",
        "finish_execution:1:completed",
    ]


def test_save_assessment_forwards_every_field(monkeypatch):
    got: dict = {}

    def fake_save(cur, lead_id, **kwargs):
        got["lead_id"] = lead_id
        got.update(kwargs)

    monkeypatch.setattr("persistence.store.lead_db.save_assessment", fake_save)

    store, _ = _store()
    store.save_assessment(
        501,
        assessment="placeholder",  # type: ignore[arg-type]
        status=LeadStatus.NEW,
        cooldown_until=NOW,
        strikes=2,
        analyzed_at=NOW,
    )

    assert got == {
        "lead_id": 501,
        "assessment": "placeholder",
        "status": LeadStatus.NEW,
        "cooldown_until": NOW,
        "strikes": 2,
        "analyzed_at": NOW,
        "run_id": 77,
    }
