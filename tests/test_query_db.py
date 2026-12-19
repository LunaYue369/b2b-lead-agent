from __future__ import annotations

import datetime as dt
import json

import pytest

from models import QueryPool, QuerySource, SourceType, normalize_query_text
from persistence.query_db import mark_ran, pickable_queries, upsert_query


class FakeCursor:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self._result: list[tuple] = []
        self._next_id = 1

    def execute(self, sql: str, params: tuple = ()) -> None:
        text = " ".join(sql.split())

        if text.startswith("insert into queries"):
            (
                query_text,
                text_normalized,
                source_type,
                source,
                memory_key,
                pool,
                cadence_days,
                topics,
                filters_json,
            ) = params
            filters = json.loads(filters_json)
            if any(r["text_normalized"] == text_normalized and r["filters"] == filters for r in self.rows):
                self._result = []
                return
            row = {
                "id": self._next_id,
                "text": query_text,
                "text_normalized": text_normalized,
                "source_type": str(source_type),
                "source": str(source),
                "generated_by_memory_key": memory_key,
                "pool": str(pool),
                "cadence_days": cadence_days,
                "filters": filters,
                "is_active": True,
                "last_run_at": None,
            }
            self.rows.append(row)
            self._next_id += 1
            self._result = [(row["id"],)]
            return

        if text.startswith("select id from queries where text_normalized"):
            self._result = [
                (r["id"],)
                for r in self.rows
                if r["text_normalized"] == params[0] and r["filters"] == json.loads(params[1])
            ]
            return

        raise AssertionError(f"the fake cursor does not know this SQL: {text[:60]}")

    def fetchone(self):
        return self._result[0] if self._result else None


KICKSTARTER = 'Kickstarter AND (collar OR sensor OR "item finder")'


def seed(cur: FakeCursor, text: str = KICKSTARTER, **overrides):
    kwargs = dict(
        text=text,
        source=QuerySource.MANUAL,
        source_type=SourceType.LINKEDIN_POST,
        pool=QueryPool.PINNED,
        cadence_days=1,
        topics=[],
        filters={},
    )
    kwargs.update(overrides)
    return upsert_query(cur, **kwargs)


def test_case_and_whitespace_fold():
    assert normalize_query_text("  Kickstarter   AND\n(sensor)  ") == "kickstarter and (sensor)"


def test_punctuation_is_not_stripped():
    a = normalize_query_text("Kickstarter AND (collar OR sensor)")
    b = normalize_query_text("Kickstarter AND (collar OR gps)")
    assert a != b
    assert "(" in a and '"' in normalize_query_text('x AND "item finder"')


def test_first_insert_creates_row():
    cur = FakeCursor()
    query_id, created = seed(cur)
    assert (query_id, created) == (1, True)
    assert cur.rows[0]["text"] == KICKSTARTER
    assert cur.rows[0]["text_normalized"] == KICKSTARTER.lower()


def test_second_call_returns_same_id_and_does_not_create():
    cur = FakeCursor()
    first_id, _ = seed(cur)
    second_id, created = seed(cur)
    assert second_id == first_id
    assert created is False
    assert len(cur.rows) == 1


def test_case_difference_is_the_same_query():
    cur = FakeCursor()
    seed(cur)
    _, created = seed(cur, text=KICKSTARTER.upper())
    assert created is False
    assert len(cur.rows) == 1


def test_rerun_does_not_overwrite_learned_state():
    cur = FakeCursor()
    seed(cur)
    row = cur.rows[0]
    row["pool"] = "proven"
    row["cadence_days"] = 3
    row["last_run_at"] = "2026-08-30T07:00:00Z"

    seed(cur)

    assert row["pool"] == "proven"
    assert row["cadence_days"] == 3
    assert row["last_run_at"] == "2026-08-30T07:00:00Z"


def test_blank_text_is_refused():
    cur = FakeCursor()
    with pytest.raises(ValueError):
        seed(cur, text="   \n  ")
    assert cur.rows == []


def test_cadence_below_one_is_refused():
    cur = FakeCursor()
    with pytest.raises(ValueError):
        seed(cur, cadence_days=0)
    assert cur.rows == []


def test_memory_generated_needs_a_memory_key():
    cur = FakeCursor()
    with pytest.raises(ValueError):
        seed(cur, source=QuerySource.MEMORY_GENERATED, pool=QueryPool.CANDIDATE)
    assert cur.rows == []


def test_manual_query_must_not_carry_a_memory_key():
    cur = FakeCursor()
    with pytest.raises(ValueError):
        seed(cur, generated_by_memory_key="crowdfunding-sensor-beats-baseline")
    assert cur.rows == []


def test_typo_in_pool_fails_at_the_call_not_in_the_database():
    cur = FakeCursor()
    with pytest.raises(ValueError):
        seed(cur, pool="pined")
    assert cur.rows == []


class CannedCursor:
    def __init__(self, rows: list[tuple]) -> None:
        self._rows = rows
        self.seen_now = None

    def execute(self, sql: str, params: tuple = ()) -> None:
        assert "from queries" in " ".join(sql.split())
        (self.seen_now,) = params

    def fetchall(self):
        return self._rows


def test_rows_come_back_as_vocabulary_types():
    cur = CannedCursor(
        [
            (
                3,
                "wearable AND (collar OR sensor OR gps)",
                "linkedin_post",
                "proven",
                1,
                {"authorKeywords": "Founder OR CTO"},
            ),
            (1, "looking for a hardware manufacturing partner", "linkedin_post", "pinned", 7, {}),
        ]
    )
    now = dt.datetime(2026, 9, 1, 14, 0, tzinfo=dt.UTC)
    specs = pickable_queries(cur, now=now)

    assert [s.query_id for s in specs] == [3, 1]
    assert specs[0].pool is QueryPool.PROVEN
    assert specs[1].pool is QueryPool.PINNED
    assert specs[0].source_type is SourceType.LINKEDIN_POST
    assert specs[1].cadence_days == 7
    assert specs[0].filters == {"authorKeywords": "Founder OR CTO"}
    assert specs[1].filters == {}
    assert cur.seen_now == now


def test_nothing_due_is_an_empty_list_not_an_error():
    cur = CannedCursor([])
    assert pickable_queries(cur, now=dt.datetime(2026, 9, 1, tzinfo=dt.UTC)) == []


class RecordingCursor:
    def __init__(self, rowcount: int = 1) -> None:
        self.rowcount = rowcount
        self.sql = ""
        self.params: tuple = ()

    def execute(self, sql: str, params: tuple = ()) -> None:
        self.sql = " ".join(sql.split())
        self.params = params


def test_mark_ran_passes_the_moment_in_as_a_parameter():
    cur = RecordingCursor()
    moment = dt.datetime(2026, 9, 1, 14, 0, tzinfo=dt.UTC)
    mark_ran(cur, 2, ran_at=moment)

    assert "now()" not in cur.sql.replace("updated_at = now()", "")
    assert cur.params == (moment, moment, 2)


def test_mark_ran_on_a_missing_query_raises():
    cur = RecordingCursor(rowcount=0)
    with pytest.raises(RuntimeError):
        mark_ran(cur, 999, ran_at=dt.datetime(2026, 9, 1, tzinfo=dt.UTC))


def test_same_text_different_filters_are_two_queries():
    cur = FakeCursor()

    first, created_first = seed(cur, filters={})
    second, created_second = seed(cur, filters={"authorKeywords": "CTO"})

    assert (created_first, created_second) == (True, True)
    assert first != second
    assert len(cur.rows) == 2


def test_same_text_same_filters_is_still_one_query():
    cur = FakeCursor()

    first, _ = seed(cur, filters={"authorKeywords": "CTO"})
    second, created = seed(cur, filters={"authorKeywords": "CTO"})

    assert (first, created) == (second, False)
    assert len(cur.rows) == 1


def test_a_comma_in_author_keywords_is_refused():
    cur = FakeCursor()

    with pytest.raises(ValueError, match="OR"):
        seed(cur, filters={"authorKeywords": "Founder, CTO"})

    assert cur.rows == []


def test_or_separated_author_keywords_are_accepted():
    cur = FakeCursor()

    query_id, created = seed(cur, filters={"authorKeywords": "Founder OR CTO"})

    assert created is True
    assert cur.rows[0]["filters"] == {"authorKeywords": "Founder OR CTO"}


def test_an_unknown_filter_key_is_refused():
    cur = FakeCursor()

    with pytest.raises(ValueError, match="authorKeyword"):
        seed(cur, filters={"authorKeyword": "CTO"})

    assert cur.rows == []
