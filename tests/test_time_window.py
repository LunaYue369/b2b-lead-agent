from __future__ import annotations

import datetime as dt

import pytest

from triggers.interactive_discovery.query.time_window import PostWindow, resolve_window

NOW = dt.datetime(2026, 9, 28, 11, 0, tzinfo=dt.UTC)


def _since(said: str) -> str | None:
    return resolve_window(said, now=NOW, default_limit="month").since


@pytest.mark.parametrize(
    ("said", "since"),
    [
        ("最近两个月", "2026-07-28"),
        ("最近 2 个月", "2026-07-28"),
        ("最近两周", "2026-09-14"),
        ("最近六周", "2026-08-17"),
        ("最近十天", "2026-09-18"),
        ("最近五个月", "2026-04-28"),
        ("最近两年", "2024-09-28"),
        ("最近一周", "2026-09-21"),
        ("最近三个月", "2026-06-28"),
        ("最近十五天", "2026-09-13"),
        ("过去二十天", "2026-09-08"),
        ("近半年", "2026-03-28"),
        ("半个月", "2026-09-13"),
        ("今天", "2026-09-28"),
        ("这周", "2026-09-28"),
        ("这个月", "2026-09-01"),
        ("今年", "2026-01-01"),
        ("last 2 months", "2026-07-28"),
        ("past week", "2026-09-21"),
        ("the last 3 days", "2026-09-25"),
        ("this month", "2026-09-01"),
    ],
)
def test_said_windows_become_a_cutoff_date(said, since):
    assert _since(said) == since


def test_hours_keep_the_time_of_day():
    assert _since("最近 6 小时") == "2026-09-28T05:00:00Z"
    assert _since("24小时内") == "2026-09-27T11:00:00Z"
    assert _since("past 24 hours") == "2026-09-27T11:00:00Z"


def test_months_count_back_on_the_calendar_and_clamp_to_month_end():
    march_31 = dt.datetime(2026, 3, 31, tzinfo=dt.UTC)

    assert resolve_window("最近一个月", now=march_31, default_limit="month").since == "2026-02-28"


def test_no_limit_uses_the_any_level():
    assert resolve_window("不限时间", now=NOW, default_limit="month") == PostWindow(
        since=None, limit="any", said="不限时间", understood=True
    )


def test_nothing_said_falls_back_to_the_default_level():
    assert resolve_window("", now=NOW, default_limit="month") == PostWindow(
        since=None, limit="month", said="", understood=False
    )


@pytest.mark.parametrize("said", ["今年上半年", "最近", "最近一个半月", "7 月到 8 月"])
def test_what_cannot_be_converted_falls_back_and_keeps_the_words(said):
    assert resolve_window(said, now=NOW, default_limit="month") == PostWindow(
        since=None, limit="month", said=said, understood=False
    )
