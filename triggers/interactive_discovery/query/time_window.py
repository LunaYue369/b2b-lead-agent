"""Converts what the user said about time into a harvest window. Pure; no model. Accepts English and
Chinese.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PostWindow:
    """How recent the posts of this run must be. Exactly one of since and limit is set."""

    since: str | None
    limit: str | None
    said: str
    understood: bool


_ANY = {
    "不限时间",
    "不限",
    "时间不限",
    "多久以前的都行",
    "多久都行",
    "所有时间",
    "全部时间",
    "anytime",
    "any time",
    "all time",
}

_CALENDAR = {
    "今天": "day",
    "今日": "day",
    "today": "day",
    "这周": "week",
    "本周": "week",
    "这一周": "week",
    "这个星期": "week",
    "this week": "week",
    "这个月": "month",
    "本月": "month",
    "this month": "month",
    "今年": "year",
    "本年": "year",
    "this year": "year",
}

_UNITS = {
    "小时": ("hours", 1),
    "个小时": ("hours", 1),
    "钟头": ("hours", 1),
    "个钟头": ("hours", 1),
    "hour": ("hours", 1),
    "hours": ("hours", 1),
    "天": ("days", 1),
    "日": ("days", 1),
    "day": ("days", 1),
    "days": ("days", 1),
    "周": ("days", 7),
    "个周": ("days", 7),
    "星期": ("days", 7),
    "个星期": ("days", 7),
    "礼拜": ("days", 7),
    "个礼拜": ("days", 7),
    "week": ("days", 7),
    "weeks": ("days", 7),
    "月": ("months", 1),
    "个月": ("months", 1),
    "month": ("months", 1),
    "months": ("months", 1),
    "年": ("months", 12),
    "year": ("months", 12),
    "years": ("months", 12),
}

_RELATIVE = re.compile(
    r"(?:最近|近|过去|前|这|last|past|the last|the past)?\s*"
    r"(?P<number>\d+|[零一二两三四五六七八九十半]+|a|an|one)?\s*"
    r"(?P<unit>" + "|".join(sorted(map(re.escape, _UNITS), key=len, reverse=True)) + r")"
    r"\s*(?:内|以内|之内|以来|的)?"
)

_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def resolve_window(said: str, *, now: dt.datetime, default_limit: str) -> PostWindow:
    """Convert the user's wording into the harvest window of this run."""
    text = " ".join(said.split())
    if not text:
        return PostWindow(since=None, limit=default_limit, said="", understood=False)

    key = text.lower().rstrip("的")
    if key in _ANY:
        return PostWindow(since=None, limit="any", said=text, understood=True)

    today = now.astimezone(dt.UTC).date()
    calendar = _CALENDAR.get(key)
    if calendar:
        start = {
            "day": today,
            "week": today - dt.timedelta(days=today.weekday()),
            "month": today.replace(day=1),
            "year": today.replace(month=1, day=1),
        }[calendar]
        return PostWindow(since=start.isoformat(), limit=None, said=text, understood=True)

    match = _RELATIVE.fullmatch(key)
    number = _number(match.group("number")) if match else None
    if match is None or number is None or number <= 0:
        return PostWindow(since=None, limit=default_limit, said=text, understood=False)

    kind, per_unit = _UNITS[match.group("unit")]
    amount = number * per_unit
    if kind == "hours":
        cutoff = now.astimezone(dt.UTC) - dt.timedelta(hours=amount)
        return PostWindow(since=cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"), limit=None, said=text, understood=True)
    if kind == "days":
        return PostWindow(
            since=(today - dt.timedelta(days=int(amount))).isoformat(), limit=None, said=text, understood=True
        )
    if amount != int(amount):
        return PostWindow(
            since=(today - dt.timedelta(days=round(amount * 30))).isoformat(),
            limit=None,
            said=text,
            understood=True,
        )
    return PostWindow(
        since=_months_before(today, int(amount)).isoformat(), limit=None, said=text, understood=True
    )


def _number(raw: str | None) -> float | None:
    if raw is None or raw in ("a", "an", "one"):
        return 1
    if raw.isdigit():
        return int(raw)
    if raw == "半":
        return 0.5
    if raw in _DIGITS:
        return _DIGITS[raw]
    tens, sep, ones = raw.partition("十")
    if sep and (not tens or tens in _DIGITS) and (not ones or ones in _DIGITS):
        return (_DIGITS[tens] if tens else 1) * 10 + (_DIGITS[ones] if ones else 0)
    return None


def _months_before(day: dt.date, months: int) -> dt.date:
    total = day.year * 12 + (day.month - 1) - months
    year, month = divmod(total, 12)
    month += 1
    first_of_next = dt.date(year + (month == 12), month % 12 + 1, 1)
    last_day = (first_of_next - dt.timedelta(days=1)).day
    return dt.date(year, month, min(day.day, last_day))
