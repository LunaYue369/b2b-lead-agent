"""The monthly cap on interactive spending: what this billing period has cost, and whether one more run
fits.
"""

from __future__ import annotations

import datetime as dt
import math
import pathlib
from dataclasses import dataclass
from typing import Any

import yaml

from persistence import contacts_db, discovery_db

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent.parent / "config" / "interactive.yaml"


@dataclass(frozen=True)
class BudgetConfig:
    """The two numbers of the monthly cap."""

    monthly_cap_usd: float
    billing_day: int


class MonthlyCapReached(RuntimeError):
    """Spend so far plus this quote exceeds the cap. Nothing ran and nothing was spent."""

    def __init__(
        self,
        *,
        spent_usd: float,
        estimate_usd: float,
        cap_usd: float,
        since: dt.datetime,
        resets_at: dt.datetime,
    ) -> None:
        self.spent_usd = spent_usd
        self.estimate_usd = estimate_usd
        self.cap_usd = cap_usd
        self.since = since
        self.resets_at = resets_at
        super().__init__(
            f"This billing period (since {since:%Y-%m-%d}) harvesting and contact lookups have cost "
            f"${spent_usd:.2f}; "
            f"this run is quoted at ${estimate_usd:.2f}, which would exceed the cap of ${cap_usd:.2f}. "
            f"The next period starts {resets_at:%Y-%m-%d}."
        )


def load_budget_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> BudgetConfig:
    """Read the budget section of config/interactive.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))["budget"]

    cap = float(raw["monthly_cap_usd"])
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError(f"budget.monthly_cap_usd must be a positive number, got {raw['monthly_cap_usd']!r}")

    day = int(raw["billing_day"])
    if not 1 <= day <= 28:
        raise ValueError(f"budget.billing_day must be 1 to 28, got {day}")

    return BudgetConfig(monthly_cap_usd=cap, billing_day=day)


def billing_period(now: dt.datetime, billing_day: int) -> tuple[dt.datetime, dt.datetime]:
    """The billing period a moment falls in: its start and the start of the next. Pure."""
    now = now.astimezone(dt.UTC)

    this_month = dt.datetime(now.year, now.month, billing_day, tzinfo=dt.UTC)
    if now >= this_month:
        start = this_month
    else:
        year, month = (now.year - 1, 12) if now.month == 1 else (now.year, now.month - 1)
        start = dt.datetime(year, month, billing_day, tzinfo=dt.UTC)

    year, month = (start.year + 1, 1) if start.month == 12 else (start.year, start.month + 1)
    return start, dt.datetime(year, month, billing_day, tzinfo=dt.UTC)


def check_monthly_cap(
    cur: Any, *, estimate_usd: float, now: dt.datetime, budget: BudgetConfig, unit_price_usd: float
) -> float:
    """Return the period's spend so far if this quote fits, else raise MonthlyCapReached."""
    since, resets_at = billing_period(now, budget.billing_day)

    billed = discovery_db.interactive_billed_items(cur, since=since)

    contacts = contacts_db.spend_since(cur, since=since)

    spent = billed * unit_price_usd + float(contacts)

    if round(spent + estimate_usd, 4) > budget.monthly_cap_usd:
        raise MonthlyCapReached(
            spent_usd=spent,
            estimate_usd=estimate_usd,
            cap_usd=budget.monthly_cap_usd,
            since=since,
            resets_at=resets_at,
        )
    return spent
