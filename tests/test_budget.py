from __future__ import annotations

import ast
import datetime as dt
import pathlib
from decimal import Decimal

import pytest

from persistence import contacts_db, discovery_db
from triggers.interactive_discovery.budget import (
    BudgetConfig,
    MonthlyCapReached,
    billing_period,
    check_monthly_cap,
    load_budget_config,
)

UTC = dt.UTC


def _at(year, month, day, hour=0):
    return dt.datetime(year, month, day, hour, tzinfo=UTC)


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (_at(2026, 9, 24, 14), (_at(2026, 9, 21), _at(2026, 10, 21))),
        (_at(2026, 9, 21), (_at(2026, 9, 21), _at(2026, 10, 21))),
        (_at(2026, 9, 20, 23), (_at(2026, 8, 21), _at(2026, 9, 21))),
        (_at(2026, 1, 5), (_at(2025, 12, 21), _at(2026, 1, 21))),
        (_at(2026, 12, 25), (_at(2026, 12, 21), _at(2027, 1, 21))),
    ],
)
def test_billing_period_cuts_on_the_billing_day(now, expected):
    assert billing_period(now, 21) == expected


def test_a_time_in_another_timezone_is_cut_by_its_utc_date():
    beijing = dt.timezone(dt.timedelta(hours=8))
    now = dt.datetime(2026, 9, 21, 7, tzinfo=beijing)
    assert billing_period(now, 21)[0] == _at(2026, 8, 21)


def test_the_real_config_file_loads():
    assert load_budget_config() == BudgetConfig(monthly_cap_usd=13.0, billing_day=18)


@pytest.mark.parametrize(
    ("cap", "day", "message"),
    [
        (".nan", 21, "monthly_cap_usd"),
        ("0", 21, "monthly_cap_usd"),
        ("-5", 21, "monthly_cap_usd"),
        ("10", 29, "billing_day"),
        ("10", 0, "billing_day"),
    ],
)
def test_a_broken_budget_config_fails_loudly(tmp_path, cap, day, message):
    path = tmp_path / "interactive.yaml"
    path.write_text(f"budget:\n  monthly_cap_usd: {cap}\n  billing_day: {day}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_budget_config(path)


BUDGET = BudgetConfig(monthly_cap_usd=10.0, billing_day=21)
NOW = _at(2026, 9, 24, 14)


@pytest.fixture
def billed(monkeypatch):
    env = {"items": 0, "contacts": Decimal("0"), "since": None, "contacts_since": None}

    def fake(cur, *, since):
        env["since"] = since
        return env["items"]

    def fake_contacts(cur, *, since):
        env["contacts_since"] = since
        return env["contacts"]

    monkeypatch.setattr(discovery_db, "interactive_billed_items", fake)
    monkeypatch.setattr(contacts_db, "spend_since", fake_contacts)
    return env


def test_well_under_the_cap_lets_it_run_and_reports_what_was_spent(billed):
    billed["items"] = 615

    spent = check_monthly_cap(None, estimate_usd=0.15, now=NOW, budget=BUDGET, unit_price_usd=0.002)

    assert spent == pytest.approx(1.23)
    assert billed["since"] == _at(2026, 9, 21)


def test_contact_spending_counts_toward_the_same_cap(billed):
    billed["items"] = 4750
    billed["contacts"] = Decimal("0.45000")

    with pytest.raises(MonthlyCapReached) as caught:
        check_monthly_cap(None, estimate_usd=0.15, now=NOW, budget=BUDGET, unit_price_usd=0.002)

    assert caught.value.spent_usd == pytest.approx(9.95)
    assert billed["since"] == billed["contacts_since"] == _at(2026, 9, 21)


def test_landing_exactly_on_the_cap_is_still_allowed(billed):
    billed["items"] = 4925

    check_monthly_cap(None, estimate_usd=0.15, now=NOW, budget=BUDGET, unit_price_usd=0.002)


def test_a_float_tail_does_not_turn_exactly_the_cap_into_over_it(billed):
    billed["items"] = 4850

    check_monthly_cap(None, estimate_usd=0.3, now=NOW, budget=BUDGET, unit_price_usd=0.002)


def test_going_over_the_cap_refuses_and_says_when_it_resets(billed):
    billed["items"] = 4975

    with pytest.raises(MonthlyCapReached) as caught:
        check_monthly_cap(None, estimate_usd=0.15, now=NOW, budget=BUDGET, unit_price_usd=0.002)

    err = caught.value
    assert (err.spent_usd, err.estimate_usd, err.cap_usd) == (pytest.approx(9.95), 0.15, 10.0)
    assert err.resets_at == _at(2026, 10, 21)
    assert str(err) == (
        "This billing period (since 2026-09-21) harvesting and contact lookups have cost $9.95; "
        "this run is quoted at $0.15, which would exceed the cap of $10.00. The next period starts "
        "2026-10-21."
    )


def test_run_harvest_checks_the_cap_before_it_writes_or_harvests():
    source = pathlib.Path("triggers/interactive_discovery/query/nodes.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    run_harvest = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_harvest")

    def first_call(name):
        lines = [
            node.lineno
            for node in ast.walk(run_harvest)
            if isinstance(node, ast.Call)
            and (getattr(node.func, "id", None) == name or getattr(node.func, "attr", None) == name)
        ]
        assert lines, f"no call to {name} found in run_harvest"
        return min(lines)

    assert first_call("check_monthly_cap") < first_call("upsert_query")
    assert first_call("check_monthly_cap") < first_call("harvest_once")
