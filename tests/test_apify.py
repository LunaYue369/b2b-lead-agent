from __future__ import annotations

from decimal import Decimal

import httpx
import pytest

from adapters import apify

_REAL_RUN_ACTOR = apify.run_actor


@pytest.fixture
def fake_apify(monkeypatch):
    script = {
        "statuses": ["RUNNING", "SUCCEEDED"],
        "usage": 0.020050000000000002,
        "events": {"apify-actor-start": 1, "apify-default-dataset-item": 5},
        "items": [{"id": "11000008"}],
        "accounted": None,
        "later": [],
        "seen": [],
    }

    def answer(request: httpx.Request) -> httpx.Response:
        script["seen"].append((request.method, request.url.path))
        assert request.headers["Authorization"] == "Bearer test-token"
        assert "token" not in str(request.url)

        if request.method == "POST":
            return httpx.Response(201, json={"data": {"id": "run1", "defaultDatasetId": "ds1"}})
        if request.url.path.endswith("/actor-runs/run1"):
            if script["statuses"]:
                data = {"status": script["statuses"].pop(0)}
                if data["status"] == "SUCCEEDED":
                    data.update(
                        usageTotalUsd=script["usage"],
                        chargedEventCounts=script["events"],
                        accountedChargedEventCounts=script["accounted"] or script["events"],
                    )
            else:
                usage, events, accounted = script["later"].pop(0)
                data = {
                    "status": "SUCCEEDED",
                    "usageTotalUsd": usage,
                    "chargedEventCounts": events,
                    "accountedChargedEventCounts": accounted,
                }
            return httpx.Response(200, json={"data": data})
        if request.url.path.endswith("/datasets/ds1/items"):
            return httpx.Response(200, json=script["items"])
        raise AssertionError(f"this request is not in the script: {request.method} {request.url}")

    real_client = httpx.Client
    monkeypatch.setattr(
        apify.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(answer), **kw)
    )
    monkeypatch.setattr(apify.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("APIFY_TOKEN", "test-token")
    return script


def test_three_steps_in_order_and_the_real_cost_comes_back(fake_apify):
    run = _REAL_RUN_ACTOR("harvestapi~linkedin-company", {"companies": ["x"]})

    assert fake_apify["seen"] == [
        ("POST", "/v2/acts/harvestapi~linkedin-company/runs"),
        ("GET", "/v2/actor-runs/run1"),
        ("GET", "/v2/actor-runs/run1"),
        ("GET", "/v2/datasets/ds1/items"),
    ]
    assert run.items == [{"id": "11000008"}]
    assert run.cost_usd == Decimal("0.02005") and isinstance(run.cost_usd, Decimal)
    assert run.charged_events == {"apify-actor-start": 1, "apify-default-dataset-item": 5}


def test_waits_until_every_item_is_charged_before_reading_the_cost(fake_apify):
    fake_apify["items"] = [{"id": "1"}, {"id": "2"}, {"id": "3"}]
    fake_apify["usage"] = 0.00405
    fake_apify["events"] = {"apify-actor-start": 1, "apify-default-dataset-item": 1}
    two = {"apify-actor-start": 1, "apify-default-dataset-item": 2}
    three = {"apify-actor-start": 1, "apify-default-dataset-item": 3}
    fake_apify["later"] = [(0.00805, two, two), (0.01205, three, three)]

    run = _REAL_RUN_ACTOR("harvestapi~linkedin-company", {})

    assert run.cost_usd == Decimal("0.01205")
    assert run.charged_events == three
    assert fake_apify["seen"][-2:] == [("GET", "/v2/actor-runs/run1")] * 2
    assert fake_apify["later"] == []


def test_counts_that_are_in_but_not_yet_in_the_money_are_waited_for(fake_apify):
    fake_apify["items"] = [{"id": "11000008"}]
    fake_apify["usage"] = 0.00005
    fake_apify["events"] = {"apify-actor-start": 1, "apify-default-dataset-item": 1}
    fake_apify["accounted"] = {"apify-actor-start": 1, "apify-default-dataset-item": 0}
    one = {"apify-actor-start": 1, "apify-default-dataset-item": 1}
    fake_apify["later"] = [(0.00405, one, one)]

    run = _REAL_RUN_ACTOR("harvestapi~linkedin-company", {})

    assert run.cost_usd == Decimal("0.00405")
    assert fake_apify["later"] == []


def test_charges_that_never_catch_up_do_not_fail_the_run(fake_apify, capsys):
    fake_apify["items"] = [{"id": "1"}, {"id": "2"}]
    fake_apify["usage"] = 0.00405
    fake_apify["events"] = {"apify-actor-start": 1, "apify-default-dataset-item": 1}

    run = _REAL_RUN_ACTOR("harvestapi~linkedin-company", {}, settle_seconds=-1)

    assert run.items == [{"id": "1"}, {"id": "2"}]
    assert run.cost_usd == Decimal("0.00405")
    assert "charges still not settled" in capsys.readouterr().out


def test_a_failed_run_raises_instead_of_returning_nothing(fake_apify):
    fake_apify["statuses"] = ["RUNNING", "FAILED"]

    with pytest.raises(RuntimeError, match="FAILED"):
        _REAL_RUN_ACTOR("harvestapi~linkedin-company", {})

    assert ("GET", "/v2/datasets/ds1/items") not in fake_apify["seen"]


def test_missing_usage_is_none_not_a_made_up_number(fake_apify):
    fake_apify["usage"] = None

    assert _REAL_RUN_ACTOR("harvestapi~linkedin-company", {}).cost_usd is None


def test_a_dataset_that_is_not_a_list_blows_up(fake_apify):
    fake_apify["items"] = {"data": []}

    with pytest.raises(RuntimeError, match="did not return a list of items"):
        _REAL_RUN_ACTOR("harvestapi~linkedin-company", {})
