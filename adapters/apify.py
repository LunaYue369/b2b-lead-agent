"""Runs one Apify actor, waits for it and returns its dataset. The only place that calls Apify."""

from __future__ import annotations

import os
import pathlib
import time
from dataclasses import dataclass
from decimal import Decimal

import httpx

API_BASE = "https://api.apify.com/v2"


@dataclass(frozen=True)
class ActorRun:
    """What one actor run returned: the items and what it was actually charged."""

    items: list[dict]
    cost_usd: Decimal | None
    charged_events: dict[str, int]


def load_token() -> str:
    """Read the Apify token from the environment, then from .env at the repo root."""
    token = os.environ.get("APIFY_TOKEN")
    if token:
        return token

    env_path = pathlib.Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("APIFY_TOKEN="):
                return line.split("=", 1)[1].strip()

    raise RuntimeError(
        "APIFY_TOKEN not found: set the environment variable or put it in .env at the repo root"
    )


def run_actor(
    actor_id: str,
    body: dict,
    *,
    poll_seconds: float = 5.0,
    timeout_seconds: float = 900.0,
    settle_seconds: float = 60.0,
) -> ActorRun:
    """Run an actor to completion and return its items and its real cost. Costs money."""
    token = load_token()

    with httpx.Client(timeout=60.0, headers={"Authorization": f"Bearer {token}"}) as client:
        run_response = client.post(f"{API_BASE}/acts/{actor_id}/runs", json=body)
        run_response.raise_for_status()

        run = run_response.json()["data"]
        run_id, dataset_id = run["id"], run["defaultDatasetId"]
        print(f"[apify] {actor_id} run started run_id={run_id} dataset={dataset_id}")

        deadline = time.monotonic() + timeout_seconds
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(f"run {run_id} did not finish within {timeout_seconds} seconds")

            time.sleep(poll_seconds)

            status_response = client.get(f"{API_BASE}/actor-runs/{run_id}")
            status_response.raise_for_status()

            run_data = status_response.json()["data"]
            status = run_data["status"]
            print(f"[apify] status={status}")

            if status == "SUCCEEDED":
                break
            if status in ("FAILED", "ABORTED", "TIMED-OUT"):
                raise RuntimeError(f"run {run_id} ended with status {status}")

        dataset_response = client.get(
            f"{API_BASE}/datasets/{dataset_id}/items",
            params={"clean": "true"},
        )
        dataset_response.raise_for_status()
        items = dataset_response.json()

        if not isinstance(items, list):
            raise RuntimeError(f"{actor_id} did not return a list of items: {str(items)[:200]}")

        settle_deadline = time.monotonic() + settle_seconds
        while not _charges_settled(run_data, len(items)):
            if time.monotonic() > settle_deadline:
                print(
                    f"[apify] {actor_id}: charges still not settled after {settle_seconds}s "
                    f"({len(items)} items, charged {run_data.get('chargedEventCounts')}, "
                    f"accounted {run_data.get('accountedChargedEventCounts')}); booking what is there, "
                    "possibly too low"
                )
                break
            time.sleep(poll_seconds)
            status_response = client.get(f"{API_BASE}/actor-runs/{run_id}")
            status_response.raise_for_status()
            run_data = status_response.json()["data"]

    usage = run_data.get("usageTotalUsd")
    cost = None if usage is None else Decimal(str(usage)).quantize(Decimal("0.00001"))

    events = {name: int(count) for name, count in (run_data.get("chargedEventCounts") or {}).items()}
    print(f"[apify] {actor_id} charged ${cost} {events}")

    return ActorRun(items=items, cost_usd=cost, charged_events=events)


def _charges_settled(run_data: dict, item_count: int) -> bool:
    charged = run_data.get("chargedEventCounts") or {}
    accounted = run_data.get("accountedChargedEventCounts") or {}
    per_item = sum(int(count) for name, count in charged.items() if name != "apify-actor-start")
    return per_item >= item_count and {k: int(v) for k, v in accounted.items()} == {
        k: int(v) for k, v in charged.items()
    }
