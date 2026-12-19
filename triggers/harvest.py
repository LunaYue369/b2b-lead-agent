"""Opens a run, runs discovery, closes the run. Shared by both entry points."""

from __future__ import annotations

import datetime as dt
import os
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import psycopg
import yaml

from adapters.base import SourceAdapter
from adapters.harvestapi_posts import HarvestApiPostsAdapter, RecordedPostsAdapter
from discovery.analyzer import ScoringConfig, load_facts, load_scoring
from discovery.cooldown import CooldownConfig, load_cooldown_config
from discovery.pipeline import run_discovery
from discovery.prefilter import FilterRules, load_rules
from models import POSTED_WITHIN_VALUES, DiscoveryResult, QuerySpec
from persistence import db, discovery_db
from persistence.discovery_db import try_lock_discovery
from persistence.store import PostgresDiscoveryStore


class DiscoveryBusy(RuntimeError):
    """Another discovery run is in progress; this one did not start."""


DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "discovery.yaml"

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class RunConfig:
    """The numbers in discovery.yaml that say how one run behaves."""

    max_posts_per_query: int

    seen_days: int

    review_score: int

    posted_within: str

    idle_in_transaction_minutes: int


def load_run_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> RunConfig:
    """Read this run's numbers from discovery.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))

    posted_within = str(raw["posted_within"])
    if posted_within not in POSTED_WITHIN_VALUES or not posted_within:
        raise ValueError(
            f"posted_within in discovery.yaml is {posted_within!r}; "
            f"valid values are {POSTED_WITHIN_VALUES[1:]} (an empty string means nothing here)"
        )

    return RunConfig(
        max_posts_per_query=int(raw["max_posts_per_query"]),
        seen_days=int(raw["seen_days"]),
        review_score=int(raw["review_score"]),
        posted_within=posted_within,
        idle_in_transaction_minutes=int(raw["idle_in_transaction_minutes"]),
    )


def build_llm_client() -> Any:
    """Create an OpenAI client."""
    from openai import OpenAI

    key = os.environ.get("OPENAI_API_KEY") or db._load_env_file().get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY not found: set the environment variable or put it in .env at the repo root"
        )
    return OpenAI(api_key=key)


def dump_path_for(run_id: int, now: dt.datetime) -> pathlib.Path:
    """Where this run's raw dataset is saved."""
    return DATA_DIR / f"harvest_run{run_id}_{now:%Y-%m-%d}.json.gz"


def build_adapter(
    replay: str | None, *, dump_path: pathlib.Path, posted_within: str, posted_since: str | None = None
) -> SourceAdapter:
    """Choose the harvesting implementation: live or replay."""
    if replay:
        print(f"[trigger] replay mode, harvesting costs nothing: {replay}")
        return RecordedPostsAdapter(replay)
    return HarvestApiPostsAdapter(dump_path=dump_path, posted_limit=posted_within, posted_since=posted_since)


@dataclass(frozen=True)
class HarvestConfigs:
    """The five configs one discovery run needs."""

    run: RunConfig
    rules: FilterRules
    facts: dict[str, Any]
    scoring: ScoringConfig
    cooldown: CooldownConfig


def load_harvest_configs() -> HarvestConfigs:
    """Read the five configs and check one constraint that spans two files."""
    run = load_run_config()
    scoring = load_scoring()
    if scoring.off_category_cap >= run.review_score:
        raise ValueError(
            f"off_category_cap={scoring.off_category_cap} in scoring.yaml is not below "
            f"review_score={run.review_score} in discovery.yaml: "
            f"off-category companies would leak into the review band kept for human labelling"
        )
    return HarvestConfigs(
        run=run,
        rules=load_rules(),
        facts=load_facts(),
        scoring=scoring,
        cooldown=load_cooldown_config(),
    )


def harvest_once(
    conn: psycopg.Connection,
    cur: psycopg.Cursor,
    queries: Sequence[QuerySpec],
    *,
    run_type: str,
    thread_id: str | None,
    now: dt.datetime,
    configs: HarvestConfigs,
    replay: str | None = None,
    persist: bool = True,
    skip_cooldown: bool = False,
    posted_within: str = "",
    posted_since: str | None = None,
) -> tuple[int, DiscoveryResult]:
    """Open a run, run discovery to the end, close the run."""
    if not try_lock_discovery(cur):
        raise DiscoveryBusy("a discovery run is already in progress, this one did not start")

    discovery_db.allow_long_idle(cur, configs.run.idle_in_transaction_minutes)

    run_id = discovery_db.insert_run(
        cur, run_type=run_type, run_date=now.date().isoformat(), thread_id=thread_id
    )
    store = PostgresDiscoveryStore(conn, run_id=run_id)
    print(f"[harvest] run_id={run_id}  run_type={run_type}  persist={persist}")

    result = run_discovery(
        queries,
        adapter=build_adapter(
            replay,
            dump_path=dump_path_for(run_id, now),
            posted_within=posted_within or configs.run.posted_within,
            posted_since=posted_since,
        ),
        store=store,
        llm_client=build_llm_client(),
        rules=configs.rules,
        facts=configs.facts,
        scoring=configs.scoring,
        cooldown=configs.cooldown,
        max_posts_per_query=configs.run.max_posts_per_query,
        seen_days=configs.run.seen_days,
        now=now,
        skip_cooldown=skip_cooldown,
        persist=persist,
    )

    if persist:
        discovery_db.finish_run(cur, run_id, status=str(result.status))
        conn.commit()
        print(f"[harvest] run {run_id} closed as {result.status}, committed")
    else:
        print(
            f"[harvest] --no-persist: the whole run was rolled back, including its runs row (id was {run_id})"
        )

    return run_id, result
