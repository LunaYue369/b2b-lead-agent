"""Which queries run today. Plain code: no LLM, no database."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import yaml

from models import QueryPool, QuerySpec, QueryStats

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "discovery.yaml"

POOL_ORDER = (QueryPool.PINNED, QueryPool.PROVEN, QueryPool.CANDIDATE)


@dataclass(frozen=True)
class SelectionConfig:
    """The two selection knobs, from config/discovery.yaml."""

    daily_query_budget: int
    pool_ratios: dict[QueryPool, float]


@dataclass(frozen=True)
class PoolOutcome:
    """One pool's numbers for today, enough to explain the selection."""

    pool: QueryPool
    target: int
    available: int
    chosen: int
    received: int

    @property
    def shortfall(self) -> int:
        return max(0, self.target - self.chosen)


@dataclass(frozen=True)
class SelectionPlan:
    """Today's selection and why it looks this way."""

    chosen: tuple[QuerySpec, ...]
    per_pool: tuple[PoolOutcome, ...]
    unmet_budget: int
    warnings: tuple[str, ...]


def load_selection_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> SelectionConfig:
    """Read config/discovery.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    budget = raw["daily_query_budget"]
    if budget < 1:
        raise ValueError(f"daily_query_budget must be at least 1, got {budget}")

    ratios_raw = raw["pool_ratios"]
    missing = [pool for pool in POOL_ORDER if str(pool) not in ratios_raw]
    if missing:
        raise ValueError(f"pool_ratios is missing these pools: {[str(p) for p in missing]}")

    ratios = {pool: float(ratios_raw[str(pool)]) for pool in POOL_ORDER}
    total = sum(ratios.values())
    if not math.isclose(total, 1.0, abs_tol=1e-9):
        raise ValueError(f"pool_ratios must add up to 1, got {total}")

    return SelectionConfig(daily_query_budget=budget, pool_ratios=ratios)


def _targets(budget: int, ratios: Mapping[QueryPool, float]) -> dict[QueryPool, int]:
    exact = {pool: budget * ratios[pool] for pool in POOL_ORDER}
    targets = {pool: int(exact[pool]) for pool in POOL_ORDER}

    leftover = budget - sum(targets.values())
    by_fraction = sorted(POOL_ORDER, key=lambda pool: exact[pool] - targets[pool], reverse=True)
    for pool in by_fraction[:leftover]:
        targets[pool] += 1
    return targets


def _rank(pool: QueryPool, specs: Sequence[QuerySpec], stats: Mapping[int, QueryStats]) -> list[QuerySpec]:
    if pool is QueryPool.PINNED:
        return list(specs)

    if pool is QueryPool.PROVEN:
        return sorted(
            specs,
            key=lambda spec: (
                -(stats[spec.query_id].rank_score if spec.query_id in stats else 0.0),
                spec.query_id,
            ),
        )

    return sorted(
        specs,
        key=lambda spec: (
            stats[spec.query_id].executions if spec.query_id in stats else 0,
            spec.query_id,
        ),
    )


def select_queries(
    pickable: Sequence[QuerySpec],
    *,
    stats: Mapping[int, QueryStats],
    config: SelectionConfig,
) -> SelectionPlan:
    """Decide which queries run today and explain the choice."""
    warnings: list[str] = []

    by_pool: dict[QueryPool, list[QuerySpec]] = {pool: [] for pool in POOL_ORDER}
    for spec in pickable:
        by_pool[spec.pool].append(spec)

    ranked = {pool: _rank(pool, by_pool[pool], stats) for pool in POOL_ORDER}

    missing_stats = [spec.query_id for spec in ranked[QueryPool.PROVEN] if spec.query_id not in stats]
    if missing_stats:
        warnings.append(
            f"these proven queries have no stats and are ranked last with rank_score=0: "
            f"{missing_stats}. A query becomes proven through its stats, so missing stats mean the books do "
            "not match"
        )

    targets = _targets(config.daily_query_budget, config.pool_ratios)
    taken = {pool: min(targets[pool], len(ranked[pool])) for pool in POOL_ORDER}
    received = dict.fromkeys(POOL_ORDER, 0)
    leftover = config.daily_query_budget - sum(taken.values())

    while leftover > 0:
        eligible = [pool for pool in POOL_ORDER if taken[pool] < len(ranked[pool])]
        if not eligible:
            break
        pool = min(
            eligible,
            key=lambda p: (taken[p] + 1) / config.pool_ratios[p] if config.pool_ratios[p] > 0 else math.inf,
        )
        taken[pool] += 1
        received[pool] += 1
        leftover -= 1

    chosen: list[QuerySpec] = []
    for pool in POOL_ORDER:
        chosen.extend(ranked[pool][: taken[pool]])

    per_pool = tuple(
        PoolOutcome(
            pool=pool,
            target=targets[pool],
            available=len(ranked[pool]),
            chosen=taken[pool],
            received=received[pool],
        )
        for pool in POOL_ORDER
    )
    return SelectionPlan(
        chosen=tuple(chosen),
        per_pool=per_pool,
        unmet_budget=leftover,
        warnings=tuple(warnings),
    )
