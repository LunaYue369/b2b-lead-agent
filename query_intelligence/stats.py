"""Query metrics: turns raw execution totals into a ranking. Computes only, never queries."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass

import yaml

from models import QueryStats, QueryTotals

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "discovery.yaml"


@dataclass(frozen=True)
class RankingConfig:
    """The three knobs of rank_score, from config/discovery.yaml."""

    min_executions: int
    wilson_z: float
    qualified_weight: float
    novel_weight: float


def load_ranking_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> RankingConfig:
    """Read the query_ranking section of config/discovery.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))["query_ranking"]

    min_executions = int(raw["min_executions"])
    if min_executions < 1:
        raise ValueError(f"min_executions must be at least 1, got {min_executions}")

    z = float(raw["wilson_z"])
    if z <= 0:
        raise ValueError(f"wilson_z must be greater than 0, got {z}")

    weights = raw["weights"]
    qualified, novel = float(weights["qualified"]), float(weights["novel"])
    if not math.isclose(qualified + novel, 1.0, abs_tol=1e-9):
        raise ValueError(f"the two weights must add up to 1, got {qualified + novel}")

    return RankingConfig(
        min_executions=min_executions,
        wilson_z=z,
        qualified_weight=qualified,
        novel_weight=novel,
    )


def wilson_lower_bound(hits: int, trials: int, *, z: float) -> float:
    """Lower confidence bound of a proportion, so sample size is part of the ranking."""
    if trials < 0 or hits < 0:
        raise ValueError(f"hits and trials cannot be negative: hits={hits} trials={trials}")
    if hits > trials:
        raise ValueError(f"hits cannot exceed trials: hits={hits} trials={trials}")
    if trials == 0:
        return 0.0

    p = hits / trials
    denominator = 1 + z * z / trials
    center = p + z * z / (2 * trials)
    margin = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
    return max(0.0, (center - margin) / denominator)


def compute(totals: Mapping[int, QueryTotals], *, config: RankingConfig) -> dict[int, QueryStats]:
    """Turn raw totals into QueryStats. Pure."""
    return {
        query_id: QueryStats(
            query_id=query_id,
            executions=total.executions,
            rank_score=rank_score(total, config=config),
            unique_companies=total.unique_companies,
            researchable_leads=total.researchable_leads,
            qualified_leads=total.qualified_leads,
            novel_leads=total.novel_leads,
        )
        for query_id, total in totals.items()
    }


def rank_score(total: QueryTotals, *, config: RankingConfig) -> float:
    """A query's ranking score: a weighted sum of two lower bounds; higher runs first."""
    qualified = wilson_lower_bound(total.qualified_leads, total.researchable_leads, z=config.wilson_z)
    novel = wilson_lower_bound(total.novel_leads, total.unique_companies, z=config.wilson_z)
    return config.qualified_weight * qualified + config.novel_weight * novel


def has_enough_samples(total: QueryTotals, *, config: RankingConfig) -> bool:
    """Whether the query has run often enough to be judged as proven."""
    return total.executions >= config.min_executions
