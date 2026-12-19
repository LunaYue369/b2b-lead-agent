"""After a company is analysed, when it is next worth paying for another analysis. Pure."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from datetime import datetime, timedelta

import yaml

from models import Assessment, LeadStatus

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "discovery.yaml"

MAX_BACKOFF_SHIFTS = 8


@dataclass(frozen=True)
class CooldownConfig:
    """The four cooldown lengths and the two band thresholds, from config/discovery.yaml."""

    qualified_score: int
    qualified_days: int
    in_range_days: int
    marginal_days: int
    in_range_icp_fit: int
    max_days: int


@dataclass(frozen=True)
class CooldownDecision:
    """How a company is recorded after this analysis."""

    status: LeadStatus
    cooldown_until: datetime | None
    strikes: int
    tier: str


def load_cooldown_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> CooldownConfig:
    """Read the thresholds and cooldown section of config/discovery.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    qualified_score = int(raw["qualified_score"])
    block = raw["cooldown"]
    config = CooldownConfig(
        qualified_score=qualified_score,
        qualified_days=int(block["qualified_days"]),
        in_range_days=int(block["in_range_days"]),
        marginal_days=int(block["marginal_days"]),
        in_range_icp_fit=int(block["in_range_icp_fit"]),
        max_days=int(block["max_days"]),
    )

    if not 0 <= config.qualified_score <= 100:
        raise ValueError(f"qualified_score is a 0-100 score, got {config.qualified_score}")
    if not 1 <= config.in_range_icp_fit <= 10:
        raise ValueError(f"in_range_icp_fit is a 1-10 score, got {config.in_range_icp_fit}")
    for name, days in (
        ("qualified_days", config.qualified_days),
        ("in_range_days", config.in_range_days),
        ("marginal_days", config.marginal_days),
    ):
        if days < 1:
            raise ValueError(f"{name} must be at least 1 day, got {days}")
        if days > config.max_days:
            raise ValueError(f"{name}({days}) is above the backoff ceiling max_days({config.max_days})")

    return config


def _tier_and_base(assessment: Assessment, config: CooldownConfig) -> tuple[str, int | None]:
    if assessment.llm.off_category:
        return "off_category", None
    if assessment.score >= config.qualified_score:
        return "qualified", config.qualified_days
    if assessment.llm.icp_fit >= config.in_range_icp_fit:
        return "in_range", config.in_range_days
    return "marginal", config.marginal_days


def next_cooldown(
    assessment: Assessment,
    *,
    previous_score: int | None,
    strikes: int,
    config: CooldownConfig,
    now: datetime,
) -> CooldownDecision:
    """When this company should be looked at again, or never."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware, cooldown_until is stored as timestamptz")

    tier, base_days = _tier_and_base(assessment, config)

    if base_days is None:
        return CooldownDecision(status=LeadStatus.EXCLUDED, cooldown_until=None, strikes=strikes, tier=tier)

    improved = previous_score is None or assessment.score > previous_score
    next_strikes = 0 if improved else strikes + 1

    days = min(base_days * 2 ** min(next_strikes, MAX_BACKOFF_SHIFTS), config.max_days)
    return CooldownDecision(
        status=LeadStatus.NEW,
        cooldown_until=now + timedelta(days=days),
        strikes=next_strikes,
        tier=tier,
    )
