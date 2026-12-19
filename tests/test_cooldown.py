from __future__ import annotations

import pathlib
from datetime import UTC, datetime, timedelta

import pytest
import yaml

from discovery.cooldown import (
    CooldownConfig,
    load_cooldown_config,
    next_cooldown,
)
from models import Assessment, DeterministicScores, LeadStatus, LlmAssessment

NOW = datetime(2026, 9, 1, 7, 0, tzinfo=UTC)

CONFIG = CooldownConfig(
    qualified_score=60,
    qualified_days=30,
    in_range_days=14,
    marginal_days=60,
    in_range_icp_fit=5,
    max_days=180,
)


def assessment(*, icp_fit: int, score: int) -> Assessment:
    return Assessment(
        llm=LlmAssessment(
            icp_fit=icp_fit,
            signal_strength=5,
            seniority=5,
            moq_fit=5,
            analysis="placeholder",
            evidence_quotes=("placeholder",),
        ),
        det=DeterministicScores(recency=5, reachability=5, corroboration=3),
        score=score,
    )


def decide(*, icp_fit: int, score: int, previous_score: int | None = None, strikes: int = 0):
    return next_cooldown(
        assessment(icp_fit=icp_fit, score=score),
        previous_score=previous_score,
        strikes=strikes,
        config=CONFIG,
        now=NOW,
    )


def test_off_category_is_terminal():
    got = decide(icp_fit=0, score=20)
    assert got.tier == "off_category"
    assert got.status is LeadStatus.EXCLUDED
    assert got.cooldown_until is None


def test_off_category_beats_a_high_score():
    got = decide(icp_fit=0, score=88)
    assert got.tier == "off_category"
    assert got.status is LeadStatus.EXCLUDED


def test_qualified_gets_the_medium_cooldown():
    got = decide(icp_fit=9, score=71)
    assert got.tier == "qualified"
    assert got.cooldown_until == NOW + timedelta(days=30)
    assert got.status is LeadStatus.NEW


def test_in_range_gets_the_shortest_cooldown():
    got = decide(icp_fit=7, score=34)
    assert got.tier == "in_range"
    assert got.cooldown_until == NOW + timedelta(days=14)


def test_marginal_gets_the_long_cooldown():
    got = decide(icp_fit=3, score=22)
    assert got.tier == "marginal"
    assert got.cooldown_until == NOW + timedelta(days=60)


def test_icp_fit_on_the_line_counts_as_in_range():
    assert decide(icp_fit=5, score=30).tier == "in_range"
    assert decide(icp_fit=4, score=30).tier == "marginal"


def test_first_analysis_is_not_a_strike():
    got = decide(icp_fit=7, score=34, previous_score=None, strikes=0)
    assert got.strikes == 0
    assert got.cooldown_until == NOW + timedelta(days=14)


def test_no_improvement_doubles_the_cooldown():
    got = decide(icp_fit=7, score=34, previous_score=34, strikes=0)
    assert got.strikes == 1
    assert got.cooldown_until == NOW + timedelta(days=28)


def test_strikes_accumulate():
    got = decide(icp_fit=7, score=34, previous_score=34, strikes=2)
    assert got.strikes == 3
    assert got.cooldown_until == NOW + timedelta(days=14 * 8)


def test_improvement_resets_the_strikes():
    got = decide(icp_fit=9, score=71, previous_score=34, strikes=3)
    assert got.strikes == 0
    assert got.cooldown_until == NOW + timedelta(days=30)


def test_a_lower_score_still_counts_as_no_improvement():
    got = decide(icp_fit=7, score=20, previous_score=34, strikes=1)
    assert got.strikes == 2


def test_backoff_is_capped():
    got = decide(icp_fit=7, score=34, previous_score=34, strikes=40)
    assert got.cooldown_until == NOW + timedelta(days=180)


def test_terminal_keeps_the_strikes_untouched():
    assert decide(icp_fit=0, score=20, previous_score=20, strikes=2).strikes == 2


def test_naive_now_is_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        next_cooldown(
            assessment(icp_fit=7, score=34),
            previous_score=None,
            strikes=0,
            config=CONFIG,
            now=datetime(2026, 9, 1, 7, 0),
        )


def test_repo_config_loads():
    config = load_cooldown_config()
    assert config.in_range_days < config.qualified_days < config.marginal_days
    assert config.max_days >= config.marginal_days


def write_config(tmp_path: pathlib.Path, **overrides) -> pathlib.Path:
    base = {
        "qualified_score": 60,
        "cooldown": {
            "qualified_days": 30,
            "in_range_days": 14,
            "marginal_days": 60,
            "in_range_icp_fit": 5,
            "max_days": 180,
        },
    }
    for key, value in overrides.items():
        if key == "qualified_score":
            base[key] = value
        else:
            base["cooldown"][key] = value
    path = tmp_path / "discovery.yaml"
    path.write_text(yaml.safe_dump(base), encoding="utf-8")
    return path


def test_missing_key_raises(tmp_path):
    path = tmp_path / "discovery.yaml"
    path.write_text(yaml.safe_dump({"qualified_score": 60}), encoding="utf-8")
    with pytest.raises(KeyError):
        load_cooldown_config(path)


def test_base_days_over_the_cap_raises(tmp_path):
    with pytest.raises(ValueError, match="max_days"):
        load_cooldown_config(write_config(tmp_path, max_days=30))


def test_zero_days_raises(tmp_path):
    with pytest.raises(ValueError, match="at least"):
        load_cooldown_config(write_config(tmp_path, in_range_days=0))


def test_icp_fit_line_out_of_range_raises(tmp_path):
    with pytest.raises(ValueError, match="in_range_icp_fit"):
        load_cooldown_config(write_config(tmp_path, in_range_icp_fit=11))


def test_score_line_out_of_range_raises(tmp_path):
    with pytest.raises(ValueError, match="qualified_score"):
        load_cooldown_config(write_config(tmp_path, qualified_score=140))
