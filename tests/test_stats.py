from __future__ import annotations

import pytest

from models import QueryTotals
from query_intelligence.stats import (
    RankingConfig,
    compute,
    has_enough_samples,
    load_ranking_config,
    rank_score,
    wilson_lower_bound,
)

CONFIG = RankingConfig(min_executions=5, wilson_z=1.96, qualified_weight=0.6, novel_weight=0.4)


def totals(
    *,
    executions: int = 1,
    unique: int = 10,
    researchable: int = 10,
    qualified: int = 0,
    novel: int = 0,
) -> QueryTotals:
    return QueryTotals(
        executions=executions,
        unique_companies=unique,
        researchable_leads=researchable,
        qualified_leads=qualified,
        novel_leads=novel,
    )


def test_the_real_config_file_loads():
    config = load_ranking_config()
    assert config.min_executions >= 1
    assert config.wilson_z > 0
    assert config.qualified_weight + config.novel_weight == pytest.approx(1.0)


def test_weights_that_do_not_add_up_are_refused(tmp_path):
    path = tmp_path / "discovery.yaml"
    path.write_text(
        "query_ranking:\n  min_executions: 5\n  wilson_z: 1.96\n  weights: {qualified: 0.6, novel: 0.3}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must add up to 1"):
        load_ranking_config(path)


def test_a_missing_key_blows_up_instead_of_defaulting(tmp_path):
    path = tmp_path / "discovery.yaml"
    path.write_text("query_ranking:\n  min_executions: 5\n  wilson_z: 1.96\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_ranking_config(path)


def test_one_out_of_one_ranks_below_forty_out_of_a_hundred():
    assert wilson_lower_bound(1, 1, z=1.96) == pytest.approx(0.2065, abs=1e-4)
    assert wilson_lower_bound(40, 100, z=1.96) == pytest.approx(0.3094, abs=1e-4)
    assert wilson_lower_bound(1, 1, z=1.96) < wilson_lower_bound(40, 100, z=1.96)


def test_more_samples_of_the_same_ratio_score_higher():
    small = wilson_lower_bound(2, 4, z=1.96)
    big = wilson_lower_bound(50, 100, z=1.96)
    assert small < big


def test_no_trials_scores_zero_not_something_in_the_middle():
    assert wilson_lower_bound(0, 0, z=1.96) == 0.0


def test_zero_hits_never_goes_negative():
    assert wilson_lower_bound(0, 10, z=1.96) == 0.0


def test_more_hits_than_trials_blows_up():
    with pytest.raises(ValueError, match="cannot exceed"):
        wilson_lower_bound(11, 10, z=1.96)


def test_rank_score_weighs_both_halves():
    total = totals(executions=12, unique=418, researchable=140, qualified=61, novel=203)
    expected = 0.6 * wilson_lower_bound(61, 140, z=1.96) + 0.4 * wilson_lower_bound(203, 418, z=1.96)
    assert rank_score(total, config=CONFIG) == pytest.approx(expected)
    assert rank_score(total, config=CONFIG) == pytest.approx(0.3891, abs=1e-4)


def test_a_query_that_only_rediscovers_known_companies_is_punished():
    fresh = totals(executions=10, unique=100, researchable=50, qualified=25, novel=60)
    stale = totals(executions=10, unique=100, researchable=50, qualified=25, novel=0)
    assert rank_score(fresh, config=CONFIG) > rank_score(stale, config=CONFIG)


def test_a_query_that_finds_lots_of_junk_is_punished():
    good = totals(executions=10, unique=100, researchable=50, qualified=25, novel=60)
    junk = totals(executions=10, unique=100, researchable=50, qualified=1, novel=60)
    assert rank_score(good, config=CONFIG) > rank_score(junk, config=CONFIG)


def test_the_qualified_denominator_is_researchable_not_unique():
    few_cooling = totals(executions=10, unique=60, researchable=50, qualified=25, novel=30)
    many_cooling = totals(executions=10, unique=200, researchable=50, qualified=25, novel=30)
    difference = rank_score(few_cooling, config=CONFIG) - rank_score(many_cooling, config=CONFIG)
    novel_only = 0.4 * (wilson_lower_bound(30, 60, z=1.96) - wilson_lower_bound(30, 200, z=1.96))
    assert difference == pytest.approx(novel_only)
    assert difference > 0


def test_compute_keeps_the_raw_support_alongside_the_score():
    stats = compute(
        {30: totals(executions=12, unique=418, researchable=140, qualified=61, novel=203)}, config=CONFIG
    )
    entry = stats[30]
    assert entry.query_id == 30
    assert entry.executions == 12
    assert (entry.unique_companies, entry.researchable_leads) == (418, 140)
    assert (entry.qualified_leads, entry.novel_leads) == (61, 203)
    assert entry.rank_score == pytest.approx(0.3891, abs=1e-4)


def test_compute_does_not_invent_rows_for_queries_that_never_ran():
    assert compute({}, config=CONFIG) == {}


def test_samples_gate_is_about_count_not_quality():
    lucky = totals(executions=2, unique=2, researchable=2, qualified=2, novel=2)
    assert rank_score(lucky, config=CONFIG) > 0
    assert has_enough_samples(lucky, config=CONFIG) is False

    dull = totals(executions=5, unique=100, researchable=40, qualified=1, novel=2)
    assert has_enough_samples(dull, config=CONFIG) is True
