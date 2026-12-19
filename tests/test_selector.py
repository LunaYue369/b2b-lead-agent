from __future__ import annotations

import pytest

from models import QueryPool, QuerySpec, QueryStats, SourceType
from query_intelligence.selector import (
    POOL_ORDER,
    SelectionConfig,
    load_selection_config,
    select_queries,
)

RATIOS = {QueryPool.PINNED: 0.2, QueryPool.PROVEN: 0.6, QueryPool.CANDIDATE: 0.2}


def spec(query_id: int, pool: QueryPool, *, cadence_days: int = 1) -> QuerySpec:
    return QuerySpec(
        query_id=query_id,
        text=f"query-{query_id}",
        source_type=SourceType.LINKEDIN_POST,
        pool=pool,
        cadence_days=cadence_days,
        filters={},
    )


def stats_of(query_id: int, *, executions: int = 0, rank_score: float = 0.0) -> QueryStats:
    return QueryStats(
        query_id=query_id,
        executions=executions,
        rank_score=rank_score,
        unique_companies=0,
        researchable_leads=0,
        qualified_leads=0,
        novel_leads=0,
    )


def config(budget: int) -> SelectionConfig:
    return SelectionConfig(daily_query_budget=budget, pool_ratios=dict(RATIOS))


def outcome(plan, pool):
    return next(item for item in plan.per_pool if item.pool is pool)


def test_real_config_file_loads():
    loaded = load_selection_config()
    assert loaded.daily_query_budget >= 1
    assert set(loaded.pool_ratios) == set(POOL_ORDER)


def test_ratios_that_do_not_add_up_are_refused(tmp_path):
    path = tmp_path / "discovery.yaml"
    path.write_text(
        "daily_query_budget: 2\npool_ratios:\n  pinned: 0.2\n  proven: 0.6\n  candidate: 0.1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must add up to 1"):
        load_selection_config(path)


def test_missing_pool_is_refused(tmp_path):
    path = tmp_path / "discovery.yaml"
    path.write_text("daily_query_budget: 2\npool_ratios:\n  pinned: 0.4\n  proven: 0.6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing these pools"):
        load_selection_config(path)


def test_empty_pinned_and_proven_hand_everything_to_candidate():
    pickable = [
        spec(29, QueryPool.CANDIDATE, cadence_days=7),
        spec(30, QueryPool.CANDIDATE),
        spec(31, QueryPool.CANDIDATE),
    ]
    plan = select_queries(pickable, stats={}, config=config(2))

    assert [s.query_id for s in plan.chosen] == [29, 30]
    assert plan.unmet_budget == 0
    candidate = outcome(plan, QueryPool.CANDIDATE)
    assert (candidate.target, candidate.available, candidate.chosen) == (0, 3, 2)
    assert candidate.received == 2


def test_budget_that_cannot_be_filled_is_reported_not_swallowed():
    plan = select_queries([spec(29, QueryPool.CANDIDATE)], stats={}, config=config(2))
    assert len(plan.chosen) == 1
    assert plan.unmet_budget == 1


def test_spare_budget_is_not_all_eaten_by_pinned():
    pickable = (
        [spec(i, QueryPool.PINNED) for i in range(1, 21)]
        + [spec(i, QueryPool.PROVEN) for i in range(100, 103)]
        + [spec(i, QueryPool.CANDIDATE) for i in range(200, 205)]
    )
    stats = {i: stats_of(i, rank_score=0.5) for i in range(100, 103)}
    plan = select_queries(pickable, stats=stats, config=config(10))

    assert len(plan.chosen) == 10
    assert outcome(plan, QueryPool.PINNED).chosen == 4
    assert outcome(plan, QueryPool.PROVEN).chosen == 3
    assert outcome(plan, QueryPool.CANDIDATE).chosen == 3


def test_full_pools_get_exactly_their_ratio():
    pickable = (
        [spec(i, QueryPool.PINNED) for i in range(1, 4)]
        + [spec(i, QueryPool.PROVEN) for i in range(100, 108)]
        + [spec(i, QueryPool.CANDIDATE) for i in range(200, 205)]
    )
    stats = {i: stats_of(i, rank_score=1.0 / i) for i in range(100, 108)}
    plan = select_queries(pickable, stats=stats, config=config(10))

    assert [outcome(plan, pool).chosen for pool in POOL_ORDER] == [2, 6, 2]
    assert [outcome(plan, pool).received for pool in POOL_ORDER] == [0, 0, 0]


def test_proven_is_ranked_by_score_not_by_id():
    pickable = [spec(100, QueryPool.PROVEN), spec(101, QueryPool.PROVEN)]
    stats = {100: stats_of(100, rank_score=0.31), 101: stats_of(101, rank_score=0.44)}
    plan = select_queries(pickable, stats=stats, config=config(1))
    assert [s.query_id for s in plan.chosen] == [101]


def test_candidate_is_ranked_by_fewest_runs_not_by_performance():
    pickable = [spec(200, QueryPool.CANDIDATE), spec(201, QueryPool.CANDIDATE)]
    stats = {
        200: stats_of(200, executions=9, rank_score=0.9),
        201: stats_of(201, executions=1, rank_score=0.0),
    }
    plan = select_queries(pickable, stats=stats, config=config(1))
    assert [s.query_id for s in plan.chosen] == [201]


def test_pinned_keeps_the_order_it_came_in():
    pickable = [spec(5, QueryPool.PINNED), spec(1, QueryPool.PINNED)]
    plan = select_queries(pickable, stats={}, config=config(2))
    assert [s.query_id for s in plan.chosen] == [5, 1]


def test_selection_is_deterministic_across_input_order():
    pickable = [spec(i, QueryPool.CANDIDATE) for i in (203, 200, 202, 201)]
    stats = {i: stats_of(i, executions=0) for i in (200, 201, 202, 203)}
    first = select_queries(pickable, stats=stats, config=config(2))
    second = select_queries(list(reversed(pickable)), stats=stats, config=config(2))
    assert [s.query_id for s in first.chosen] == [s.query_id for s in second.chosen] == [200, 201]


def test_proven_without_stats_is_warned_not_crashed():
    pickable = [spec(100, QueryPool.PROVEN), spec(101, QueryPool.PROVEN)]
    plan = select_queries(pickable, stats={101: stats_of(101, rank_score=0.2)}, config=config(2))

    assert [s.query_id for s in plan.chosen] == [101, 100]
    assert len(plan.warnings) == 1
    assert "100" in plan.warnings[0]


def test_shortfall_and_received_add_up():
    pickable = [spec(i, QueryPool.PROVEN) for i in range(100, 104)] + [
        spec(i, QueryPool.CANDIDATE) for i in range(200, 209)
    ]
    stats = {i: stats_of(i, rank_score=1.0 / i) for i in range(100, 104)}
    plan = select_queries(pickable, stats=stats, config=config(10))

    assert outcome(plan, QueryPool.PINNED).shortfall == 2
    assert outcome(plan, QueryPool.PROVEN).shortfall == 2
    assert outcome(plan, QueryPool.CANDIDATE).shortfall == 0
    assert outcome(plan, QueryPool.CANDIDATE).received == 4

    given = sum(item.shortfall for item in plan.per_pool)
    taken = sum(item.received for item in plan.per_pool)
    assert given == taken + plan.unmet_budget


def test_shortfall_when_nobody_can_take_it():
    plan = select_queries([spec(200, QueryPool.CANDIDATE)], stats={}, config=config(10))
    given = sum(item.shortfall for item in plan.per_pool)
    assert given == 0 + plan.unmet_budget == 9
