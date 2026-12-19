from __future__ import annotations

import pytest

from models import QueryPool, SourceType
from scripts.seed_queries import DbQuery, Seed, load_seeds, plan_seed

YAML_HEAD = "queries:\n"
ONE = """\
  - text: Kickstarter AND (collar OR sensor)
    source_type: linkedin_post
    cadence_days: 1
"""


def write(tmp_path, body: str):
    path = tmp_path / "queries.yaml"
    path.write_text(YAML_HEAD + body, encoding="utf-8")
    return path


def seed_of(text: str, *, pool=QueryPool.CANDIDATE, cadence_days=1, filters=None) -> Seed:
    from models import normalize_query_text

    return Seed(
        text=text,
        text_normalized=normalize_query_text(text),
        source_type=SourceType.LINKEDIN_POST,
        pool=pool,
        cadence_days=cadence_days,
        filters=filters or {},
    )


def row_of(query_id: int, seed: Seed, *, text=None, pool=None, cadence_days=None) -> DbQuery:
    return DbQuery(
        query_id=query_id,
        text=text if text is not None else seed.text,
        text_normalized=seed.text_normalized,
        pool=pool or seed.pool,
        cadence_days=cadence_days or seed.cadence_days,
        is_active=True,
        filters=seed.filters,
    )


def test_pool_defaults_to_candidate(tmp_path):
    seeds = load_seeds(write(tmp_path, ONE))
    assert len(seeds) == 1
    assert seeds[0].pool is QueryPool.CANDIDATE
    assert seeds[0].cadence_days == 1
    assert seeds[0].text_normalized == "kickstarter and (collar or sensor)"


def test_pool_can_be_pinned_explicitly(tmp_path):
    seeds = load_seeds(write(tmp_path, ONE + "    pool: pinned\n"))
    assert seeds[0].pool is QueryPool.PINNED


def test_unknown_key_is_refused(tmp_path):
    body = ONE.replace("cadence_days: 1", "cadance_days: 1")
    with pytest.raises(ValueError, match="unknown keys"):
        load_seeds(write(tmp_path, body))


def test_missing_required_key_is_refused(tmp_path):
    body = "  - text: x\n    source_type: linkedin_post\n"
    with pytest.raises(KeyError):
        load_seeds(write(tmp_path, body))


def test_bad_pool_value_is_refused(tmp_path):
    with pytest.raises(ValueError):
        load_seeds(write(tmp_path, ONE + "    pool: pined\n"))


def test_two_entries_that_normalize_the_same_are_refused(tmp_path):
    twin = ONE.replace("Kickstarter AND", "KICKSTARTER   AND")
    with pytest.raises(ValueError, match="same identity"):
        load_seeds(write(tmp_path, ONE + twin))


def test_empty_database_means_everything_is_new():
    seeds = [seed_of("a AND b"), seed_of("c AND d")]
    plan = plan_seed(seeds, [])
    assert plan.to_create == seeds
    assert plan.unchanged == [] and plan.differing == [] and plan.orphans == []


def test_same_row_is_unchanged():
    seed = seed_of("a AND b")
    plan = plan_seed([seed], [row_of(1, seed)])
    assert plan.to_create == []
    assert [row.query_id for _, row in plan.unchanged] == [1]


def test_learned_cadence_shows_up_as_a_difference_not_a_rewrite():
    seed = seed_of("a AND b", cadence_days=1)
    plan = plan_seed([seed], [row_of(1, seed, cadence_days=3)])
    assert plan.unchanged == []
    (_, row, diffs) = plan.differing[0]
    assert row.query_id == 1
    assert diffs == ["cadence_days: file 1, database 3"]


def test_promoted_pool_shows_up_as_a_difference():
    seed = seed_of("a AND b")
    plan = plan_seed([seed], [row_of(1, seed, pool=QueryPool.PROVEN)])
    (_, _, diffs) = plan.differing[0]
    assert diffs == [f"pool: file {QueryPool.CANDIDATE}, database {QueryPool.PROVEN}"]


def test_case_only_edit_is_reported_because_the_stored_text_stays_old():
    seed = seed_of("Kickstarter AND (sensor)")
    plan = plan_seed([seed], [row_of(1, seed, text="kickstarter and (sensor)")])
    (_, _, diffs) = plan.differing[0]
    assert diffs == ["different spelling, the database has 'kickstarter and (sensor)'"]


def test_reworded_query_leaves_the_old_row_behind_as_an_orphan():
    old = seed_of("wearable AND (collar OR sensor)")
    new = seed_of("wearable AND (collar OR sensor OR gps)")
    plan = plan_seed([new], [row_of(7, old)])
    assert plan.to_create == [new]
    assert [row.query_id for row in plan.orphans] == [7]
