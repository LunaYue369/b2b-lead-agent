from __future__ import annotations

import json

import pytest

from adapters.harvestapi_posts import (
    HarvestApiPostsAdapter,
    RecordedPostsAdapter,
    _actor_company,
    build_input,
    read_dataset,
    to_raw_signal,
    write_dataset,
)
from models import QueryPool, QuerySpec, SourceType


def test_a_profile_author_has_no_company_here():
    author = {"type": "profile", "id": "ACoAAxxxx", "name": "Someone"}
    assert _actor_company(author, "ext-1") is None


def test_a_company_author_becomes_a_strong_ref():
    author = {
        "type": "company",
        "id": 106000010,
        "name": "Lumora",
        "linkedinUrl": "https://www.linkedin.com/company/lumora/",
    }
    ref = _actor_company(author, "ext-1")

    assert ref is not None
    assert ref.name == "Lumora"
    assert ref.linkedin_company_id == "106000010"
    assert ref.identity_key == ("li_id", "106000010")


def test_a_company_author_without_a_name_blows_up():
    author = {
        "type": "company",
        "id": 106000010,
        "linkedinUrl": "https://www.linkedin.com/company/lumora/",
    }
    with pytest.raises(ValueError, match="has no name"):
        _actor_company(author, "ext-1")


def test_the_error_says_which_post_it_came_from():
    author = {"type": "company", "id": 1, "name": ""}
    with pytest.raises(ValueError, match="ext-42"):
        _actor_company(author, "ext-42")


def _spec(text: str = "wearable AND sensor", source_type: SourceType = SourceType.LINKEDIN_POST):
    return QuerySpec(
        query_id=30,
        text=text,
        source_type=source_type,
        pool=QueryPool.CANDIDATE,
        cadence_days=1,
        filters={},
    )


def test_one_query_one_apify_run(monkeypatch):
    seen: dict = {}

    def fake_from_apify(queries, **kwargs):
        seen["queries"] = queries
        seen.update(kwargs)
        return [], 120, []

    monkeypatch.setattr("adapters.harvestapi_posts.from_apify", fake_from_apify)

    adapter = HarvestApiPostsAdapter()
    adapter.fetch(_spec(), max_items=40)

    assert seen["queries"] == ["wearable AND sensor"]
    assert seen["max_posts_per_query"] == 40
    assert adapter.billed_items() == 120


def test_a_query_from_another_source_is_refused():
    adapter = HarvestApiPostsAdapter()
    with pytest.raises(ValueError, match="linkedin_post"):
        adapter.fetch(_spec(source_type=SourceType.LINKEDIN_COMPANY), max_items=40)


def test_billed_items_before_any_fetch_raises():
    with pytest.raises(RuntimeError, match="fetch has not run yet"):
        HarvestApiPostsAdapter().billed_items()


def test_recorded_adapter_replays_only_the_matching_query(tmp_path):
    dataset = [
        _recorded_item("p-1", "wearable AND sensor"),
        _recorded_item("p-2", "wearable AND sensor"),
        _recorded_item("p-3", "Kickstarter AND sensor"),
    ]
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    adapter = RecordedPostsAdapter(path)

    got = adapter.fetch(_spec("wearable AND sensor"), max_items=40)
    assert [s.external_id for s in got] == ["p-1", "p-2"]
    assert adapter.billed_items() == 2

    assert len(adapter.fetch(_spec("wearable AND sensor"), max_items=1)) == 1

    assert adapter.fetch(_spec("nothing recorded"), max_items=40) == []


def _recorded_item(external_id: str, query_text: str) -> dict:
    return {
        "id": external_id,
        "type": "post",
        "linkedinUrl": f"https://www.linkedin.com/posts/{external_id}",
        "content": "we are looking for a manufacturing partner",
        "postedAt": {"date": "2026-08-26 10:00:00"},
        "query": {"search": query_text},
        "author": {
            "type": "profile",
            "id": "ACoAAxxxx",
            "name": "Someone",
            "info": "Founder at Ridgeline Trackers",
            "linkedinUrl": "https://www.linkedin.com/in/someone",
        },
    }


def test_the_raw_dataset_is_written_verbatim_before_any_filtering(monkeypatch, tmp_path):
    batches = [
        [_recorded_item("p-1", "wearable AND sensor"), {"type": "comment", "id": "c-1"}],
        [_recorded_item("p-2", "Kickstarter AND sensor")],
    ]

    def fake_from_apify(queries, **kwargs):
        items = batches.pop(0)
        posts = [i for i in items if i.get("type") == "post"]
        return [to_raw_signal(i) for i in posts], len(items), items

    monkeypatch.setattr("adapters.harvestapi_posts.from_apify", fake_from_apify)

    dump = tmp_path / "harvest_run1_2026-09-02.json.gz"
    adapter = HarvestApiPostsAdapter(dump_path=dump)

    adapter.fetch(_spec("wearable AND sensor"), max_items=40)
    assert [i["id"] for i in read_dataset(dump)] == ["p-1", "c-1"]

    adapter.fetch(_spec("Kickstarter AND sensor"), max_items=40)
    assert [i["id"] for i in read_dataset(dump)] == ["p-1", "c-1", "p-2"]

    assert dump.read_bytes()[:2] == b"\x1f\x8b"


def test_no_dump_path_means_no_file(monkeypatch, tmp_path):

    def fake_from_apify(queries, **kwargs):
        return [], 0, [{"type": "post", "id": "x"}]

    monkeypatch.setattr("adapters.harvestapi_posts.from_apify", fake_from_apify)

    HarvestApiPostsAdapter().fetch(_spec(), max_items=40)
    assert list(tmp_path.iterdir()) == []


def test_read_dataset_accepts_both_shapes(tmp_path):
    items = [_recorded_item("p-1", "q")]

    plain = tmp_path / "a.json"
    plain.write_text(json.dumps(items), encoding="utf-8")
    assert read_dataset(plain) == items

    packed = tmp_path / "b.json.gz"
    write_dataset(packed, items)
    assert read_dataset(packed) == items

    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.json", "b.json.gz"]


def test_empty_filters_changes_nothing_about_the_request():
    assert build_input(["x"], max_posts_per_query=40) == build_input(
        ["x"], max_posts_per_query=40, filters={}
    )


def test_a_filter_cannot_override_a_fixed_parameter():
    request = build_input(["x"], max_posts_per_query=40, filters={"maxPosts": 9999})

    assert request["maxPosts"] == 40


def test_a_cutoff_date_is_sent_instead_of_the_level():
    dated = build_input(["x"], max_posts_per_query=40, posted_since="2026-07-28")
    level = build_input(["x"], max_posts_per_query=40, posted_limit="month")

    assert dated["postedLimitDate"] == "2026-07-28" and "postedLimit" not in dated
    assert level["postedLimit"] == "month" and "postedLimitDate" not in level


def test_a_known_filter_reaches_the_request():
    request = build_input(["x"], max_posts_per_query=40, filters={"authorKeywords": "Founder OR CTO"})

    assert request["authorKeywords"] == "Founder OR CTO"
