from __future__ import annotations

import datetime as dt
import json
import random

import pytest

from models import KnownQuery, LeadHit, LeadStatus, QueryPool, QueryTotals
from query_intelligence.knowledge import build_knowledge, load_avoid, pick_relevant

RAN_AT = dt.datetime(2026, 9, 2, 14, 3, tzinfo=dt.UTC)


def _query(
    query_id: int,
    *,
    text: str | None = None,
    topics: tuple[str, ...] = (),
    is_active: bool = True,
    last_run_at: dt.datetime | None = RAN_AT,
):
    return KnownQuery(
        query_id=query_id,
        text=text if text is not None else f"query-{query_id}",
        pool=QueryPool.CANDIDATE,
        cadence_days=1,
        is_active=is_active,
        last_run_at=last_run_at,
        topics=topics,
    )


def _hit(query_id: int, lead_id: int, status: LeadStatus, score: int | None, *, cooling=False):
    return LeadHit(
        query_id=query_id,
        lead_id=lead_id,
        display_name=f"lead-{lead_id}",
        status=status,
        score=score,
        in_cooldown=cooling,
    )


def _build(queries, totals, hits):
    relevant = [(query, (("tag", "tag", "text"),)) for query in queries]
    return build_knowledge(avoid=(), topics=["tag"], relevant=relevant, totals=totals, hits=hits)


def test_load_avoid_reads_the_real_config():
    notes = load_avoid()

    assert notes, "the config has no avoid entry at all"
    for note in notes:
        assert note.key and note.key == note.key.lower(), note
        assert note.scope == "query", note
        assert len(note.statement) > 20, note
        assert note.source, note
        assert "\n" not in note.statement and "\n" not in note.source, note


def test_avoid_keys_are_unique():
    keys = [note.key for note in load_avoid()]

    assert len(keys) == len(set(keys)), keys


def test_avoid_goes_into_knowledge_whole():
    notes = load_avoid()

    knowledge = build_knowledge(avoid=notes, topics=[], relevant=(), totals={}, hits=())

    assert len(knowledge["avoid"]) == len(notes)
    assert knowledge["avoid"][0]["key"] == notes[0].key


def test_hits_are_deduped_per_lead():
    hits = [
        _hit(30, 1301, LeadStatus.EXCLUDED, 34),
        _hit(30, 1301, LeadStatus.EXCLUDED, 34),
        _hit(30, 1288, LeadStatus.PUSHED, 67),
    ]

    knowledge = _build([_query(30)], {}, hits)

    assert knowledge["known_queries"][0]["leads"]["total"] == 2


def test_counts_split_excluded_and_cooling():
    hits = [
        _hit(30, 1, LeadStatus.EXCLUDED, 8),
        _hit(30, 2, LeadStatus.PUSHED, 71, cooling=True),
        _hit(30, 3, LeadStatus.NEW, None),
    ]

    leads = _build([_query(30)], {}, hits)["known_queries"][0]["leads"]

    assert (leads["total"], leads["excluded"], leads["in_cooldown"]) == (3, 1, 1)


def test_known_lead_total_dedups_across_queries():
    hits = [
        _hit(30, 1301, LeadStatus.EXCLUDED, 34),
        _hit(31, 1301, LeadStatus.EXCLUDED, 34),
        _hit(31, 1288, LeadStatus.PUSHED, 67),
    ]

    knowledge = _build([_query(30), _query(31)], {}, hits)

    per_query = [item["leads"]["total"] for item in knowledge["known_queries"]]
    assert per_query == [1, 2]
    assert knowledge["known_lead_total"] == 2


def test_a_query_that_never_ran_gets_zeros_not_none():
    item = _build([_query(44, is_active=False, last_run_at=None)], {}, ())["known_queries"][0]

    assert item["executions"] == 0
    assert item["unique_companies"] == 0
    assert item["novel_leads"] == 0
    assert item["qualified_leads"] == 0
    assert item["last_run_at"] == ""
    assert item["is_active"] is False


def test_totals_are_matched_by_query_id():
    totals = {
        31: QueryTotals(
            executions=12, unique_companies=418, researchable_leads=140, qualified_leads=61, novel_leads=203
        )
    }

    knowledge = _build([_query(30), _query(31)], totals, ())

    assert knowledge["known_queries"][0]["executions"] == 0
    assert knowledge["known_queries"][1]["executions"] == 12
    assert knowledge["known_queries"][1]["novel_leads"] == 203


def test_examples_take_one_from_each_bucket():
    hits = [
        _hit(30, 1, LeadStatus.EXCLUDED, 12),
        _hit(30, 2, LeadStatus.EXCLUDED, 34),
        _hit(30, 3, LeadStatus.PUSHED, 67),
        _hit(30, 4, LeadStatus.NEW, 22),
    ]

    examples = _build([_query(30)], {}, hits)["known_queries"][0]["leads"]["examples"]

    assert [item["lead_id"] for item in examples] == [2, 3]


def test_examples_fall_back_to_the_other_bucket():
    hits = [
        _hit(30, 1, LeadStatus.EXCLUDED, 34),
        _hit(30, 2, LeadStatus.EXCLUDED, 12),
        _hit(30, 3, LeadStatus.EXCLUDED, 8),
    ]

    examples = _build([_query(30)], {}, hits)["known_queries"][0]["leads"]["examples"]

    assert [item["lead_id"] for item in examples] == [1, 2]


def test_examples_are_capped_at_two():
    hits = [_hit(30, i, LeadStatus.PUSHED, 90 - i) for i in range(1, 9)]

    examples = _build([_query(30)], {}, hits)["known_queries"][0]["leads"]["examples"]

    assert len(examples) == 2


def test_examples_do_not_depend_on_row_order():
    hits = [
        _hit(30, 5, LeadStatus.EXCLUDED, 34),
        _hit(30, 9, LeadStatus.EXCLUDED, 34),
        _hit(30, 2, LeadStatus.PUSHED, 67),
        _hit(30, 7, LeadStatus.PUSHED, 67),
    ]
    first = _build([_query(30)], {}, hits)["known_queries"][0]["leads"]["examples"]

    shuffled = list(hits)
    random.Random(0).shuffle(shuffled)
    again = _build([_query(30)], {}, shuffled)["known_queries"][0]["leads"]["examples"]

    assert [item["lead_id"] for item in first] == [5, 2]
    assert again == first


def test_a_lead_that_was_never_scored_ranks_last():
    hits = [
        _hit(30, 1, LeadStatus.NEW, None),
        _hit(30, 2, LeadStatus.NEW, 3),
    ]

    examples = _build([_query(30)], {}, hits)["known_queries"][0]["leads"]["examples"]

    assert [item["lead_id"] for item in examples] == [2, 1]
    assert examples[1]["score"] == 0


def test_knowledge_is_plain_json():
    knowledge = _build([_query(30)], {}, [_hit(30, 1, LeadStatus.EXCLUDED, 34)])

    dumped = json.dumps(knowledge, ensure_ascii=False)

    assert '"pool": "candidate"' in dumped
    assert '"status": "excluded"' in dumped
    assert '"last_run_at": "2026-09-02"' in dumped


def test_knowledge_has_exactly_four_keys():
    knowledge = _build((), {}, ())

    assert set(knowledge) == {"avoid", "topics_searched", "known_queries", "known_lead_total"}


def test_hits_for_an_unknown_query_are_not_invented():
    knowledge = _build([_query(30)], {}, [_hit(99, 1, LeadStatus.NEW, 5)])

    assert [item["id"] for item in knowledge["known_queries"]] == [30]
    assert knowledge["known_queries"][0]["leads"]["total"] == 0
    assert knowledge["known_lead_total"] == 1


@pytest.mark.parametrize("missing", ["key", "scope", "statement", "source"])
def test_load_avoid_refuses_a_note_with_a_missing_field(tmp_path, missing):
    note = {"key": "k", "scope": "query", "statement": "s", "source": "src"}
    note.pop(missing)
    path = tmp_path / "query_knowledge.yaml"
    path.write_text(
        "avoid:\n"
        + "".join(f"  {'- ' if i == 0 else '  '}{k}: {v}\n" for i, (k, v) in enumerate(note.items())),
        encoding="utf-8",
    )

    with pytest.raises(KeyError):
        load_avoid(path)


SEED_29 = "looking for a hardware manufacturing partner"
SEED_30 = 'Kickstarter AND (collar OR sensor OR "item finder")'
SEED_31 = "wearable AND (collar OR sensor OR gps)"


def _seeds():
    return [_query(29, text=SEED_29), _query(30, text=SEED_30), _query(31, text=SEED_31)]


def _one(queries, topics):
    (picked,) = pick_relevant(queries, topics)
    return picked[1]


def test_only_the_queries_whose_text_contains_the_topic_come_back():
    picked = pick_relevant(_seeds(), ["collar"])

    assert [query.query_id for query, _ in picked] == [30, 31]
    assert all(matched == (("collar", "collar", "text"),) for _, matched in picked)


def test_a_topic_nobody_wrote_about_returns_nothing():
    assert pick_relevant(_seeds(), ["pet tracker"]) == []


def test_no_topics_means_no_relevant_queries():
    assert pick_relevant(_seeds(), []) == []


def test_quotes_and_parens_do_not_block_a_match():
    picked = pick_relevant(_seeds(), ["item finder"])

    assert [query.query_id for query, _ in picked] == [30]


def test_a_topic_inside_a_longer_word_is_not_a_match():
    assert pick_relevant([_query(40, text="sensory AND wearable")], ["sensor"]) == []


def test_a_multi_word_topic_matches_as_one_piece_or_not_at_all():
    assert _one([_query(30, text=SEED_30)], ["item finder"]) == (("item finder", "item finder", "text"),)
    assert _one([_query(42, text="AND (item-finder OR tag)")], ["item finder"]) == (
        ("item finder", "item finder", "text"),
    )
    assert _one([_query(40, text="AND (item key finder)")], ["item finder"]) == (
        ("item finder", "finder", "head"),
    )


def test_the_gap_inside_a_topic_is_the_only_thing_that_may_differ():
    assert pick_relevant([_query(42, text="AND (item-finder OR tag)")], ["item finder"]) != []
    assert pick_relevant([_query(43, text="AND (item  finder)")], ["item finder"]) != []


def test_the_head_word_catches_what_the_whole_phrase_misses():
    picked = pick_relevant(_seeds(), ["conference collar"])

    assert [query.query_id for query, _ in picked] == [30, 31]
    assert all(matched == (("conference collar", "collar", "head"),) for _, matched in picked)


def test_a_one_word_topic_does_not_get_a_second_try():
    assert _one([_query(30, text=SEED_30)], ["collar"]) == (("collar", "collar", "text"),)


def test_a_head_word_that_is_too_short_is_not_used():
    assert pick_relevant([_query(44, text="AND (vitamin OR c OR tag)")], ["vitamin c"]) == []


def test_an_exact_match_ranks_above_a_head_word_match():
    queries = [
        _query(50, text="AND (conference collar OR tag)"),
        _query(49, text="AND (collar OR sensor)"),
    ]

    picked = pick_relevant(queries, ["conference collar"])

    assert [query.query_id for query, _ in picked] == [50, 49]
    assert picked[0][1] == (("conference collar", "conference collar", "text"),)
    assert picked[1][1] == (("conference collar", "collar", "head"),)


def test_more_matched_topics_ranks_first_then_id():
    queries = [
        _query(31, text=SEED_31),
        _query(30, text=SEED_30),
        _query(50, text="collar AND sensor AND kickstarter"),
    ]

    picked = pick_relevant(queries, ["collar", "sensor"])

    assert [query.query_id for query, _ in picked] == [30, 31, 50]
    assert all(
        matched == (("collar", "collar", "text"), ("sensor", "sensor", "text")) for _, matched in picked
    )


def test_the_number_of_known_queries_is_capped():
    many = [_query(i, text=f"collar AND topic-{i}") for i in range(100, 130)]

    picked = pick_relevant(many, ["collar"])

    assert len(picked) == 12
    assert [query.query_id for query, _ in picked] == list(range(100, 112))


def test_a_query_that_remembers_its_topics_matches_word_for_word():
    query = _query(44, text="pet tracker AND (collar OR trackers)", topics=("pet tracker",))

    (picked_query, matched) = pick_relevant([query], ["pet tracker"])[0]

    assert picked_query.query_id == 44
    assert matched == (("pet tracker", "pet tracker", "topics"),)


def test_topics_are_compared_after_the_same_normalisation_as_query_text():
    query = _query(44, text="whatever", topics=("Pet  Tracker",))

    assert pick_relevant([query], ["pet tracker"]) != []


def test_a_query_with_topics_still_falls_back_to_its_text():
    query = _query(44, text="pet tracker AND (collar OR trackers)", topics=("pet tracker",))

    (_, matched) = pick_relevant([query], ["trackers"])[0]

    assert matched == (("trackers", "trackers", "text"),)


def test_matching_the_topics_ranks_above_guessing_the_text():
    remembered = _query(44, text="whatever AND (mic)", topics=("pet tracker",))
    guessed = _query(30, text="pet tracker AND (collar OR trackers)")

    picked = pick_relevant([guessed, remembered], ["pet tracker"])

    assert [(query.query_id, matched[0][2]) for query, matched in picked] == [
        (44, "topics"),
        (30, "text"),
    ]


def test_the_topics_that_were_searched_are_recorded():
    knowledge = build_knowledge(avoid=(), topics=["pet tracker"], relevant=(), totals={}, hits=())

    assert knowledge["topics_searched"] == ["pet tracker"]
    assert knowledge["known_queries"] == []
    assert knowledge["known_lead_total"] == 0


def test_matched_topics_always_has_all_three_keys():
    relevant = [(_query(30, text=SEED_30), (("conference collar", "collar", "head"),))]

    knowledge = build_knowledge(avoid=(), topics=["conference collar"], relevant=relevant, totals={}, hits=())

    assert knowledge["known_queries"][0]["matched_topics"] == [
        {"topic": "conference collar", "matched": "collar", "how": "head"}
    ]


def test_knowledge_says_how_each_topic_was_matched():
    remembered = _query(44, text="whatever", topics=("pet tracker",))
    relevant = [(remembered, (("pet tracker", "pet tracker", "topics"),))]

    knowledge = build_knowledge(avoid=(), topics=["pet tracker"], relevant=relevant, totals={}, hits=())

    assert knowledge["known_queries"][0]["matched_topics"][0]["how"] == "topics"
    assert knowledge["known_queries"][0]["topics"] == ["pet tracker"]
