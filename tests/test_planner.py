from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import pytest

from triggers.interactive_discovery.query.planner import (
    PLAN_SCHEMA,
    QUERY_MAX_BOOLEANS,
    QUERY_MAX_CHARS,
    PlannerCallFailed,
    PlannerConfig,
    build_assumptions,
    build_planner_messages,
    check_query,
    draft_queries,
    estimate_cost_usd,
    load_planner_config,
    parse_plan,
    screen_queries,
)

GOOD = 'Kickstarter AND (collar OR "item finder")'


def test_a_well_formed_query_has_no_problems():
    assert check_query(GOOD, filters={"authorKeywords": "Founder OR CTO"}) == ()


def test_blank_query_is_refused_and_stops_there():
    assert check_query("   ", filters={}) == ("it is empty",)


def test_a_too_long_query_is_refused():
    long_query = "sensor OR " * 60
    problems = check_query(long_query, filters={})

    assert any(str(QUERY_MAX_CHARS) in p for p in problems)


def test_too_many_boolean_operators_are_counted():
    problems = check_query("a AND (b OR c OR d OR e OR f OR g)", filters={})

    assert any("6 AND/OR/NOT" in p for p in problems)
    assert any(str(QUERY_MAX_BOOLEANS) in p for p in problems)


def test_lowercase_and_is_not_a_boolean_operator():
    assert check_query("research and development and design and test", filters={}) == ()


def test_an_operator_inside_a_word_is_not_counted():
    assert check_query("NOTebook major ANDroid", filters={}) == ()


def test_not_is_refused_on_its_own():
    problems = check_query("sensor NOT hiring", filters={})

    assert len(problems) == 1
    assert "NOT" in problems[0]


def test_chinese_in_the_query_is_refused():
    problems = check_query("定位器 AND tracker", filters={})

    assert any("定位器" in p for p in problems)


def test_an_accented_latin_name_is_not_chinese():
    assert check_query("Solenē AND collar", filters={}) == ()


def test_an_excluded_word_in_the_query_is_refused():
    problems = check_query("Kickstarter AND pre-launch", filters={}, exclusions=("pre-launch",))

    assert problems == ("it contains a term we agreed to avoid: pre-launch",)


def test_an_excluded_word_only_matches_whole_words():
    assert check_query("sensory launch", filters={}, exclusions=("sensor",)) == ()


def test_bad_filters_are_reported_not_raised():
    problems = check_query(GOOD, filters={"authorKeywords": "Founder, CTO"})

    assert len(problems) == 1
    assert problems[0].startswith("filter cannot be used: ")


def test_all_problems_come_back_at_once():
    problems = check_query(
        "定位器 AND (a OR b OR c OR d OR e OR f)",
        filters={"authorKeywords": "Founder, CTO"},
    )

    assert len(problems) == 3


def test_cost_is_queries_times_posts_times_unit_price():
    assert estimate_cost_usd(2, max_posts_per_query=40, unit_price_usd=0.002) == 0.16


def test_no_queries_costs_nothing():
    assert estimate_cost_usd(0, max_posts_per_query=40, unit_price_usd=0.002) == 0.0


def test_cost_is_rounded_to_cents():
    assert estimate_cost_usd(3, max_posts_per_query=37, unit_price_usd=0.002) == 0.22


FULL_INTENT = {
    "goal": "find pet tracker teams that just finished crowdfunding",
    "topics": ["pet tracker"],
    "events": ["just finished crowdfunding"],
    "exclusions": ["pre-launch"],
    "time_said": "this week",
    "max_spend_usd": 0.2,
    "unsupported": ["only California"],
}
KEPT = [
    {
        "text": "Kickstarter AND pet tracker",
        "filters": {"authorKeywords": "Founder OR CTO"},
    }
]


def test_assumptions_list_the_four_things_the_user_must_be_able_to_check():
    text = build_assumptions(FULL_INTENT, kept=KEPT)

    assert "find pet tracker teams that just finished crowdfunding" in text
    assert "pet tracker" in text
    assert "pre-launch" in text
    assert "only California" in text


def test_assumptions_show_the_author_filter_because_it_changes_the_results():
    assert "Founder OR CTO" in build_assumptions(FULL_INTENT, kept=KEPT)


def test_the_author_filter_is_reported_once_even_when_every_query_uses_it():
    kept = [
        {"text": "a", "filters": {"authorKeywords": "Founder OR CTO"}},
        {"text": "b", "filters": {"authorKeywords": "Founder OR CTO"}},
    ]

    assert build_assumptions(FULL_INTENT, kept=kept).count("Founder OR CTO") == 1


def test_dropped_queries_are_named_with_their_reason():
    dropped = [("sensor NOT hiring", ["it uses NOT: does not remove near-synonyms"])]

    text = build_assumptions(FULL_INTENT, kept=KEPT, dropped=dropped)

    assert "Dropped 1" in text
    assert "sensor NOT hiring" in text
    assert "does not remove near-synonyms" in text


def test_nothing_survived_says_so_first_and_asks_for_a_new_direction():
    text = build_assumptions(FULL_INTENT, kept=[], dropped=[("x", ["bad"])])

    assert text.splitlines()[0].startswith("I could not draft a single usable query")


def test_empty_fields_do_not_produce_empty_lines():
    text = build_assumptions({"goal": "find prospect companies"}, kept=[{"text": "x", "filters": {}}])

    assert text == "What I understood: find prospect companies"


def test_assumptions_do_not_crash_on_a_half_filled_intent():
    assert build_assumptions({}, kept=[]) != ""


def test_config_reads_the_repo_file():
    config = load_planner_config()

    assert config.max_queries >= 1
    assert config.unit_price_usd > 0


def test_a_missing_key_is_not_papered_over():
    import tempfile

    bad = pathlib.Path(tempfile.mkdtemp()) / "interactive.yaml"
    bad.write_text("planner:\n  max_queries: 3\n", encoding="utf-8")

    with pytest.raises(KeyError):
        load_planner_config(bad)


def test_a_zero_max_queries_is_refused():
    import tempfile

    bad = pathlib.Path(tempfile.mkdtemp()) / "interactive.yaml"
    bad.write_text("planner:\n  max_queries: 0\n  unit_price_usd: 0.002\n", encoding="utf-8")

    with pytest.raises(ValueError, match="max_queries"):
        load_planner_config(bad)


def test_a_negative_unit_price_is_refused():
    import tempfile

    bad = pathlib.Path(tempfile.mkdtemp()) / "interactive.yaml"
    bad.write_text("planner:\n  max_queries: 3\n  unit_price_usd: -1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unit_price_usd"):
        load_planner_config(bad)


def test_bad_queries_are_dropped_and_good_ones_kept():
    raw = [
        {"text": "Kickstarter AND pet tracker", "filters": {}},
        {"text": "sensor NOT hiring", "filters": {}},
        {"text": "wearable AND collar", "filters": {}},
    ]

    kept, dropped = screen_queries(raw, max_queries=3)

    assert [item["text"] for item in kept] == [
        "Kickstarter AND pet tracker",
        "wearable AND collar",
    ]
    assert [text for text, _ in dropped] == ["sensor NOT hiring"]


def test_quality_is_checked_before_the_count_is_capped():
    raw = [
        {"text": "a AND b", "filters": {}},
        {"text": "sensor NOT hiring", "filters": {}},
        {"text": "c AND d", "filters": {}},
        {"text": "e AND f", "filters": {}},
    ]

    kept, _dropped = screen_queries(raw, max_queries=3)

    assert [item["text"] for item in kept] == ["a AND b", "c AND d", "e AND f"]


def test_extra_queries_beyond_the_cap_are_dropped_with_a_reason():
    raw = [{"text": f"q{i} AND x", "filters": {}} for i in range(5)]

    kept, dropped = screen_queries(raw, max_queries=2)

    assert len(kept) == 2
    assert len(dropped) == 3
    assert all("over the limit of 2 queries" in problems[0] for _text, problems in dropped)


def test_screening_passes_the_exclusions_down():
    raw = [{"text": "Kickstarter AND pre-launch", "filters": {}}]

    kept, dropped = screen_queries(raw, exclusions=("pre-launch",), max_queries=3)

    assert kept == []
    assert "pre-launch" in dropped[0][1][0]


def test_kept_queries_come_back_in_the_plan_shape():
    raw = [{"text": "a AND b", "filters": {"authorKeywords": "Founder OR CTO"}}]

    kept, _dropped = screen_queries(raw, max_queries=3)

    assert kept == [{"text": "a AND b", "filters": {"authorKeywords": "Founder OR CTO"}}]


def test_screening_copies_the_filters_instead_of_sharing_them():
    shared = {"authorKeywords": "Founder OR CTO"}
    raw = [{"text": "a AND b", "filters": shared}]

    kept, _dropped = screen_queries(raw, max_queries=3)
    kept[0]["filters"]["authorKeywords"] = "CEO"

    assert shared == {"authorKeywords": "Founder OR CTO"}


INTENT = {
    "goal": "find pet tracker teams that just finished crowdfunding",
    "topics": ["pet tracker"],
    "events": ["just finished crowdfunding"],
    "exclusions": ["pre-launch"],
    "time_said": "this week",
    "max_spend_usd": 0.2,
    "unsupported": ["only California"],
}

KNOWLEDGE = {"avoid": [], "topics_searched": ["pet tracker"], "known_queries": [], "known_lead_total": 0}

LINES = ("User: find me pet tracker startups", "AI: Plan v1, …", "User: drop the second one")

CONFIG = PlannerConfig(
    model="gpt-4o-mini",
    max_tokens=800,
    temperature=0.0,
    request_timeout_seconds=30.0,
    max_queries=3,
    unit_price_usd=0.002,
)

_KEEP = object()


class _FakeClient:
    def __init__(self, *, content=_KEEP, finish_reason="stop", refusal=None, boom=None):
        self._content = None if content is _KEEP else content
        self._finish_reason = finish_reason
        self._refusal = refusal
        self._boom = boom
        self.seen: dict = {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.seen = kwargs
        if self._boom is not None:
            raise self._boom
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=self._finish_reason,
                    message=SimpleNamespace(content=self._content, refusal=self._refusal),
                )
            ]
        )


def test_the_schema_requires_every_property_it_declares():

    def walk(node):
        if node.get("type") != "object":
            if node.get("type") == "array":
                walk(node["items"])
            return
        assert node["additionalProperties"] is False, node
        assert set(node["required"]) == set(node["properties"]), node
        for child in node["properties"].values():
            walk(child)

    assert PLAN_SCHEMA["strict"] is True
    walk(PLAN_SCHEMA["schema"])


def test_the_prompt_carries_the_cap_from_the_config_not_a_hardcoded_number():
    messages = build_planner_messages(
        INTENT, KNOWLEDGE, lines=LINES, feedback="", previous_plan=None, max_queries=7
    )

    assert "at most 7 search" in messages[0]["content"]
    assert "__MAX_QUERIES__" not in messages[0]["content"]


def test_only_the_four_fields_with_a_consumer_are_fed_to_the_model():
    messages = build_planner_messages(
        INTENT, KNOWLEDGE, lines=(), feedback="", previous_plan=None, max_queries=3
    )
    payload = json.loads(messages[1]["content"])

    assert set(payload["intent"]) == {"goal", "topics", "events", "exclusions"}


def test_the_conversation_is_fed_so_that_replanning_can_change_anything():
    messages = build_planner_messages(
        INTENT,
        KNOWLEDGE,
        lines=LINES,
        feedback="drop the second one",
        previous_plan={"version": 1, "queries": [{"text": "a", "filters": {}}]},
        max_queries=3,
    )
    payload = json.loads(messages[1]["content"])

    assert payload["conversation"] == list(LINES)
    assert payload["previous_plan"] == {"version": 1, "queries": ["a"]}


def test_the_first_draft_says_there_is_no_previous_plan():
    messages = build_planner_messages(
        INTENT, KNOWLEDGE, lines=LINES, feedback="", previous_plan={}, max_queries=3
    )

    assert json.loads(messages[1]["content"])["previous_plan"] is None


def test_the_payload_keeps_chinese_readable():
    messages = build_planner_messages(
        INTENT, KNOWLEDGE, lines=LINES, feedback="", previous_plan=None, max_queries=3
    )

    assert "find pet tracker teams that just finished crowdfunding" in messages[1]["content"]


def test_a_full_answer_becomes_the_plan_shape():
    draft = parse_plan(
        {"queries": [{"text": " Kickstarter AND pet tracker ", "authorKeywords": "Founder OR CTO"}]}
    )

    assert draft.queries == (
        {"text": "Kickstarter AND pet tracker", "filters": {"authorKeywords": "Founder OR CTO"}},
    )


def test_an_empty_author_filter_is_dropped_not_kept_as_a_blank():
    draft = parse_plan({"queries": [{"text": "a", "authorKeywords": "   "}]})

    assert draft.queries[0]["filters"] == {}
    assert check_query("a", filters={"authorKeywords": ""}) != ()


def test_the_model_order_is_kept_because_the_cap_relies_on_it():
    draft = parse_plan(
        {
            "queries": [
                {"text": "first", "authorKeywords": ""},
                {"text": "second", "authorKeywords": ""},
                {"text": "third", "authorKeywords": ""},
            ],
        }
    )

    assert [q["text"] for q in draft.queries] == ["first", "second", "third"]


def test_a_bad_query_is_carried_out_not_refused_here():
    draft = parse_plan({"queries": [{"text": "定位器 NOT supplier", "authorKeywords": ""}]})

    assert draft.queries[0]["text"] == "定位器 NOT supplier"
    assert check_query(draft.queries[0]["text"], filters={}) != ()


def test_a_missing_field_blows_up_with_the_answer_attached():
    with pytest.raises(PlannerCallFailed, match="missing a field"):
        parse_plan({})

    with pytest.raises(PlannerCallFailed, match="missing the field"):
        parse_plan({"queries": [{"text": "a"}]})


def test_queries_that_is_not_a_list_blows_up():
    with pytest.raises(PlannerCallFailed, match="must be a list"):
        parse_plan({"queries": "a"})


def test_a_query_that_is_not_an_object_blows_up():
    with pytest.raises(PlannerCallFailed, match="not an object"):
        parse_plan({"queries": ["a"]})


def test_a_good_call_comes_back_parsed():
    client = _FakeClient(content=json.dumps({"queries": [{"text": "a", "authorKeywords": ""}]}))

    draft = draft_queries(
        client,
        intent=INTENT,
        knowledge=KNOWLEDGE,
        lines=LINES,
        feedback="",
        previous_plan=None,
        config=CONFIG,
    )

    assert draft.queries == ({"text": "a", "filters": {}},)
    assert client.seen["model"] == CONFIG.model
    assert client.seen["max_tokens"] == CONFIG.max_tokens
    assert client.seen["temperature"] == CONFIG.temperature
    assert client.seen["timeout"] == CONFIG.request_timeout_seconds
    assert client.seen["response_format"]["json_schema"] is PLAN_SCHEMA


def test_a_truncated_answer_is_not_treated_as_an_answer():
    client = _FakeClient(content='{"queries": [{"text": "Kick', finish_reason="length")

    with pytest.raises(PlannerCallFailed, match="cut off"):
        draft_queries(
            client,
            intent=INTENT,
            knowledge=KNOWLEDGE,
            lines=LINES,
            feedback="",
            previous_plan=None,
            config=CONFIG,
        )


def test_a_refusal_is_not_treated_as_an_answer():
    client = _FakeClient(content=None, refusal="I cannot help with that")

    with pytest.raises(PlannerCallFailed, match="refused"):
        draft_queries(
            client,
            intent=INTENT,
            knowledge=KNOWLEDGE,
            lines=LINES,
            feedback="",
            previous_plan=None,
            config=CONFIG,
        )


def test_no_content_is_not_treated_as_an_answer():
    client = _FakeClient(content=None)

    with pytest.raises(PlannerCallFailed, match="returned no content"):
        draft_queries(
            client,
            intent=INTENT,
            knowledge=KNOWLEDGE,
            lines=LINES,
            feedback="",
            previous_plan=None,
            config=CONFIG,
        )


def test_a_non_json_answer_brings_the_original_text_along():
    client = _FakeClient(content="Sorry, here are a few search strings:")

    with pytest.raises(PlannerCallFailed, match="Sorry"):
        draft_queries(
            client,
            intent=INTENT,
            knowledge=KNOWLEDGE,
            lines=LINES,
            feedback="",
            previous_plan=None,
            config=CONFIG,
        )


def test_a_json_that_is_not_an_object_blows_up_here_not_later():
    client = _FakeClient(content="[]")

    with pytest.raises(PlannerCallFailed, match="not an object"):
        draft_queries(
            client,
            intent=INTENT,
            knowledge=KNOWLEDGE,
            lines=LINES,
            feedback="",
            previous_plan=None,
            config=CONFIG,
        )


def test_a_transport_error_is_wrapped_not_leaked():
    client = _FakeClient(boom=TimeoutError("read timeout"))

    with pytest.raises(PlannerCallFailed, match="request failed"):
        draft_queries(
            client,
            intent=INTENT,
            knowledge=KNOWLEDGE,
            lines=LINES,
            feedback="",
            previous_plan=None,
            config=CONFIG,
        )


def test_the_latest_feedback_is_handed_over_separately():
    messages = build_planner_messages(
        INTENT, KNOWLEDGE, lines=LINES, feedback="  drop the second one  ", previous_plan=None, max_queries=3
    )
    payload = json.loads(messages[1]["content"])

    assert payload["plan_feedback"] == "drop the second one"
    assert payload["conversation"] == list(LINES)


def test_the_first_draft_has_no_feedback():
    messages = build_planner_messages(
        INTENT, KNOWLEDGE, lines=LINES, feedback="", previous_plan=None, max_queries=3
    )

    assert json.loads(messages[1]["content"])["plan_feedback"] == ""


def test_the_payload_keys_line_up_with_the_state_fields():
    state_plan = {"version": 1, "queries": [{"text": "a", "filters": {}}], "assumptions": "…"}
    messages = build_planner_messages(
        INTENT,
        KNOWLEDGE,
        lines=LINES,
        feedback="drop the second one",
        previous_plan=state_plan,
        max_queries=3,
    )
    payload = json.loads(messages[1]["content"])

    assert set(payload) == {"intent", "knowledge", "conversation", "plan_feedback", "previous_plan"}
    assert payload["knowledge"] == KNOWLEDGE
    assert payload["conversation"] == list(LINES)
    assert payload["plan_feedback"] == "drop the second one"
    assert payload["previous_plan"]["version"] == 1
