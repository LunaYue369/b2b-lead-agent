from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from triggers.interactive_discovery.query.intent import (
    INTENT_SCHEMA,
    MAX_SPEND_CEILING_USD,
    DiscoveryIntent,
    IntentCallFailed,
    IntentConfig,
    IntentResult,
    build_messages,
    is_ready,
    load_intent_config,
    parse_intent_result,
    read_intent,
    to_state_dict,
)

FULL_PAYLOAD = {
    "intent": {
        "goal": "find pet tracker teams that just finished crowdfunding and need a manufacturer",
        "topics": ["pet tracker", "pet tracker collar"],
        "events": ["just finished crowdfunding"],
        "exclusions": ["pre-launch"],
        "time_said": "",
        "max_spend_usd": 0.2,
        "unsupported": [],
    },
    "clarification_question": "Should Bluetooth-only finder tags count as well?",
}

CONFIG = IntentConfig(
    model="gpt-4o-mini",
    max_tokens=800,
    temperature=0.0,
    request_timeout_seconds=30.0,
    max_clarify_rounds=3,
)


_KEEP = object()


class _FakeClient:
    def __init__(self, payload=None, *, content=_KEEP, finish_reason="stop", refusal=None):
        self._content = json.dumps(payload) if content is _KEEP else content
        self._finish_reason = finish_reason
        self._refusal = refusal
        self.kwargs: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=self._finish_reason,
                    message=SimpleNamespace(content=self._content, refusal=self._refusal),
                )
            ]
        )


class _BoomClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._boom))

    def _boom(self, **kwargs):
        raise TimeoutError("read timeout")


def test_every_property_is_listed_in_required():
    outer = INTENT_SCHEMA["schema"]
    assert set(outer["required"]) == set(outer["properties"])
    assert outer["additionalProperties"] is False

    inner = outer["properties"]["intent"]
    assert set(inner["required"]) == set(inner["properties"])
    assert inner["additionalProperties"] is False


def test_time_said_is_free_text_not_a_closed_set():
    time_said = INTENT_SCHEMA["schema"]["properties"]["intent"]["properties"]["time_said"]
    assert time_said == {"type": "string"}


def test_parse_reads_a_full_payload():
    result = parse_intent_result(FULL_PAYLOAD)

    assert (
        result.intent.goal == "find pet tracker teams that just finished crowdfunding and need a manufacturer"
    )
    assert result.intent.topics == ("pet tracker", "pet tracker collar")
    assert result.intent.events == ("just finished crowdfunding",)
    assert result.intent.exclusions == ("pre-launch",)
    assert result.intent.time_said == ""
    assert result.intent.max_spend_usd == 0.2
    assert result.intent.unsupported == ()
    assert result.clarification_question == "Should Bluetooth-only finder tags count as well?"


def test_parse_reads_an_empty_first_round():
    payload = {
        "intent": {
            "goal": "find prospect companies",
            "topics": [],
            "events": [],
            "exclusions": [],
            "time_said": "",
            "max_spend_usd": 0,
            "unsupported": [],
        },
        "clarification_question": "Which kind of device should the companies be building?",
    }

    result = parse_intent_result(payload)

    assert result.intent.topics == ()
    assert result.intent.max_spend_usd == 0.0
    assert is_ready(to_state_dict(result)["intent"]) is False


def test_parse_keeps_the_requirements_we_cannot_meet():
    payload = {
        "intent": {
            "goal": "find small tracker companies in California",
            "topics": ["tracking device"],
            "events": [],
            "exclusions": [],
            "time_said": "",
            "max_spend_usd": 0,
            "unsupported": ["only California", "under 200 people"],
        },
        "clarification_question": (
            "Should it be narrowed to one kind of device, such as pet trackers or air-quality monitors?"
        ),
    }

    result = parse_intent_result(payload)

    assert result.intent.unsupported == ("only California", "under 200 people")
    assert result.intent.topics == ("tracking device",)


def test_parse_drops_blank_entries():
    payload = {**FULL_PAYLOAD, "intent": {**FULL_PAYLOAD["intent"], "topics": ["  ", "", "collar"]}}

    result = parse_intent_result(payload)

    assert result.intent.topics == ("collar",)


def test_parse_keeps_the_time_words_exactly_as_said():
    payload = {**FULL_PAYLOAD, "intent": {**FULL_PAYLOAD["intent"], "time_said": "  the last two months "}}

    assert parse_intent_result(payload).intent.time_said == "the last two months"


def test_parse_does_not_paper_over_a_missing_field():
    payload = {"intent": {k: v for k, v in FULL_PAYLOAD["intent"].items() if k != "events"}}

    with pytest.raises(IntentCallFailed, match="events"):
        parse_intent_result(payload)


def test_parse_rejects_a_negative_spend():
    payload = {**FULL_PAYLOAD, "intent": {**FULL_PAYLOAD["intent"], "max_spend_usd": -1.0}}

    with pytest.raises(IntentCallFailed, match="max_spend_usd"):
        parse_intent_result(payload)


def test_parse_rejects_a_spend_that_is_not_a_finite_number():
    assert json.loads('{"x": NaN}')["x"] != json.loads('{"x": NaN}')["x"]

    for bad in (float("nan"), float("inf")):
        payload = {**FULL_PAYLOAD, "intent": {**FULL_PAYLOAD["intent"], "max_spend_usd": bad}}

        with pytest.raises(IntentCallFailed, match="max_spend_usd"):
            parse_intent_result(payload)


def test_parse_moves_an_impossible_spend_into_unsupported():
    payload = {**FULL_PAYLOAD, "intent": {**FULL_PAYLOAD["intent"], "max_spend_usd": 20.0}}

    result = parse_intent_result(payload)

    assert result.intent.max_spend_usd == MAX_SPEND_CEILING_USD
    assert len(result.intent.unsupported) == 1
    assert "20" in result.intent.unsupported[0]


def test_is_ready_only_looks_at_topics():
    ready = to_state_dict(parse_intent_result(FULL_PAYLOAD))["intent"]
    assert is_ready(ready) is True

    assert is_ready({**ready, "topics": []}) is False

    assert is_ready({**ready, "events": [], "time_said": "", "max_spend_usd": 0.0}) is True


def test_to_state_dict_leaves_no_tuples_behind():
    value = to_state_dict(parse_intent_result(FULL_PAYLOAD))

    assert value["intent"]["topics"] == ["pet tracker", "pet tracker collar"]
    assert isinstance(value["intent"]["topics"], list)
    assert isinstance(value["intent"]["unsupported"], list)
    assert json.loads(json.dumps(value)) == value


def test_to_state_dict_and_the_schema_carry_the_same_fields():
    in_state = set(to_state_dict(parse_intent_result(FULL_PAYLOAD))["intent"])
    in_schema = set(INTENT_SCHEMA["schema"]["properties"]["intent"]["properties"])
    assert in_state == in_schema


def test_build_messages_keeps_every_line_and_who_said_it():
    lines = [
        "User: find me some companies",
        "AI: Which kind of device should the companies be building?",
        "User: pet trackers, ideally right after a crowdfunding campaign",
    ]

    messages = build_messages(lines, feedback="")

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "\n".join(lines)


def test_read_intent_sends_the_configured_parameters():
    client = _FakeClient(FULL_PAYLOAD)

    result = read_intent(client, ["User: find me pet tracker startups"], feedback="", config=CONFIG)

    assert result.intent.topics == ("pet tracker", "pet tracker collar")
    sent = client.kwargs[0]
    assert sent["model"] == "gpt-4o-mini"
    assert sent["max_tokens"] == 800
    assert sent["temperature"] == 0.0
    assert sent["timeout"] == 30.0
    assert sent["response_format"] == {"type": "json_schema", "json_schema": INTENT_SCHEMA}


def test_read_intent_fails_loudly_when_the_answer_is_truncated():
    client = _FakeClient(FULL_PAYLOAD, finish_reason="length")

    with pytest.raises(IntentCallFailed, match="max_tokens"):
        read_intent(client, ["User: find me some companies"], feedback="", config=CONFIG)


def test_read_intent_fails_loudly_when_the_model_refuses():
    client = _FakeClient(FULL_PAYLOAD, refusal="I can't help with that")

    with pytest.raises(IntentCallFailed, match="refused"):
        read_intent(client, ["User: find me some companies"], feedback="", config=CONFIG)


def test_read_intent_fails_loudly_when_there_is_no_content():
    client = _FakeClient(content=None)

    with pytest.raises(IntentCallFailed, match="returned no content"):
        read_intent(client, ["User: find me some companies"], feedback="", config=CONFIG)


def test_read_intent_quotes_the_text_when_it_is_not_json():
    client = _FakeClient(content="this is not JSON")

    with pytest.raises(IntentCallFailed, match="this is not JSON"):
        read_intent(client, ["User: find me some companies"], feedback="", config=CONFIG)


def test_read_intent_adds_context_to_an_sdk_failure():
    with pytest.raises(IntentCallFailed, match="TimeoutError"):
        read_intent(_BoomClient(), ["User: find me some companies"], feedback="", config=CONFIG)


def test_the_real_config_file_has_every_key():
    config = load_intent_config()

    assert config.model
    assert config.max_tokens > 0
    assert config.temperature == 0.0
    assert config.request_timeout_seconds > 0
    assert config.max_clarify_rounds >= 1


def test_the_dataclasses_are_frozen():
    result = parse_intent_result(FULL_PAYLOAD)

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.intent.topics = ("other",)  # type: ignore[misc]

    assert isinstance(result, IntentResult)
    assert isinstance(result.intent, DiscoveryIntent)


def test_topic_with_a_boolean_operator_is_moved_to_unsupported():
    payload = {
        **FULL_PAYLOAD,
        "intent": {
            **FULL_PAYLOAD["intent"],
            "topics": ["pet tracker", "collar NOT supplier"],
        },
    }

    result = parse_intent_result(payload)

    assert result.intent.topics == ("pet tracker",)
    assert any("collar NOT supplier" in note for note in result.intent.unsupported)


def test_topic_that_is_a_whole_sentence_is_moved_to_unsupported():
    long_topic = "companies that are looking for an tracker manufacturing partner"
    payload = {
        **FULL_PAYLOAD,
        "intent": {**FULL_PAYLOAD["intent"], "topics": ["trackers", long_topic]},
    }

    result = parse_intent_result(payload)

    assert result.intent.topics == ("trackers",)
    assert any(long_topic in note for note in result.intent.unsupported)


def test_topics_are_lowercased_so_the_stored_column_is_uniform():
    payload = {
        **FULL_PAYLOAD,
        "intent": {**FULL_PAYLOAD["intent"], "topics": ["Pet Tracker"]},
    }

    assert parse_intent_result(payload).intent.topics == ("pet tracker",)


def test_a_normal_topic_survives_untouched():
    payload = {
        **FULL_PAYLOAD,
        "intent": {**FULL_PAYLOAD["intent"], "topics": ["noise cancelling collar"]},
    }

    result = parse_intent_result(payload)

    assert result.intent.topics == ("noise cancelling collar",)
    assert result.intent.unsupported == ()


def test_the_latest_feedback_is_repeated_as_its_own_message():
    lines = [
        "User: find me pet tracker startups",
        "AI: Plan v1, 2 queries, about $0.16. What I understood: …",
        "User: no crowdfunding ones",
    ]

    messages = build_messages(lines, feedback="no crowdfunding ones")

    assert len(messages) == 3
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"].endswith("no crowdfunding ones")
    assert messages[1]["content"] == "\n".join(lines)


def test_no_feedback_means_no_extra_message():
    for blank in ("", "   ", "\n"):
        assert len(build_messages(["User: find me some companies"], feedback=blank)) == 2


def test_the_feedback_reaches_the_model():
    client = _FakeClient(FULL_PAYLOAD)

    read_intent(
        client,
        ["User: find me some companies", "User: no crowdfunding ones"],
        feedback="no crowdfunding ones",
        config=CONFIG,
    )

    sent = client.kwargs[0]["messages"]
    assert len(sent) == 3
    assert "no crowdfunding ones" in sent[-1]["content"]


def test_an_exclusion_that_is_also_the_event_is_dropped_and_said_out_loud():
    payload = {
        **FULL_PAYLOAD,
        "intent": {
            **FULL_PAYLOAD["intent"],
            "events": ["crowdfunding on Kickstarter or Indiegogo"],
            "exclusions": ["Kickstarter", "indiegogo", "pre-launch"],
        },
    }

    result = parse_intent_result(payload)

    assert result.intent.exclusions == ("pre-launch",)
    notes = [n for n in result.intent.unsupported if "kept as wanted" in n]
    assert notes == [
        '"Kickstarter" also appears in the events to look for, so it is kept as wanted and not avoided',
        '"indiegogo" also appears in the events to look for, so it is kept as wanted and not avoided',
    ]


def test_an_exclusion_that_is_also_a_topic_is_dropped():
    payload = {
        **FULL_PAYLOAD,
        "intent": {
            **FULL_PAYLOAD["intent"],
            "topics": ["pet tracker"],
            "exclusions": ["pet tracker"],
        },
    }

    result = parse_intent_result(payload)

    assert result.intent.exclusions == ()
    assert any("also appears in the category terms" in note for note in result.intent.unsupported)


def test_an_exclusion_only_matches_whole_words():
    payload = {
        **FULL_PAYLOAD,
        "intent": {
            **FULL_PAYLOAD["intent"],
            "events": ["crowdfunding on Kickstarter"],
            "exclusions": ["kick"],
        },
    }

    assert parse_intent_result(payload).intent.exclusions == ("kick",)
