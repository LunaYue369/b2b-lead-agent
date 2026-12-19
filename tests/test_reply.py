from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import pytest

from triggers.interactive_discovery.query.reply import (
    DECISIONS,
    REPLY_SCHEMA,
    ReplyCallFailed,
    ReplyConfig,
    build_reply_messages,
    load_reply_config,
    parse_reply,
    read_decision,
)

LINES = (
    "User: find me pet tracker startups",
    "AI: Plan v1, 1 query, about $0.08. This version goes after the moment right after a campaign.",
    "User: fine, go with that",
)

FEEDBACK = "fine, go with that"

PLAN = {
    "version": 1,
    "queries": [{"text": "Kickstarter AND pet tracker", "filters": {"authorKeywords": "Founder OR CTO"}}],
    "assumptions": "What I understood: find pet tracker teams that just finished crowdfunding",
    "estimated_cost_usd": 0.08,
}

CONFIG = ReplyConfig(model="gpt-4o-mini", max_tokens=200, temperature=0.0, request_timeout_seconds=15.0)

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


def test_every_property_is_listed_in_required():
    schema = REPLY_SCHEMA["schema"]

    assert REPLY_SCHEMA["strict"] is True
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])


def test_the_schema_enum_and_the_code_are_one_set():
    assert REPLY_SCHEMA["schema"]["properties"]["decision"]["enum"] == list(DECISIONS)


def test_the_cheapest_path_is_one_of_the_choices():
    assert "replan" in DECISIONS


def test_the_whole_conversation_goes_in_not_just_the_last_line():
    payload = json.loads(build_reply_messages(LINES, PLAN, feedback=FEEDBACK)[1]["content"])

    assert payload["conversation"] == list(LINES)


def test_only_three_things_about_the_plan_are_fed():
    payload = json.loads(build_reply_messages(LINES, PLAN, feedback=FEEDBACK)[1]["content"])

    assert set(payload["plan"]) == {"version", "queries", "estimated_cost_usd"}
    assert payload["plan"]["queries"] == ["Kickstarter AND pet tracker"]


def test_an_empty_plan_does_not_crash_the_message():
    payload = json.loads(build_reply_messages(LINES, {}, feedback=FEEDBACK)[1]["content"])

    assert payload["plan"]["queries"] == []


def test_the_payload_keeps_chinese_readable():
    assert "fine, go with that" in build_reply_messages(LINES, PLAN, feedback=FEEDBACK)[1]["content"]


def test_a_good_answer_parses():
    judgement = parse_reply({"decision": "run", "reason": "  they said 'run' with no condition attached  "})

    assert judgement.decision == "run"
    assert judgement.reason == "they said 'run' with no condition attached"


def test_every_legal_decision_parses():
    for value in DECISIONS:
        assert parse_reply({"decision": value, "reason": "x"}).decision == value


def test_an_unknown_decision_blows_up_instead_of_being_rounded():
    for bad in ("RUN", "Run", "go", "", "改"):
        with pytest.raises(ReplyCallFailed, match="only .* are valid"):
            parse_reply({"decision": bad, "reason": "x"})


def test_a_missing_field_blows_up_with_the_answer_attached():
    with pytest.raises(ReplyCallFailed, match="missing a field"):
        parse_reply({"decision": "run"})

    with pytest.raises(ReplyCallFailed, match="missing a field"):
        parse_reply({"reason": "x"})


def test_a_good_call_comes_back_parsed():
    client = _FakeClient(content=json.dumps({"decision": "run", "reason": "they said it can start"}))

    judgement = read_decision(client, LINES, PLAN, feedback=FEEDBACK, config=CONFIG)

    assert judgement.decision == "run"
    assert client.seen["model"] == CONFIG.model
    assert client.seen["max_tokens"] == CONFIG.max_tokens
    assert client.seen["temperature"] == CONFIG.temperature
    assert client.seen["timeout"] == CONFIG.request_timeout_seconds
    assert client.seen["response_format"]["json_schema"] is REPLY_SCHEMA


def test_a_truncated_answer_is_not_treated_as_an_answer():
    client = _FakeClient(content='{"decision": "ru', finish_reason="length")

    with pytest.raises(ReplyCallFailed, match="cut off"):
        read_decision(client, LINES, PLAN, feedback=FEEDBACK, config=CONFIG)


def test_a_refusal_is_not_treated_as_an_answer():
    client = _FakeClient(content=None, refusal="I cannot help with that")

    with pytest.raises(ReplyCallFailed, match="refused"):
        read_decision(client, LINES, PLAN, feedback=FEEDBACK, config=CONFIG)


def test_no_content_is_not_treated_as_an_answer():
    with pytest.raises(ReplyCallFailed, match="returned no content"):
        read_decision(_FakeClient(content=None), LINES, PLAN, feedback=FEEDBACK, config=CONFIG)


def test_a_non_json_answer_brings_the_original_text_along():
    client = _FakeClient(content="they seem to agree")

    with pytest.raises(ReplyCallFailed, match="they seem to agree"):
        read_decision(client, LINES, PLAN, feedback=FEEDBACK, config=CONFIG)


def test_a_json_that_is_not_an_object_blows_up_here_not_later():
    with pytest.raises(ReplyCallFailed, match="not an object"):
        read_decision(_FakeClient(content="3"), LINES, PLAN, feedback=FEEDBACK, config=CONFIG)


def test_a_transport_error_is_wrapped_not_leaked():
    client = _FakeClient(boom=TimeoutError("read timeout"))

    with pytest.raises(ReplyCallFailed, match="request failed"):
        read_decision(client, LINES, PLAN, feedback=FEEDBACK, config=CONFIG)


def test_a_failed_call_does_not_fall_back_to_a_guess():
    client = _FakeClient(boom=TimeoutError("read timeout"))

    with pytest.raises(ReplyCallFailed):
        read_decision(client, [*LINES[:-1], "User: run"], PLAN, feedback="run", config=CONFIG)


def test_config_reads_the_repo_file():
    config = load_reply_config()

    assert config.model
    assert config.max_tokens > 0
    assert config.temperature == 0.0
    assert config.request_timeout_seconds > 0


def test_this_call_times_out_sooner_than_the_other_two():
    from triggers.interactive_discovery.query.intent import load_intent_config
    from triggers.interactive_discovery.query.planner import load_planner_config

    assert load_reply_config().request_timeout_seconds < load_intent_config().request_timeout_seconds
    assert load_reply_config().request_timeout_seconds < load_planner_config().request_timeout_seconds


def test_a_missing_key_is_not_papered_over(tmp_path):
    path = tmp_path / "interactive.yaml"
    path.write_text("reply:\n  model: gpt-4o-mini\n", encoding="utf-8")

    with pytest.raises(KeyError):
        load_reply_config(path)


def test_the_repo_config_has_every_key_the_code_reads(tmp_path):
    assert load_reply_config(pathlib.Path("config/interactive.yaml"))


def test_the_payload_keys_line_up_with_the_state_fields():
    payload = json.loads(build_reply_messages(LINES, PLAN, feedback=FEEDBACK)[1]["content"])

    assert set(payload) == {"plan_feedback", "conversation", "plan"}
    assert payload["plan_feedback"] == FEEDBACK
    assert payload["conversation"] == list(LINES)
    assert payload["plan"]["version"] == PLAN["version"]


def test_the_sentence_being_judged_is_an_input_not_a_position():
    payload = json.loads(
        build_reply_messages(
            [
                "User: find me some companies",
                "AI: Plan v1, …",
                "User: this is the last line of the conversation",
            ],
            PLAN,
            feedback="this is the sentence to classify",
        )[1]["content"]
    )

    assert payload["plan_feedback"] == "this is the sentence to classify"
    assert payload["conversation"][-1] == "User: this is the last line of the conversation"


def test_the_sentence_being_judged_comes_first_in_the_payload():
    content = build_reply_messages(LINES, PLAN, feedback=FEEDBACK)[1]["content"]

    assert content.index("plan_feedback") < content.index("conversation")
