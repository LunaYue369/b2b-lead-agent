from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from triggers.interactive_discovery.drafting.reply import (
    DECISIONS,
    REPLY_SCHEMA,
    ReplyCallFailed,
    ReplyConfig,
    ReplyJudgement,
    build_reply_messages,
    load_reply_config,
    parse_reply,
    read_decision,
)

CONFIG = ReplyConfig(model="gpt-4o-mini", max_tokens=200, temperature=0.0, request_timeout_seconds=15.0)

LINES = [
    "User: write an email to no. 3",
    "AI: OK, 1 for New Fern Technologies:\nDraft 1: email, to annemarie@newfern-inc.com → …",
    "User: go ahead",
]


class _FakeClient:
    def __init__(self, content, *, finish_reason="stop"):
        self._content = content
        self._finish_reason = finish_reason
        self.kwargs: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs.append(kwargs)
        message = SimpleNamespace(content=self._content, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=self._finish_reason, message=message)])


def test_the_repo_config_loads():
    assert load_reply_config() == CONFIG


def test_the_schema_only_allows_the_three_decisions():
    schema = REPLY_SCHEMA["schema"]
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False
    assert schema["properties"]["decision"]["enum"] == list(DECISIONS)


def test_the_sentence_to_judge_is_given_explicitly():
    messages = build_reply_messages(LINES, feedback="go ahead")

    assert messages[0]["role"] == "system"
    assert json.loads(messages[1]["content"]) == {"plan_feedback": "go ahead", "conversation": LINES}


@pytest.mark.parametrize("decision", DECISIONS)
def test_parse_each_decision(decision):
    expected = ReplyJudgement(decision=decision, reason="test")
    assert parse_reply({"decision": decision, "reason": " test "}) == expected


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"decision": "APPROVE", "reason": "wrong case"}, "only .* are valid"),
        ({"decision": "write", "reason": "a fourth value"}, "only .* are valid"),
        ({"reason": "no decision"}, "missing a field"),
    ],
    ids=["wrong-case", "fourth-value", "missing-key"],
)
def test_parse_refuses_what_is_not_one_of_the_three(payload, match):
    with pytest.raises(ReplyCallFailed, match=match):
        parse_reply(payload)


def test_read_decision_sends_the_right_request():
    client = _FakeClient(json.dumps({"decision": "approve", "reason": "'go ahead' is agreement"}))

    got = read_decision(client, LINES, feedback="go ahead", config=CONFIG)

    assert got == ReplyJudgement(decision="approve", reason="'go ahead' is agreement")
    sent = client.kwargs[0]
    assert (sent["model"], sent["timeout"], sent["max_tokens"]) == ("gpt-4o-mini", 15.0, 200)
    assert sent["response_format"]["json_schema"] is REPLY_SCHEMA


@pytest.mark.parametrize(
    ("client", "match"),
    [
        (_FakeClient("{}", finish_reason="length"), "cut off"),
        (_FakeClient("not json"), "not valid JSON"),
        (_FakeClient("[]"), "not an object"),
        (_FakeClient(None), "returned no content"),
    ],
    ids=["truncated", "not-json", "not-an-object", "no-content"],
)
def test_read_decision_fails_loudly(client, match):
    with pytest.raises(ReplyCallFailed, match=match):
        read_decision(client, LINES, feedback="go ahead", config=CONFIG)
