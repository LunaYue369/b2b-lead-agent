"""The classify_plan_reply step: is the user's reply to the plan a revision, an approval or a cancel."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from triggers.interactive_discovery.drafting.prompts import REPLY_SYSTEM

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parents[3] / "config" / "drafting.yaml"

DECISIONS = ("revise", "approve", "cancel")


@dataclass(frozen=True)
class ReplyConfig:
    """The reply section of config/drafting.yaml."""

    model: str
    max_tokens: int
    temperature: float
    request_timeout_seconds: float


def load_reply_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> ReplyConfig:
    """Read the reply section of config/drafting.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))["reply"]
    return ReplyConfig(
        model=str(raw["model"]),
        max_tokens=int(raw["max_tokens"]),
        temperature=float(raw["temperature"]),
        request_timeout_seconds=float(raw["request_timeout_seconds"]),
    )


@dataclass(frozen=True)
class ReplyJudgement:
    """The full output of one classification."""

    decision: str
    reason: str


REPLY_SCHEMA: dict[str, Any] = {
    "name": "plan_reply_decision",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["decision", "reason"],
        "properties": {
            "decision": {"type": "string", "enum": list(DECISIONS)},
            "reason": {"type": "string"},
        },
    },
}


class ReplyCallFailed(RuntimeError):
    """No usable answer came back from the classification call."""


def build_reply_messages(lines: Sequence[str], *, feedback: str) -> list[dict[str, str]]:
    """Build the two messages for the model: the reply to classify and this round's conversation."""
    payload = {"plan_feedback": feedback, "conversation": list(lines)}
    return [
        {"role": "system", "content": REPLY_SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def parse_reply(payload: Mapping[str, Any]) -> ReplyJudgement:
    """Parse the model's JSON into a ReplyJudgement."""
    try:
        decision = str(payload["decision"]).strip()
        reason = str(payload["reason"]).strip()
    except (KeyError, TypeError) as err:
        raise ReplyCallFailed(
            f"the reply is missing a field: {err}. First 300 characters: {str(payload)[:300]}"
        ) from err
    if decision not in DECISIONS:
        raise ReplyCallFailed(f"decision is {decision!r}, only {DECISIONS} are valid")
    return ReplyJudgement(decision=decision, reason=reason)


def read_decision(client: Any, lines: Sequence[str], *, feedback: str, config: ReplyConfig) -> ReplyJudgement:
    """Ask the model whether the reply revises, approves or cancels. Costs a little."""
    messages = build_reply_messages(lines, feedback=feedback)
    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": REPLY_SCHEMA},
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            timeout=config.request_timeout_seconds,
        )
    except Exception as err:
        raise ReplyCallFailed(f"request failed: {type(err).__name__}: {err}") from err

    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise ReplyCallFailed(
            f"output cut off at max_tokens={config.max_tokens}; raise reply.max_tokens in "
            "config/drafting.yaml"
        )
    refusal = getattr(choice.message, "refusal", None)
    if refusal:
        raise ReplyCallFailed(f"the model refused: {refusal}")
    content = choice.message.content
    if content is None:
        raise ReplyCallFailed(f"the model returned no content, finish_reason={choice.finish_reason}")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as err:
        raise ReplyCallFailed(
            f"the reply is not valid JSON: {err}. First 200 characters: {content[:200]}"
        ) from err
    if not isinstance(payload, dict):
        raise ReplyCallFailed(
            f"the JSON reply is not an object but {type(payload).__name__}: {content[:200]}"
        )

    return parse_reply(payload)
