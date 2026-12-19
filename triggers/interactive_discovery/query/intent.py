"""Everything behind the understand_intent call: config, schema, parsing, and whether the intent is enough."""

from __future__ import annotations

import json
import math
import pathlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from triggers.interactive_discovery.query.prompts import INTENT_SYSTEM

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parents[3] / "config" / "interactive.yaml"


MAX_SPEND_CEILING_USD = 19.0

_REQUIRED = ("topics",)


@dataclass(frozen=True)
class IntentConfig:
    """The intent section of config/interactive.yaml, flattened."""

    model: str
    max_tokens: int
    temperature: float
    request_timeout_seconds: float

    max_clarify_rounds: int


def load_intent_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> IntentConfig:
    """Read the intent section of config/interactive.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))["intent"]

    return IntentConfig(
        model=str(raw["model"]),
        max_tokens=int(raw["max_tokens"]),
        temperature=float(raw["temperature"]),
        request_timeout_seconds=float(raw["request_timeout_seconds"]),
        max_clarify_rounds=int(raw["max_clarify_rounds"]),
    )


@dataclass(frozen=True)
class DiscoveryIntent:
    """The search request read from the conversation. Any field may be empty."""

    goal: str

    topics: tuple[str, ...]

    events: tuple[str, ...]

    exclusions: tuple[str, ...]

    time_said: str

    max_spend_usd: float

    unsupported: tuple[str, ...]


@dataclass(frozen=True)
class IntentResult:
    """The full output of the understand_intent call."""

    intent: DiscoveryIntent

    clarification_question: str


INTENT_SCHEMA: dict[str, Any] = {
    "name": "discovery_intent",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["intent", "clarification_question"],
        "properties": {
            "intent": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "goal",
                    "topics",
                    "events",
                    "exclusions",
                    "time_said",
                    "max_spend_usd",
                    "unsupported",
                ],
                "properties": {
                    "goal": {"type": "string"},
                    "topics": {"type": "array", "items": {"type": "string"}},
                    "events": {"type": "array", "items": {"type": "string"}},
                    "exclusions": {"type": "array", "items": {"type": "string"}},
                    "time_said": {"type": "string"},
                    "max_spend_usd": {"type": "number"},
                    "unsupported": {"type": "array", "items": {"type": "string"}},
                },
            },
            "clarification_question": {"type": "string"},
        },
    },
}


class IntentCallFailed(RuntimeError):
    """No usable answer came back from the intent call."""


def build_messages(lines: Sequence[str], *, feedback: str) -> list[dict[str, str]]:
    """Build the messages for the model from everything said in the conversation."""
    messages = [
        {"role": "system", "content": INTENT_SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]

    if feedback.strip():
        messages.append(
            {
                "role": "user",
                "content": (
                    "The user has just read the plan we proposed and replied with this. Revise accordingly "
                    "this round:\n"
                )
                + feedback.strip(),
            }
        )

    return messages


def parse_intent_result(payload: Mapping[str, Any]) -> IntentResult:
    """Turn the model's JSON into an IntentResult."""
    try:
        raw = payload["intent"]

        time_said = str(raw["time_said"]).strip()

        spend, unsupported = _spend_limit(raw["max_spend_usd"], _clean(raw["unsupported"]))

        topics, unsupported = _sift_topics(_clean(raw["topics"]), unsupported)

        events = _clean(raw["events"])
        exclusions, unsupported = _drop_contradicted_exclusions(
            _clean(raw["exclusions"]), topics=topics, events=events, unsupported=unsupported
        )

        return IntentResult(
            intent=DiscoveryIntent(
                goal=str(raw["goal"]).strip(),
                topics=topics,
                events=events,
                exclusions=exclusions,
                time_said=time_said,
                max_spend_usd=spend,
                unsupported=unsupported,
            ),
            clarification_question=str(payload["clarification_question"]).strip(),
        )
    except KeyError as err:
        raise IntentCallFailed(
            f"the reply is missing the key {err.args[0]!r}. With a strict schema this should not happen; "
            f"INTENT_SCHEMA and parse_intent_result have probably drifted apart. Reply: "
            f"{json.dumps(payload, ensure_ascii=False, default=str)[:300]}"
        ) from err


def _clean(values: Sequence[Any]) -> tuple[str, ...]:
    return tuple(s.strip() for s in values if str(s).strip())


_TOPIC_BANNED = re.compile(r'(?:(?<![A-Za-z0-9])(?:AND|OR|NOT)(?![A-Za-z0-9]))|["()]')

_TOPIC_MAX_WORDS = 3


def _sift_topics(
    topics: tuple[str, ...], unsupported: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    kept: list[str] = []
    notes: list[str] = []

    for topic in topics:
        if _TOPIC_BANNED.search(topic):
            notes.append(
                f'"{topic}" cannot be used as a category term: a category term is a noun phrase '
                f"without AND/OR/NOT, quotes or parentheses (those belong to the planner's search strings)"
            )
        elif len(topic.split()) > _TOPIC_MAX_WORDS:
            notes.append(
                f'"{topic}" cannot be used as a category term: it has {len(topic.split())} words, '
                f"the limit is {_TOPIC_MAX_WORDS}"
            )
        else:
            kept.append(topic.lower())

    return tuple(kept), unsupported + tuple(notes)


def _drop_contradicted_exclusions(
    exclusions: tuple[str, ...],
    *,
    topics: tuple[str, ...],
    events: tuple[str, ...],
    unsupported: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    kept: list[str] = []
    notes: list[str] = []

    for word in exclusions:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", re.IGNORECASE)
        if any(pattern.search(event) for event in events):
            notes.append(
                f'"{word}" also appears in the events to look for, so it is kept as wanted and not avoided'
            )
        elif any(pattern.search(topic) for topic in topics):
            notes.append(
                f'"{word}" also appears in the category terms, so it is kept as wanted and not avoided'
            )
        else:
            kept.append(word)

    return tuple(kept), unsupported + tuple(notes)


def _spend_limit(value: Any, unsupported: tuple[str, ...]) -> tuple[float, tuple[str, ...]]:
    try:
        spend = float(value)
    except (TypeError, ValueError) as err:
        raise IntentCallFailed(f"max_spend_usd is {value!r}, which is not a number") from err

    if not math.isfinite(spend) or spend < 0:
        raise IntentCallFailed(f"max_spend_usd is {value!r}; it must be 0 or a positive finite number")

    if spend > MAX_SPEND_CEILING_USD:
        note = (
            f"the stated limit of ${spend:g} is above the account's monthly ${MAX_SPEND_CEILING_USD:g}; "
            f"using ${MAX_SPEND_CEILING_USD:g}"
        )
        return MAX_SPEND_CEILING_USD, unsupported + (note,)

    return spend, unsupported


def to_state_dict(result: IntentResult) -> dict[str, Any]:
    """Flatten an IntentResult into a plain dictionary for state."""
    intent = result.intent
    return {
        "intent": {
            "goal": intent.goal,
            "topics": list(intent.topics),
            "events": list(intent.events),
            "exclusions": list(intent.exclusions),
            "time_said": intent.time_said,
            "max_spend_usd": intent.max_spend_usd,
            "unsupported": list(intent.unsupported),
        },
        "clarification_question": result.clarification_question,
    }


def is_ready(intent: Mapping[str, Any]) -> bool:
    """Whether the intent is enough to draft a plan."""
    return all(intent[field] for field in _REQUIRED)


def read_intent(client: Any, lines: Sequence[str], *, feedback: str, config: IntentConfig) -> IntentResult:
    """Ask the model to read the conversation into an intent. Costs a little."""
    messages = build_messages(lines, feedback=feedback)

    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": INTENT_SCHEMA},
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            timeout=config.request_timeout_seconds,
        )
    except Exception as err:
        raise IntentCallFailed(f"request failed: {type(err).__name__}: {err}") from err

    choice = response.choices[0]

    if choice.finish_reason == "length":
        raise IntentCallFailed(
            f"output cut off at max_tokens={config.max_tokens}. An intent is about 200 tokens, so "
            "the conversation is probably too long or the model is padding; raise max_tokens in "
            "config/interactive.yaml"
        )

    refusal = getattr(choice.message, "refusal", None)
    if refusal:
        raise IntentCallFailed(f"the model refused: {refusal}")

    content = choice.message.content
    if content is None:
        raise IntentCallFailed(f"the model returned no content, finish_reason={choice.finish_reason}")

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as err:
        raise IntentCallFailed(
            f"the reply is not valid JSON: {err}. First 200 characters: {content[:200]}"
        ) from err

    if not isinstance(payload, dict):
        raise IntentCallFailed(
            f"the JSON reply is not an object but {type(payload).__name__}: {content[:200]}"
        )

    return parse_intent_result(payload)
