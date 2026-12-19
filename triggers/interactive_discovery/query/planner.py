"""Everything behind plan_queries: the drafting call and the code around it that needs no model."""

from __future__ import annotations

import json
import pathlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from models import validate_filters
from triggers.interactive_discovery.query.prompts import PLANNER_SYSTEM

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parents[3] / "config" / "interactive.yaml"

QUERY_MAX_CHARS = 500

QUERY_MAX_BOOLEANS = 5

_BOOLEAN_OPERATOR = re.compile(r"(?<![A-Za-z0-9])(AND|OR|NOT)(?![A-Za-z0-9])")


_CJK = re.compile("[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")


@dataclass(frozen=True)
class PlannerConfig:
    """The planner section of config/interactive.yaml."""

    model: str

    max_tokens: int

    temperature: float

    request_timeout_seconds: float

    max_queries: int

    unit_price_usd: float


def load_planner_config(path: pathlib.Path | str = DEFAULT_CONFIG_PATH) -> PlannerConfig:
    """Read the planner section of config/interactive.yaml."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))["planner"]

    max_queries = int(raw["max_queries"])
    if max_queries < 1:
        raise ValueError(f"planner.max_queries must be at least 1, got {max_queries}")

    unit_price_usd = float(raw["unit_price_usd"])
    if unit_price_usd <= 0:
        raise ValueError(f"planner.unit_price_usd must be positive, got {unit_price_usd}")

    return PlannerConfig(
        model=str(raw["model"]),
        max_tokens=int(raw["max_tokens"]),
        temperature=float(raw["temperature"]),
        request_timeout_seconds=float(raw["request_timeout_seconds"]),
        max_queries=max_queries,
        unit_price_usd=unit_price_usd,
    )


def check_query(text: str, *, filters: object, exclusions: Sequence[str] = ()) -> tuple[str, ...]:
    """Check one drafted query. Returns the problems; an empty tuple means usable."""
    problems: list[str] = []

    if not text.strip():
        problems.append("it is empty")
        return tuple(problems)

    if len(text) > QUERY_MAX_CHARS:
        problems.append(f"it is {len(text)} characters long, over the limit of {QUERY_MAX_CHARS}")

    operators = _BOOLEAN_OPERATOR.findall(text)
    if len(operators) > QUERY_MAX_BOOLEANS:
        problems.append(
            f"it uses {len(operators)} AND/OR/NOT operators, over the limit of {QUERY_MAX_BOOLEANS}"
        )

    if "NOT" in operators:
        problems.append(
            "it uses NOT: on LinkedIn NOT is a relevance penalty, not a filter, and does not remove "
            "near-synonyms"
        )

    cjk = dict.fromkeys(_CJK.findall(text))
    if cjk:
        problems.append(
            f"it contains Chinese: {''.join(cjk)}. The posts being searched are in English; "
            "Chinese terms return nothing, are still billed and raise no error"
        )

    for word in exclusions:
        if word.strip() and _contains_word(text, word):
            problems.append(f"it contains a term we agreed to avoid: {word}")

    try:
        validate_filters(filters)
    except ValueError as problem:
        problems.append(f"filter cannot be used: {problem}")

    return tuple(problems)


def _contains_word(text: str, word: str) -> bool:
    middle = r"[\s\-]+".join(re.escape(part) for part in word.split())
    return re.search(rf"(?<![A-Za-z0-9]){middle}(?![A-Za-z0-9])", text, re.I) is not None


def estimate_cost_usd(query_count: int, *, max_posts_per_query: int, unit_price_usd: float) -> float:
    """The estimated harvesting cost of a plan."""
    billed_items = max(0, query_count) * max_posts_per_query

    return round(billed_items * unit_price_usd, 2)


def screen_queries(
    raw: Sequence[Mapping[str, object]],
    *,
    exclusions: Sequence[str] = (),
    max_queries: int,
) -> tuple[list[dict], list[tuple[str, tuple[str, ...]]]]:
    """Screen the drafted queries: which stay, which are dropped and why."""
    kept: list[dict] = []
    dropped: list[tuple[str, tuple[str, ...]]] = []

    for item in raw:
        text = str(item.get("text") or "")
        filters = item.get("filters")
        problems = check_query(text, filters=filters, exclusions=exclusions)
        if problems:
            dropped.append((text, problems))
        else:
            kept.append({"text": text, "filters": dict(filters or {})})

    if len(kept) > max_queries:
        for item in kept[max_queries:]:
            dropped.append(
                (str(item["text"]), (f"over the limit of {max_queries} queries per run, not run",))
            )
        kept = kept[:max_queries]

    return kept, dropped


def build_assumptions(
    intent: Mapping[str, object],
    *,
    kept: Sequence[Mapping[str, object]],
    dropped: Sequence[tuple[str, Sequence[str]]] = (),
) -> str:
    """The guesses this plan made on the user's behalf, as a paragraph for a person."""
    lines: list[str] = []

    if not kept:
        lines.append(
            "I could not draft a single usable query. Tell me what you are looking for in different words, "
            "or widen it a little (less specific, or a different category term)."
        )

    goal = str(intent.get("goal") or "").strip()
    if goal:
        lines.append(f"What I understood: {goal}")

    for label, key in (
        ("Category terms", "topics"),
        ("Moments to look for", "events"),
        ("Avoided in the queries", "exclusions"),
    ):
        values = [str(v).strip() for v in intent.get(key) or () if str(v).strip()]
        if values:
            lines.append(f"{label}: {', '.join(values)}")

    keywords = dict.fromkeys(
        str((item.get("filters") or {}).get("authorKeywords") or "").strip() for item in kept
    )
    for value in keywords:
        if value:
            lines.append(f"Only posts by authors matching: {value}")

    unsupported = [str(v).strip() for v in intent.get("unsupported") or () if str(v).strip()]
    if unsupported:
        lines.append(f"Cannot do: {', '.join(unsupported)}")

    if dropped:
        lines.append(f"Dropped {len(dropped)}:")
        for text, problems in dropped:
            lines.append(f"    {text} ({'; '.join(problems)})")

    return "\n".join(lines)


@dataclass(frozen=True)
class PlanDraft:
    """The raw output of the drafting call, before any screening."""

    queries: tuple[dict[str, Any], ...]


PLAN_SCHEMA: dict[str, Any] = {
    "name": "query_plan",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["queries"],
        "properties": {
            "queries": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["text", "authorKeywords"],
                    "properties": {
                        "text": {"type": "string"},
                        "authorKeywords": {"type": "string"},
                    },
                },
            },
        },
    },
}


class PlannerCallFailed(RuntimeError):
    """No usable answer came back from the drafting call."""


def build_planner_messages(
    intent: Mapping[str, Any],
    knowledge: Mapping[str, Any],
    *,
    lines: Sequence[str],
    feedback: str,
    previous_plan: Mapping[str, Any] | None,
    max_queries: int,
) -> list[dict[str, str]]:
    """Build the two messages for the drafting call."""
    system = PLANNER_SYSTEM.replace("__MAX_QUERIES__", str(max_queries))

    payload = {
        "intent": {
            "goal": intent.get("goal", ""),
            "topics": list(intent.get("topics") or ()),
            "events": list(intent.get("events") or ()),
            "exclusions": list(intent.get("exclusions") or ()),
        },
        "knowledge": knowledge,
        "conversation": list(lines),
        "plan_feedback": feedback.strip(),
        "previous_plan": None
        if not previous_plan
        else {
            "version": previous_plan.get("version", 0),
            "queries": [str(item.get("text", "")) for item in previous_plan.get("queries") or ()],
        },
    }

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def parse_plan(payload: Mapping[str, Any]) -> PlanDraft:
    """Parse the model's JSON into a PlanDraft."""
    try:
        raw_queries = payload["queries"]
    except (KeyError, TypeError) as err:
        raise PlannerCallFailed(
            f"the reply is missing a field: {err}. First 300 characters: {str(payload)[:300]}"
        ) from err

    if not isinstance(raw_queries, list):
        raise PlannerCallFailed(
            f"queries must be a list, got {type(raw_queries).__name__}: {str(raw_queries)[:200]}"
        )

    queries: list[dict[str, Any]] = []
    for item in raw_queries:
        if not isinstance(item, dict):
            raise PlannerCallFailed(
                f"an item in queries is not an object but {type(item).__name__}: {str(item)[:200]}"
            )
        try:
            text = str(item["text"]).strip()
            keywords = str(item["authorKeywords"]).strip()
        except KeyError as err:
            raise PlannerCallFailed(
                f"an item in queries is missing the field {err}: {str(item)[:200]}"
            ) from err
        filters = {"authorKeywords": keywords} if keywords else {}
        queries.append({"text": text, "filters": filters})

    return PlanDraft(queries=tuple(queries))


def draft_queries(
    client: Any,
    *,
    intent: Mapping[str, Any],
    knowledge: Mapping[str, Any],
    lines: Sequence[str],
    feedback: str,
    previous_plan: Mapping[str, Any] | None,
    config: PlannerConfig,
) -> PlanDraft:
    """Ask the model to draft the queries of this plan. Costs a little."""
    messages = build_planner_messages(
        intent,
        knowledge,
        lines=lines,
        feedback=feedback,
        previous_plan=previous_plan,
        max_queries=config.max_queries,
    )

    try:
        response = client.chat.completions.create(
            model=config.model,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": PLAN_SCHEMA},
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            timeout=config.request_timeout_seconds,
        )
    except Exception as err:
        raise PlannerCallFailed(f"request failed: {type(err).__name__}: {err}") from err

    choice = response.choices[0]

    if choice.finish_reason == "length":
        raise PlannerCallFailed(
            f"output cut off at max_tokens={config.max_tokens}. A plan is about 200 tokens, so "
            f"it probably drafted too many queries or one that is far too long; "
            f"raise planner.max_tokens in config/interactive.yaml"
        )

    refusal = getattr(choice.message, "refusal", None)
    if refusal:
        raise PlannerCallFailed(f"the model refused: {refusal}")

    content = choice.message.content
    if content is None:
        raise PlannerCallFailed(f"the model returned no content, finish_reason={choice.finish_reason}")

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as err:
        raise PlannerCallFailed(
            f"the reply is not valid JSON: {err}. First 200 characters: {content[:200]}"
        ) from err

    if not isinstance(payload, dict):
        raise PlannerCallFailed(
            f"the JSON reply is not an object but {type(payload).__name__}: {content[:200]}"
        )

    return parse_plan(payload)
